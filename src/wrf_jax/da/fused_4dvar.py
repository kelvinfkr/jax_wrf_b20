"""Fused incremental 4D-Var operators for a differentiable PDE model.

The weak-constraint incremental 4D-Var problem in whitened control variables
``v = (v0, v1)`` is

    J(v) = 1/2 |v|^2 + 1/2 |F(v) - y|^2_W,
    F(v) = ( H(x0(v0)),  H(E(M(x0(v0)), v1)) ),     x0(v0) = A(x_b, B^{1/2} v0),

with ``A``/``E`` the control-to-state maps (the change of variables), ``M`` the
nonlinear model over the window, ``H`` the observation operator and ``W`` the
inverse observation-error weights. Gauss-Newton linearizes ``F`` at the current
``v``; each inner step solves

    (I + J^T W J) dv = -(v + J^T W d),        d = F(v) - y,

with ``J = F'(v)``. ``J`` is a product of Jacobians: ``J p = H' E' (M' A' B^{1/2} p0, B^{1/2} p1)``,
and ``M' = M'_{n-1} ... M'_0`` (one tangent-linear model step per time step).
``J^T`` is the reverse product of the adjoints.

This module builds that operator from the model step with automatic
differentiation and compiles the *whole* inner solve into one XLA program:

* ``tangent_window`` / ``adjoint_window``: ``lax.scan`` over the stored
  trajectory. Each scan iteration recomputes one step's intermediates from the
  stored state (checkpointing at every step, memory ``O(n * |x|)``) and applies the
  step's JVP or VJP. One program for the window instead of one host dispatch per step.
* ``gn_operators``: ``J``, ``J^T`` and the Gauss-Newton matrix-vector product
  with the change of variables, the observation operators and the weights fused in.
* ``gn_solve``: conjugate gradients on ``I + J^T W J`` inside ``lax.while_loop``,
  so every CG iteration (one tangent-linear and one adjoint sweep) runs on the
  device without returning to Python.

All derivatives are of the discrete model as implemented (discretize-then-
differentiate). ``J^T`` is therefore the exact adjoint of ``J`` up to floating-point
rounding, and ``v + J^T W d`` is the exact gradient of ``J(v)``. The dot-product and
Taylor tests in ``scripts/verification/check_fused_4dvar.py`` measure both on the
real model.
"""

from __future__ import annotations

from typing import Any, Callable

import math

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from wrf_jax.core.column_scan import operator_kernels
from wrf_jax.core.state import ModelState
from wrf_jax.differentiable.scaled_linear import rescaled

Step = Callable[[ModelState], ModelState]


def stack_states(states: list[ModelState]) -> ModelState:
    """Stack a trajectory into one ``ModelState`` with a leading time axis."""
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states)


def _step_arrays(step: Step, s: ModelState):
    return lambda a: step(ModelState(s.array_names, a, s.time)).arrays


def tangent_window(step: Step, stacked: ModelState, dx: tuple, *, rescale: bool = False) -> tuple:
    """``M'_{n-1} ... M'_0 dx`` along the stored trajectory (one fused scan).

    ``rescale`` applies each step to an exactly power-of-two rescaled direction
    (:mod:`wrf_jax.differentiable.scaled_linear`), which avoids float32 overflow inside
    physics derivatives. The result is the same linear map, but JAX can no longer prove
    it linear, so leave it off where the window is transposed or handed to a JAX solver.
    The rescaled window is a pure tangent-linear map, so its column scans may also run as
    column-kernel derivatives (:func:`wrf_jax.core.column_scan.operator_kernels`).
    """

    def tl(s, d):
        return jax.jvp(_step_arrays(step, s), (s.arrays,), (d,))[1]

    def body(carry, s):
        return (rescaled(lambda d: tl(s, d), carry) if rescale else tl(s, carry)), None

    if rescale:
        with operator_kernels("tangent"):
            return lax.scan(body, dx, stacked)[0]
    return lax.scan(body, dx, stacked)[0]


def adjoint_window(step: Step, stacked: ModelState, g: tuple, *, rescale: bool = False) -> tuple:
    """``M'_0^T ... M'_{n-1}^T g`` along the stored trajectory (reverse fused scan).

    ``rescale``: as in :func:`tangent_window`.
    """

    def body(carry, s):
        _, pullback = jax.vjp(_step_arrays(step, s), s.arrays)
        return (rescaled(lambda c: pullback(c)[0], carry) if rescale else pullback(carry)[0]), None

    if rescale:
        with operator_kernels("adjoint"):
            return lax.scan(body, g, stacked, reverse=True)[0]
    return lax.scan(body, g, stacked, reverse=True)[0]


def subwindow_tangent(step: Step, stacked_sub: ModelState, dx: tuple) -> tuple:
    """``(L dx)_i = dx_i - M_i dx_{i-1}`` for all sub-windows at once (parallel in time).

    ``stacked_sub`` holds each sub-window's stored trajectory with leading axes
    ``(N, m)``; ``dx`` holds the ``N + 1`` sub-window start increments (leading axis
    ``N + 1``). Every ``M_i`` is applied simultaneously by ``vmap`` over
    :func:`tangent_window`; the critical path is ``m`` steps, not ``N m``.
    """
    head = jax.tree_util.tree_map(lambda a: a[:-1], dx)
    mdx = jax.vmap(lambda st, x: tangent_window(step, st, x))(stacked_sub, head)
    return jax.tree_util.tree_map(lambda a, b: a.at[1:].add(-b), dx, mdx)


def subwindow_adjoint(step: Step, stacked_sub: ModelState, lam: tuple) -> tuple:
    """``(L^T lam)_{i-1} = lam_{i-1} - M_i^T lam_i``, all adjoint sweeps at once."""
    tail = jax.tree_util.tree_map(lambda a: a[1:], lam)
    adj = jax.vmap(lambda st, g: adjoint_window(step, st, g))(stacked_sub, tail)
    return jax.tree_util.tree_map(lambda a, b: a.at[:-1].add(-b), lam, adj)


def tree_dot(a, b) -> jax.Array:
    return sum(jnp.vdot(x, y) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def _axpy(alpha, a, b):
    return jax.tree_util.tree_map(lambda x, y: alpha * x + y, a, b)


def gn_operators(step: Step, h_op: Callable[[ModelState], jax.Array], apply: Callable, sqrt_b: Callable,
                 bg: ModelState, z0, end: ModelState, z1, stacked: ModelState, weights: tuple, *, weak: bool = True):
    """Return ``(J, J^T)`` at the linearization point, with ``weights = W^{1/2}`` folded in.

    ``apply(state, z)`` is the control-to-state map and ``sqrt_b`` the (symmetric)
    square root of B. ``bg`` is the background at the window start, ``end`` the
    nonlinear forecast at the analysis time (before ``z1``), ``stacked`` the stored
    trajectory from ``apply(bg, z0)`` to ``end``.
    """
    names = bg.array_names
    x0 = apply(bg, z0)
    x1 = apply(end, z1)

    def h_at(x):
        return lambda a: h_op(ModelState(names, a, x.time))

    def init_map(z):
        return apply(bg, z).arrays

    def end_map(a, z):
        return apply(ModelState(names, a, end.time), z).arrays

    def jac(p):
        dx0 = jax.jvp(init_map, (z0,), (sqrt_b(p[0]),))[1]
        o0 = jax.jvp(h_at(x0), (x0.arrays,), (dx0,))[1]
        dend = tangent_window(step, stacked, dx0, rescale=True)
        dx1 = jax.jvp(end_map, (end.arrays, z1), (dend, sqrt_b(p[1])))[1]
        o1 = jax.jvp(h_at(x1), (x1.arrays,), (dx1,))[1]
        return (weights[0] * o0, weights[1] * o1)

    def jac_t(w):
        w0, w1 = weights[0] * w[0], weights[1] * w[1]
        (g_x1,) = jax.vjp(h_at(x1), x1.arrays)[1](w1)
        g_end, g_z1 = jax.vjp(end_map, end.arrays, z1)[1](g_x1)
        g_x0 = adjoint_window(step, stacked, g_end, rescale=True)
        (g_h0,) = jax.vjp(h_at(x0), x0.arrays)[1](w0)
        g_x0 = jax.tree_util.tree_map(jnp.add, g_x0, g_h0)
        (g_z0,) = jax.vjp(init_map, z0)[1](g_x0)
        return (sqrt_b(g_z0), sqrt_b(g_z1) if weak else jnp.zeros_like(g_z1))

    return jac, jac_t


def lmp_apply(precond, r):
    """Spectral limited-memory preconditioner ``P r = r + sum_i (1/theta_i - 1) (y_i . r) y_i``.

    ``precond = (vectors, values)``: ``vectors`` is a pytree like ``r`` with a
    leading axis of length k (orthonormal Ritz vectors of ``A = I + J^T J`` from an
    earlier solve), ``values`` the k Ritz values. ``theta >= 1`` because
    ``A >= I``, so ``P`` is symmetric with eigenvalues in ``(0, 1]``: positive
    definite, as preconditioned CG requires. ``None`` is the identity.
    """
    if precond is None:
        return r
    vectors, values = precond
    coeffs = jax.vmap(lambda y: tree_dot(y, r))(vectors)
    scale = (1.0 / jnp.maximum(values, 1.0) - 1.0) * coeffs
    return jax.tree_util.tree_map(lambda x, ys: x + jnp.tensordot(scale.astype(x.dtype), ys, axes=1), r, vectors)


def gn_solve_lmp(jac: Callable, jac_t: Callable, v: tuple, departures: tuple, maxiter: int,
                 rtol: float = 1.0e-3, precond=None, harvest: int = 0, reorth: bool = False):
    """Preconditioned CG on ``(I + J^T J) dv = -(v + J^T d)`` inside ``lax.while_loop``.

    ``precond`` is applied with :func:`lmp_apply`. With ``harvest = k > 0`` (only
    without a preconditioner) the CG coefficients are recorded and the k largest
    Ritz pairs of ``A = I + J^T J`` are returned (Lanczos-CG relation, see
    :func:`ritz_from_cg`). Returns ``(dv, relative residual, iterations, |rhs|,
    ritz)`` with ``ritz = (vectors, values, residual bounds)`` or ``None``.

    ``reorth=True`` re-orthogonalizes every new residual against all earlier ones in
    the ``P``-inner product (full reorthogonalization, as in ECMWF's CONGRAD; Fisher
    1998). In exact arithmetic it changes nothing. In float32 with condition numbers
    ~1e8, as on radar 4D-Var, CG otherwise loses orthogonality as soon as the top
    eigenpair converges. The residual then stalls or grows, and the harvested Ritz
    pairs collapse into "ghost" copies of the top eigenvalue whose vectors are not
    eigenvectors. Cost: one k-term projection per iteration, against one TL + AD sweep.
    """
    if harvest and precond is not None:
        raise ValueError("Ritz pairs are harvested from an unpreconditioned solve")
    rhs = jax.tree_util.tree_map(lambda a, b: -(a + b), v, jac_t(departures))
    rr0 = tree_dot(rhs, rhs)
    zero = jax.tree_util.tree_map(jnp.zeros_like, v)
    z0 = lmp_apply(precond, rhs)
    nbuf = maxiter + 1 if harvest else 1
    qbuf = jax.tree_util.tree_map(lambda x: jnp.zeros((nbuf,) + x.shape, x.dtype), v)
    coef = jnp.zeros((2, max(maxiter, 1)), dtype=rr0.dtype)
    if harvest:
        qbuf = jax.tree_util.tree_map(lambda b, x: b.at[0].set(x / jnp.sqrt(rr0)), qbuf, rhs)
    rbuf = zbuf = None
    if reorth:
        # Normalized pairs (r_j, z_j = P r_j) with z_j . r_j = 1.
        nrm0 = jnp.sqrt(tree_dot(rhs, z0))
        rbuf = jax.tree_util.tree_map(lambda x: jnp.zeros((maxiter + 1,) + x.shape, x.dtype).at[0].set(x / nrm0), rhs)
        zbuf = jax.tree_util.tree_map(lambda x: jnp.zeros((maxiter + 1,) + x.shape, x.dtype).at[0].set(x / nrm0), z0)

    def cond(state):
        rr, it = state[5], state[6]
        return (it < maxiter) & (rr > (rtol * rtol) * rr0)

    def project_out(r, rbuf, zbuf, it):
        live = (jnp.arange(maxiter + 1) <= it)
        for _ in range(2):                                    # "twice is enough"
            coeffs = jax.vmap(lambda zj: tree_dot(zj, r))(zbuf) * live
            r = jax.tree_util.tree_map(lambda x, rb: x - jnp.tensordot(coeffs.astype(x.dtype), rb, axes=1), r, rbuf)
        return r

    def body(state):
        dv, r, z, p, rz, rr, it, qbuf, coef, rbuf, zbuf = state
        ap = _axpy(1.0, p, jac_t(jac(p)))
        alpha = rz / tree_dot(p, ap)
        dv = _axpy(alpha, p, dv)
        r = _axpy(-alpha, ap, r)
        if reorth:
            r = project_out(r, rbuf, zbuf, it)
        z = lmp_apply(precond, r)
        rz_new, rr_new = tree_dot(r, z), tree_dot(r, r)
        beta = rz_new / rz
        p = _axpy(beta, p, z)
        if harvest:
            sign = jnp.where(it % 2 == 0, -1.0, 1.0).astype(rr.dtype)   # q_{k+1} = (-1)^{k+1} r_{k+1}/|r_{k+1}|
            qbuf = jax.tree_util.tree_map(lambda b, x: b.at[it + 1].set(sign * x / jnp.sqrt(rr_new)), qbuf, r)
            coef = coef.at[0, it].set(alpha).at[1, it].set(beta)
        if reorth:
            nrm = jnp.sqrt(jnp.maximum(rz_new, jnp.finfo(rr.dtype).tiny))
            rbuf = jax.tree_util.tree_map(lambda b, x: b.at[it + 1].set(x / nrm), rbuf, r)
            zbuf = jax.tree_util.tree_map(lambda b, x: b.at[it + 1].set(x / nrm), zbuf, z)
        return dv, r, z, p, rz_new, rr_new, it + 1, qbuf, coef, rbuf, zbuf

    init = (zero, rhs, z0, z0, tree_dot(rhs, z0), rr0, jnp.asarray(0), qbuf, coef, rbuf, zbuf)
    dv, _, _, _, _, rr, it, qbuf, coef, _, _ = lax.while_loop(cond, body, init)
    ritz = ritz_from_cg(qbuf, coef[0], coef[1], it, harvest) if harvest else None
    return dv, jnp.sqrt(rr / rr0), it, jnp.sqrt(rr0), ritz


def ritz_from_cg(qbuf, alphas, betas, m, k: int):
    """The k largest Ritz pairs of ``A`` from m steps of CG (no extra matvecs).

    CG on SPD ``A`` started at ``x = 0`` is Lanczos started at ``r_0``:
    ``q_j = (-1)^j r_j / |r_j|`` and ``Q^T A Q = T`` with
    ``T_jj = 1/alpha_j + beta_{j-1}/alpha_{j-1}``, ``T_{j,j+1} = sqrt(beta_j)/alpha_j``.
    Entries past ``m`` (fixed buffer) are zero, which only adds Ritz values 0;
    those are below every true Ritz value (``>= 1``) and are never selected.
    The bound ``|A y - theta y| = |T_{m-1,m}| |s_{m-1}|`` is returned per pair.
    """
    n = alphas.shape[0]
    idx = jnp.arange(n)
    live = idx < m
    prev = jnp.concatenate([jnp.zeros(1, alphas.dtype), betas[:-1] / alphas[:-1]])
    diag = jnp.where(live, 1.0 / jnp.where(live, alphas, 1.0) + jnp.where(idx > 0, prev, 0.0), 0.0)
    off = jnp.where(idx[:-1] + 1 < m, jnp.sqrt(jnp.abs(betas[:-1])) / jnp.where(live[:-1], alphas[:-1], 1.0), 0.0)
    t = jnp.diag(diag) + jnp.diag(off, 1) + jnp.diag(off, -1)
    theta, s = jnp.linalg.eigh(t)
    order = jnp.argsort(-theta)[:k]
    theta, s = theta[order], s[:, order]
    last = jnp.take(s, jnp.maximum(m - 1, 0), axis=0)
    eta = jnp.sqrt(jnp.abs(jnp.take(betas, jnp.maximum(m - 1, 0)))) / jnp.take(alphas, jnp.maximum(m - 1, 0))
    vectors = jax.tree_util.tree_map(lambda q: jnp.tensordot(s.T.astype(q.dtype), q[:n], axes=1), qbuf)
    return vectors, theta, jnp.abs(eta * last)


def orthonormal_ritz(vectors, theta, bounds=None, keep_frac: float = 0.5):
    """Remove Lanczos "ghost" copies from Ritz pairs and re-orthonormalize them.

    In finite precision CG/Lanczos loses orthogonality once a Ritz value converges, and
    copies of the converged eigenpair reappear (Paige 1976). On the radar 4D-Var
    problems, float32 with condition numbers ~1e8 gives *all* harvested pairs as
    copies of the top one. Fed to the spectral LMP, k nearly parallel vectors make
    ``P = I + sum (1/theta - 1) y y^T`` subtract the same direction k times:
    ``P`` is then indefinite and PCG is no longer well defined.

    Pairs are taken in order of increasing residual bound (most converged first).
    Each vector is Gram-Schmidt-orthogonalized against the pairs already kept. It is
    kept only if at least ``keep_frac`` of its norm remains, i.e. it is not mostly a
    copy of a kept vector. ``vectors`` is a pytree with leading axis k. Returns
    ``(vectors, theta, kept_indices)``, orthonormal, so the LMP is SPD (Proposition 3).
    """
    leaves, treedef = jax.tree_util.tree_flatten(vectors)
    k = leaves[0].shape[0]
    shapes = [x.shape[1:] for x in leaves]
    mat = jnp.concatenate([x.reshape(k, -1).astype(jnp.float64 if jax.config.jax_enable_x64 else x.dtype)
                           for x in leaves], axis=1)
    order = np.argsort(np.asarray(bounds)) if bounds is not None else np.arange(k)
    kept, rows = [], []
    for i in order:
        y = mat[i]
        y = y / jnp.linalg.norm(y)
        for _ in range(2):                                # twice is enough (Kahan / Parlett)
            for q in rows:
                y = y - jnp.vdot(q, y) * q
        nrm = float(jnp.linalg.norm(y))
        if nrm >= keep_frac:
            rows.append(y / nrm)
            kept.append(int(i))
    if not rows:
        return None, None, []
    out = jnp.stack(rows)
    parts, off = [], 0
    for x, shp in zip(leaves, shapes):
        size = int(np.prod(shp)) if shp else 1
        parts.append(out[:, off: off + size].reshape((len(rows),) + shp).astype(x.dtype))
        off += size
    return jax.tree_util.tree_unflatten(treedef, parts), jnp.asarray(theta)[np.asarray(kept)], kept


def nystrom_gn(jac: Callable, jac_t: Callable, like: tuple, k: int, key, oversample: int = 5,
               probes: jax.Array | None = None):
    """Rank-k eigenpairs of the Gauss-Newton matrix ``G = J^T J`` from ONE batched sweep.

    Randomized Nyström approximation (Halko, Martinsson & Tropp 2011; stabilized form
    of Tropp et al. 2017). The ``l = k + oversample`` random probes are pushed through
    the tangent-linear and adjoint models together (``jax.vmap``). The window then
    costs one wide TL sweep and one wide AD sweep, against ``k`` sequential sweeps for
    Lanczos. On a GPU that is under-used by a single direction, the wide sweep costs
    much less than k narrow ones.

    Returns ``(vectors, lam)``: orthonormal vectors in the control space (leading axis
    k, same pytree as ``like``) and eigenvalue estimates ``lam >= 0`` of ``G``. The
    Hessian ``A = I + G`` has eigenvalues ``1 + lam``, so ``(vectors, 1 + lam)`` is an
    LMP preconditioner (``lmp_apply``). ``A^{-1} ~= I - sum lam/(1+lam) u u^T`` is the
    rank-k posterior covariance in whitened space (same object, Proposition 3).

    ``probes`` (shape ``(m, n)``, flat control space) are extra test directions put
    into the sketch before the random ones; any orthonormal test matrix gives a valid
    Nyström approximation. Physics-targeted probes (e.g. the parameter block of an
    augmented state, which random probes in a mostly-state control almost never
    hit) make the low-rank Hessian see directions that matter but are rare.
    """
    leaves, treedef = jax.tree_util.tree_flatten(like)
    shapes = [x.shape for x in leaves]
    sizes = [math.prod(s) for s in shapes]
    dtype = leaves[0].dtype
    n = sum(sizes)

    def unflat(w):
        parts, off = [], 0
        for shp, size in zip(shapes, sizes):
            parts.append(w[off: off + size].reshape(shp))
            off += size
        return jax.tree_util.tree_unflatten(treedef, parts)

    def flat(t):
        return jnp.concatenate([jnp.ravel(x) for x in jax.tree_util.tree_leaves(t)])

    ell = min(k + oversample, n)
    sketch = jax.random.normal(key, (n, ell), dtype=dtype)
    if probes is not None:
        m = min(probes.shape[0], ell)
        sketch = jnp.concatenate([jnp.asarray(probes[:m], dtype).T, sketch[:, : ell - m]], axis=1)
    omega, _ = jnp.linalg.qr(sketch)                                           # orthonormal probes
    omega = omega.T                                                            # (ell, n)
    y = jax.vmap(lambda w: flat(jac_t(jac(unflat(w)))))(omega)                  # (ell, n) = (G Omega)^T
    nu = jnp.finfo(dtype).eps * jnp.sqrt(n) * jnp.linalg.norm(y)
    y = y + nu * omega
    gram = omega @ y.T
    chol = jnp.linalg.cholesky(0.5 * (gram + gram.T))
    b = jax.scipy.linalg.solve_triangular(chol, y, lower=True)                 # (ell, n)
    u, sing, _ = jnp.linalg.svd(b.T, full_matrices=False)
    lam = jnp.maximum(sing[:k] ** 2 - nu, 0.0)
    vectors = jax.vmap(unflat)(u[:, :k].T)
    return vectors, lam


def gn_solve(jac: Callable, jac_t: Callable, v: tuple, departures: tuple, maxiter: int, rtol: float = 1.0e-3):
    """Solve ``(I + J^T J) dv = -(v + J^T d)`` by CG entirely inside ``lax.while_loop``.

    Returns ``(dv, relative residual, iterations, gradient norm)``. The weights are
    already inside ``jac``/``jac_t``, and ``departures`` are the weighted ``W^{1/2} d``.
    """
    return gn_solve_lmp(jac, jac_t, v, departures, maxiter, rtol)[:4]


def window_cost(step: Step, h_op: Callable, apply: Callable, sqrt_b: Callable, bg: ModelState,
                observations: tuple, weights: tuple, nsteps: int, v: tuple, *, weak: bool = True) -> jax.Array:
    """The nonlinear 4D-Var cost ``J(v)`` as one traceable program.

    The window is a ``lax.scan`` of the model step under ``jax.checkpoint``, so
    reverse mode stores one state per step (as the tape does) and recomputes the
    step's intermediates. ``jax.grad`` of this function is the exact adjoint of the
    whole window, and ``jax.jvp(jax.grad(...))`` the exact Hessian-vector product
    (second-order adjoint, forward over reverse).
    """
    z0 = sqrt_b(v[0])
    x0 = apply(bg, z0)
    body = jax.checkpoint(lambda x, _: (step(x), None))
    end = lax.scan(body, x0, None, length=nsteps)[0]
    z1 = sqrt_b(v[1]) if weak else jnp.zeros_like(z0)
    x1 = apply(end, z1)
    d0 = weights[0] * (h_op(x0) - observations[0])
    d1 = weights[1] * (h_op(x1) - observations[1])
    return 0.5 * (tree_dot(v, v) + jnp.vdot(d0, d0) + jnp.vdot(d1, d1))


def newton_hvp(cost: Callable, v: tuple, p: tuple) -> tuple:
    """Exact ``nabla^2 J(v) p`` = Gauss-Newton term + sum_i (W d)_i nabla^2 F_i(v) p."""
    return jax.jvp(jax.grad(cost), (v,), (p,))[1]


__all__ = ["stack_states", "tangent_window", "adjoint_window", "tree_dot", "gn_operators", "gn_solve",
           "gn_solve_lmp", "lmp_apply", "ritz_from_cg", "subwindow_tangent", "subwindow_adjoint", "window_cost", "newton_hvp", "nystrom_gn",
           "orthonormal_ritz"]
