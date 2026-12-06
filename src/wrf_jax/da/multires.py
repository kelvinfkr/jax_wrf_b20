"""Two-grid transfer operators for multi-resolution (multi-incremental) 4D-Var.

WRF-JAX arrays use WRF's memory layout ``(i, k, j[, n])`` (2-D: ``(i, j)``) with
``nx + 1`` points in i and ``ny + 1`` in j for *every* field. Mass-point fields use
indices ``0..nx-1`` (the last row is padding). Fields staggered in x (``u``) use
``0..nx``, and likewise for y (``v``). Vertical staggering (``w``, ``ph``) does not
change the horizontal layout. A coarse grid with ``nx_c = nx_f / 2`` and twice the
spacing, centred on the same domain, has:

- coarse mass point ``I`` at the midpoint of fine mass points ``2I`` and ``2I+1``;
- coarse x-face ``I`` on fine x-face ``2I``.

``restrict`` (fine -> coarse) averages mass points pairwise and samples faces
(averaging across the face). ``prolong`` (coarse -> fine) is linear interpolation
on the same stencil geometry. Both are linear maps on the arrays of a
:class:`~wrf_jax.core.state.ModelState`, so their transposes (needed in the adjoint
of the multi-resolution Gauss-Newton product) come from :func:`jax.linear_transpose`.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

X_STAGGERED = ("u_1", "u_2")
Y_STAGGERED = ("v_1", "v_2")


def _kind(name: str) -> tuple[str, str]:
    """(x stencil, y stencil) for a state array: 'mass' or 'face'."""
    return ("face" if name in X_STAGGERED else "mass", "face" if name in Y_STAGGERED else "mass")


def _restrict_axis(a: jax.Array, axis: int, kind: str) -> jax.Array:
    nf = a.shape[axis] - 1                     # fine interior count (memory dim is n + 1)
    nc = nf // 2
    take = lambda idx: jnp.take(a, idx, axis=axis)  # noqa: E731
    if kind == "mass":
        even, odd = take(jnp.arange(0, 2 * nc, 2)), take(jnp.arange(1, 2 * nc, 2))
        pad = take(jnp.array([nf]))
        return jnp.concatenate([0.5 * (even + odd), pad], axis=axis)
    return take(jnp.arange(0, 2 * nc + 1, 2))      # faces 0, 2, ..., nf


def _prolong_axis(c: jax.Array, axis: int, kind: str) -> jax.Array:
    nc = c.shape[axis] - 1
    take = lambda idx: jnp.take(c, idx, axis=axis)  # noqa: E731
    i = jnp.arange(nc)
    if kind == "mass":
        # Fine centre 2I sits 1/4 coarse spacing left of coarse centre I, 2I+1 1/4 right.
        left = 0.75 * take(i) + 0.25 * take(jnp.maximum(i - 1, 0))
        right = 0.75 * take(i) + 0.25 * take(jnp.minimum(i + 1, nc - 1))
        inter = jnp.stack([left, right], axis=axis + 1)
        shape = list(c.shape)
        shape[axis] = 2 * nc
        inter = inter.reshape(shape[:axis] + [2 * nc] + shape[axis + 1:])
        return jnp.concatenate([inter, take(jnp.array([nc]))], axis=axis)
    faces = take(jnp.arange(nc + 1))
    mids = 0.5 * (take(i) + take(i + 1))
    inter = jnp.stack([take(i), mids], axis=axis + 1)
    shape = list(c.shape)
    inter = inter.reshape(shape[:axis] + [2 * nc] + shape[axis + 1:])
    return jnp.concatenate([inter, jnp.take(faces, jnp.array([nc]), axis=axis)], axis=axis)


def _axes(a: jax.Array) -> tuple[int, int]:
    return (0, 1) if a.ndim == 2 else (0, 2)


def restrict_array(name: str, a: jax.Array) -> jax.Array:
    if not jnp.issubdtype(a.dtype, jnp.floating) or a.ndim < 2:
        return a
    kx, ky = _kind(name)
    ax, ay = _axes(a)
    return _restrict_axis(_restrict_axis(a, ax, kx), ay, ky)


def prolong_array(name: str, c: jax.Array) -> jax.Array:
    if not jnp.issubdtype(c.dtype, jnp.floating) or c.ndim < 2:
        return c
    kx, ky = _kind(name)
    ax, ay = _axes(c)
    return _prolong_axis(_prolong_axis(c, ax, kx), ay, ky)


def restrict(names, arrays):
    """Fine -> coarse for a tuple of state arrays (non-float / scalar arrays pass through)."""
    return tuple(restrict_array(n, a) for n, a in zip(names, arrays))


def prolong(names, arrays):
    """Coarse -> fine for a tuple of state arrays."""
    return tuple(prolong_array(n, a) for n, a in zip(names, arrays))


def transfer_pair(names, fine_like, coarse_like):
    """Linear ``(R, R^T, P, P^T)`` on state-array tuples, transposes from ``jax.linear_transpose``.

    Only floating arrays with a horizontal layout are transferred. Others pass through
    ``R``/``P`` unchanged, and their cotangents under ``R^T``/``P^T`` are zeros.
    """
    idx = [i for i, a in enumerate(fine_like) if jnp.issubdtype(a.dtype, jnp.floating) and a.ndim >= 2]

    def sub(arrays):
        return tuple(arrays[i] for i in idx)

    def r_sub(xs):
        return tuple(restrict_array(names[i], x) for i, x in zip(idx, xs))

    def p_sub(xs):
        return tuple(prolong_array(names[i], x) for i, x in zip(idx, xs))

    rt_raw = jax.linear_transpose(r_sub, tuple(jax.ShapeDtypeStruct(fine_like[i].shape, fine_like[i].dtype) for i in idx))
    pt_raw = jax.linear_transpose(p_sub, tuple(jax.ShapeDtypeStruct(coarse_like[i].shape, coarse_like[i].dtype)
                                               for i in idx))

    def scatter(vals, like):
        out = [jnp.zeros_like(a) for a in like]
        for i, v in zip(idx, vals):
            out[i] = v
        return tuple(out)

    def r(arrays):
        out = list(arrays)
        for i, v in zip(idx, r_sub(sub(arrays))):
            out[i] = v
        return tuple(out)

    def p(arrays):
        out = list(arrays)
        for i, v in zip(idx, p_sub(sub(arrays))):
            out[i] = v
        return tuple(out)

    return (r, lambda g: scatter(rt_raw(sub(g))[0], fine_like), p,
            lambda g: scatter(pt_raw(sub(g))[0], coarse_like))


__all__ = ["restrict", "prolong", "restrict_array", "prolong_array", "transfer_pair"]
