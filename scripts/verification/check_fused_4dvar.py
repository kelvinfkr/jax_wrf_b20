#!/usr/bin/env python3
"""Verify the fused incremental 4D-Var operators on the real WRF-JAX model.

Builds one case exactly as ``benchmark_real_cases.py`` does (same zero-WPS
background, seeded rain, control space and composite radar observations), runs
the nonlinear window from a random control ``v`` and checks, at that point:

1. adjoint identity: ``<J p, w> = <p, J^T w>`` for random ``p``, ``w``
   (relative error; float32 rounding is about 1e-6 to 1e-5);
2. fusion is exact: the fused-window ``J p`` and ``J^T w`` equal the per-step
   loop used before (relative difference);
3. Taylor test of the full nonlinear cost
   ``J(v) = 1/2|v|^2 + 1/2|W^{1/2}(F(v) - y)|^2`` with gradient
   ``g = v + J^T W^{1/2} d``: ``r(eps) = |J(v + eps p) - J(v) - eps <g, p>|`` must fall
   about 100x per 10x smaller ``eps`` (second order) until rounding takes over,
   i.e. the adjoint gives the derivative of the discrete nonlinear model;
4. speed: the same ``n`` CG iterations as one compiled program vs the host
   loop over compiled per-step maps, and agreement of the two solutions.
"""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import benchmark_real_cases as brc
from wrf_jax.core.elementwise import pure_elementwise
from wrf_jax.core.state import ModelState
from wrf_jax.da.fused_4dvar import (gn_operators, gn_solve, gn_solve_lmp, newton_hvp, stack_states, tree_dot,
                                    window_cost)
from wrf_jax.data.wrf_case_builder import build_case_from_era5
from wrf_jax.differentiable.rollout import init_state_from_assembly, make_differentiable_step
from wrf_jax.runtime import assemble_runtime


def _rel(a, b) -> float:
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    num = max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(la, lb))
    den = max(float(jnp.max(jnp.abs(y))) for y in lb)
    return num / max(den, 1e-30)


def _per_step_operators(ops, h_op, cs, bg, z0, end, z1, tape, weights, weak=True):
    """The pre-fusion operators: host loop over compiled single-step TL/AD maps."""
    names = bg.array_names
    x0, x1 = cs.apply(bg, z0), cs.apply(end, z1)

    def h_at(x):
        return lambda a: h_op(ModelState(names, a, x.time))

    def init_map(z):
        return cs.apply(bg, z).arrays

    def end_map(a, z):
        return cs.apply(ModelState(names, a, end.time), z).arrays

    def jac(p):
        dx = jax.jvp(init_map, (z0,), (cs.sqrt_b(p[0]),))[1]
        o0 = jax.jvp(h_at(x0), (x0.arrays,), (dx,))[1]
        for state in tape:
            dx = ops[0](state, dx)
        dx1 = jax.jvp(end_map, (end.arrays, z1), (dx, cs.sqrt_b(p[1])))[1]
        o1 = jax.jvp(h_at(x1), (x1.arrays,), (dx1,))[1]
        return (weights[0] * o0, weights[1] * o1)

    def jac_t(w):
        w0, w1 = weights[0] * w[0], weights[1] * w[1]
        (g,) = jax.vjp(h_at(x1), x1.arrays)[1](w1)
        g, g_z1 = jax.vjp(end_map, end.arrays, z1)[1](g)
        for state in reversed(tape):
            g = ops[1](state, g)
        (g_h0,) = jax.vjp(h_at(x0), x0.arrays)[1](w0)
        g = jax.tree_util.tree_map(jnp.add, g, g_h0)
        (g_z0,) = jax.vjp(init_map, z0)[1](g)
        return (cs.sqrt_b(g_z0), cs.sqrt_b(g_z1) if weak else jnp.zeros_like(g_z1))

    return jac, jac_t


def _host_cg(jac, jac_t, v, dep, n):
    rhs = jax.tree_util.tree_map(lambda a, b: -(a + b), v, jac_t(dep))
    dv = jax.tree_util.tree_map(jnp.zeros_like, v)
    r, p = rhs, rhs
    rr = float(tree_dot(r, r))
    for _ in range(n):
        ap = jax.tree_util.tree_map(jnp.add, p, jac_t(jac(p)))
        alpha = rr / float(tree_dot(p, ap))
        dv = jax.tree_util.tree_map(lambda x, y: x + alpha * y, dv, p)
        r = jax.tree_util.tree_map(lambda x, y: x - alpha * y, r, ap)
        rr_new = float(tree_dot(r, r))
        p = jax.tree_util.tree_map(lambda x, y: x + (rr_new / rr) * y, r, p)
        rr = rr_new
    return jax.block_until_ready(dv)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", default="great_plains", choices=list(brc.CASES))
    p.add_argument("--physics-mode", choices=("conus", "dynamics_only"), default="dynamics_only")
    p.add_argument("--nx", type=int, default=28)
    p.add_argument("--ny", type=int, default=28)
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--dx", type=float, default=4000.0)
    p.add_argument("--dt", type=int, default=20)
    p.add_argument("--steps", type=int, default=10, help="model steps in the window")
    p.add_argument("--control", choices=("rain", "multi", "full"), default="full")
    p.add_argument("--cg-iters", type=int, default=5)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--only-second-order", action="store_true", help="run only the exact-Hessian vs GN check")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    case = brc.CASES[args.case]
    data_dir = args.data_root / case.subdir
    start = brc._time(case.first_scan)
    ds, _ = brc._background_ds(case, data_dir, start, args.offline)
    case_dir = Path(build_case_from_era5(ds, args.cases_dir / args.case, nx=args.nx, ny=args.ny, nz=args.nz,
                                         dx=args.dx, dt=args.dt, physics_mode=args.physics_mode))
    assembly = assemble_runtime(case_dir)
    raw = init_state_from_assembly(assembly)
    static = brc.extract_static_fields(assembly)
    nx, _, ny, _ = raw.as_dict()["moist"].shape
    lat, lon = brc.extract_lat_lon_2d(static, nx=nx, ny=ny)
    interior = np.zeros((nx, ny), dtype=bool)
    interior[5: args.nx - 5, 5: args.ny - 5] = True
    basis = brc._rain_basis(raw, static, interior)
    cs = brc._control_space(args.control, raw, static, interior)
    rain = raw.as_dict()["moist"][..., 3]
    bg = brc._replace_rain(raw, rain + brc.RAIN_SCALE * basis)
    radars = [brc._radar_scan(case, data_dir, stamp, lat, lon, interior, offline=args.offline)
              for stamp in (start, start + timedelta(minutes=5))]

    per_kernel = make_differentiable_step(assembly, smooth_physics=True)
    step = jax.jit(per_kernel)
    ops = brc._derivative_ops(per_kernel, compiled=True)

    def h_op(s):
        return brc.observe_composite_reflectivity_dbz(s, static)

    weights = tuple(jnp.asarray(r.mask, jnp.float32) / jnp.asarray(r.err, jnp.float32) for r in radars)
    key = jax.random.PRNGKey(0)
    k = jax.random.split(key, 6)
    shape, dtype = cs.zeros().shape, cs.zeros().dtype
    v = (0.3 * jax.random.normal(k[0], shape, dtype), 0.3 * jax.random.normal(k[1], shape, dtype))

    def nonlinear(v):
        z0, z1 = cs.sqrt_b(v[0]), cs.sqrt_b(v[1])
        x0 = cs.apply(bg, z0)
        end, tape = brc._rollout(step, x0, args.steps, tape=True)
        x1 = cs.apply(end, z1)
        dep = tuple(w * (h_op(x) - r.dbz) for w, x, r in zip(weights, (x0, x1), radars))
        cost = 0.5 * float(tree_dot(v, v)) + 0.5 * float(tree_dot(dep, dep))
        return cost, (z0, z1, end, tape, dep)

    report = {"case": args.case, "physics_mode": args.physics_mode, "grid": [args.nx, args.ny, args.nz],
              "window_steps": args.steps, "control": args.control, "device": jax.devices()[0].device_kind,
              "controls": int(2 * np.prod(shape)),
              "observations": int(sum(float(r.mask.sum()) for r in radars))}
    cost, (z0, z1, end, tape, dep) = nonlinear(v)
    stacked = stack_states(tape)

    fused_ops = jax.jit(lambda bg, z0, end, z1, stacked, weights, p, w: (
        lambda jj: (jj[0](p), jj[1](w)))(gn_operators(per_kernel, h_op, cs.apply, cs.sqrt_b, bg, z0, end, z1,
                                                      stacked, weights)))
    loop_jac, loop_jac_t = _per_step_operators(ops, h_op, cs, bg, z0, end, z1, tape, weights)

    pdir = (jax.random.normal(k[2], shape, dtype), jax.random.normal(k[3], shape, dtype))
    report["_observations"] = tuple(r.dbz for r in radars)
    if args.only_second_order:
        _second_order(report, args, per_kernel, h_op, cs, bg, z0, end, z1, stacked, weights, v, pdir)
        print("second order:", report["second_order"], "curvature fd:", report["curvature_fd"], flush=True)
        return
    wdir = tuple(jax.random.normal(kk, d.shape, d.dtype) * (wt > 0) for kk, d, wt in zip(k[4:], dep, weights))
    jp_f, jtw_f = jax.block_until_ready(fused_ops(bg, z0, end, z1, stacked, weights, pdir, wdir))
    jp_l, jtw_l = loop_jac(pdir), loop_jac_t(wdir)

    lhs, rhs = float(tree_dot(jp_f, wdir)), float(tree_dot(pdir, jtw_f))
    report["adjoint_dot_product"] = {"<Jp,w>": lhs, "<p,J^T w>": rhs,
                                     "relative_error": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)}
    report["fused_vs_per_step"] = {"J p": _rel(jp_f, jp_l), "J^T w": _rel(jtw_f, jtw_l)}
    print("adjoint:", report["adjoint_dot_product"], "fusion:", report["fused_vs_per_step"], flush=True)
    _save(args, report)

    # Taylor test of the nonlinear cost along a direction (gradient from the fused adjoint).
    grad = jax.tree_util.tree_map(jnp.add, v, jax.jit(lambda *a: gn_operators(
        per_kernel, h_op, cs.apply, cs.sqrt_b, *a[:6])[1](a[6]))(bg, z0, end, z1, stacked, weights, dep))
    slope = float(tree_dot(grad, pdir))
    rows = []
    for eps in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4):
        trial = jax.tree_util.tree_map(lambda a, b: (a + eps * b).astype(a.dtype), v, pdir)
        c_eps, _ = nonlinear(trial)
        rows.append({"eps": eps, "first_order_residual": abs(c_eps - cost - eps * slope),
                     "zeroth_order_residual": abs(c_eps - cost)})
    for a, b in zip(rows, rows[1:]):
        b["order"] = float(np.log(a["first_order_residual"] / max(b["first_order_residual"], 1e-30))
                           / np.log(a["eps"] / b["eps"]))
    report["taylor_test"] = {"cost": cost, "directional_derivative": slope, "rows": rows}
    print("taylor:", json.dumps(rows), flush=True)
    _save(args, report)

    # Second order: the exact Hessian (forward over reverse through the fused window)
    # against the Gauss-Newton matrix, and jax.grad of the fused window against v + J^T d.
    observations = tuple(r.dbz for r in radars)
    cost_fn = lambda vv: window_cost(per_kernel, h_op, cs.apply, cs.sqrt_b, bg, observations, weights,
                                     args.steps, vv)
    t0 = perf_counter()
    grad_window = jax.block_until_ready(jax.jit(jax.grad(cost_fn))(v))
    report["window_gradient"] = {"relative_difference_vs_tape_adjoint": _rel(grad_window, grad),
                                 "cost_window": float(jax.jit(cost_fn)(v)), "cost_tape": cost,
                                 "seconds_incl_compile": perf_counter() - t0}
    _save(args, report)
    _second_order(report, args, per_kernel, h_op, cs, bg, z0, end, z1, stacked, weights, v, pdir)

    # Speed: n CG iterations, one compiled program vs host loop over per-step maps.
    n = args.cg_iters
    solve = jax.jit(lambda bg, z0, end, z1, stacked, weights, dep, v: gn_solve(
        *gn_operators(per_kernel, h_op, cs.apply, cs.sqrt_b, bg, z0, end, z1, stacked, weights),
        v, dep, n, rtol=0.0))
    t0 = perf_counter()
    dv_f = jax.block_until_ready(solve(bg, z0, end, z1, stacked, weights, dep, v)[0])
    compile_s = perf_counter() - t0
    t0 = perf_counter()
    dv_f = jax.block_until_ready(solve(bg, z0, end, z1, stacked, weights, dep, v)[0])
    fused_s = perf_counter() - t0
    _host_cg(loop_jac, loop_jac_t, v, dep, 1)  # warm the per-step maps
    t0 = perf_counter()
    dv_l = _host_cg(loop_jac, loop_jac_t, v, dep, n)
    loop_s = perf_counter() - t0
    report["cg_speed"] = {"iterations": n, "fused_s": fused_s, "fused_compile_s": compile_s,
                          "per_step_loop_s": loop_s, "speedup": loop_s / fused_s,
                          "solution_relative_difference": _rel(tuple(dv_f), dv_l)}
    print("speed:", report["cg_speed"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _save(args, report)
    try:
        _lmp_section(report, args, per_kernel, h_op, cs, bg, z0, end, z1, stacked, weights, dep, v, cost, nonlinear)
    except Exception as exc:  # keep the verified sections if this optional one fails
        report["lmp"] = {"error": repr(exc)}
        print("lmp failed:", repr(exc), flush=True)
    _save(args, report)


def _second_order(report, args, per_kernel, h_op, cs, bg, z0, end, z1, stacked, weights, v, pdir):
    observations = report["_observations"]
    cost_fn = lambda vv: window_cost(per_kernel, h_op, cs.apply, cs.sqrt_b, bg, observations, weights,
                                     args.steps, vv)
    # Forward-over-reverse needs the plain-JAX element bodies (see pure_elementwise); the
    # Gauss-Newton product is taken in the same mode so the difference is only the dropped term.
    try:
        with pure_elementwise():
            hvp_exact = jax.block_until_ready(jax.jit(lambda pp: newton_hvp(cost_fn, v, pp))(pdir))
            hvp_gn = jax.block_until_ready(jax.jit(lambda *a: (lambda jj: jax.tree_util.tree_map(
                jnp.add, a[7], jj[1](jj[0](a[7]))))(gn_operators(per_kernel, h_op, cs.apply, cs.sqrt_b, *a[:6])))(
                bg, z0, end, z1, stacked, weights, None, pdir))
        diff = jax.tree_util.tree_map(jnp.subtract, hvp_exact, hvp_gn)
        report["second_order"] = {
            "|H p - H_GN p| / |H_GN p|": float(jnp.sqrt(tree_dot(diff, diff) / tree_dot(hvp_gn, hvp_gn))),
            "p^T H p": float(tree_dot(pdir, hvp_exact)), "p^T H_GN p": float(tree_dot(pdir, hvp_gn)),
            "elementwise": "plain JAX bodies (pure_elementwise)",
        }
    except Exception as exc:  # keep the other sections
        import traceback

        traceback.print_exc()
        report["second_order"] = {"error": repr(exc)[:500]}
    # The reflectivity operator Z ~ (rho q)^1.75 is C^1 but not C^2 at q = 0, so the exact
    # Hessian is undefined in clear-air cells (AD gives inf * 0). Measure the curvature the
    # Gauss-Newton model leaves out with finite differences of the exact gradient instead.
    try:
        grad_fn = jax.jit(jax.grad(cost_fn))
        gn_fn = jax.jit(lambda *a: (lambda jj: jax.tree_util.tree_map(
            jnp.add, a[7], jj[1](jj[0](a[7]))))(gn_operators(per_kernel, h_op, cs.apply, cs.sqrt_b, *a[:6])))
        hgn = gn_fn(bg, z0, end, z1, stacked, weights, None, pdir)
        g0 = grad_fn(v)
        rows = []
        for eps in (1e-2, 3e-3, 1e-3):
            g1 = grad_fn(jax.tree_util.tree_map(lambda a, b: (a + eps * b).astype(a.dtype), v, pdir))
            hfd = jax.tree_util.tree_map(lambda x, y: (x - y) / eps, g1, g0)
            d = jax.tree_util.tree_map(jnp.subtract, hfd, hgn)
            rows.append({"eps": eps, "|H_fd p - H_GN p| / |H_GN p|": float(jnp.sqrt(tree_dot(d, d) / tree_dot(hgn, hgn))),
                         "p^T H_fd p": float(tree_dot(pdir, hfd))})
        report["curvature_fd"] = {"p^T H_GN p": float(tree_dot(pdir, hgn)), "rows": rows}
    except Exception as exc:
        report["curvature_fd"] = {"error": repr(exc)[:500]}
    _save(args, report)
    print("window gradient:", report.get("window_gradient"), "second order:", report["second_order"],
          "curvature fd:", report["curvature_fd"], flush=True)



def _save(args, report):
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({k: v for k, v in report.items() if not k.startswith("_")}, indent=2))


def _lmp_section(report, args, per_kernel, h_op, cs, bg, z0, end, z1, stacked, weights, dep, v, cost, nonlinear):
    n = args.cg_iters

    # LMP: Ritz pairs from outer loop 1's CG precondition outer loop 2 (new linearization).
    kmax = min(6, n)

    def lmp_solve(bg, z0, end, z1, stacked, weights, dep, v, precond, harvest):
        jac, jac_t = gn_operators(per_kernel, h_op, cs.apply, cs.sqrt_b, bg, z0, end, z1, stacked, weights)
        dv, rel, its, _, ritz = gn_solve_lmp(jac, jac_t, v, dep, n, rtol=0.0, precond=precond, harvest=harvest)
        b = jax.tree_util.tree_map(lambda a, c: -(a + c), v, jac_t(dep))
        adv = jax.tree_util.tree_map(jnp.add, dv, jac_t(jac(dv)))
        model = 0.5 * tree_dot(dv, adv) - tree_dot(b, dv)   # GN quadratic model decrease
        return dv, rel, model, ritz

    lmp_jit = jax.jit(lmp_solve, static_argnums=(9,))
    dv1, _, _, ritz = lmp_jit(bg, z0, end, z1, stacked, weights, dep, v, None, kmax)
    v2 = jax.tree_util.tree_map(jnp.add, v, dv1)
    cost2, (z0b, z1b, endb, tapeb, depb) = nonlinear(v2)
    stackedb = stack_states(tapeb)
    good = np.asarray(ritz[1]) > 1.0
    precond = (jax.tree_util.tree_map(lambda y: y[good], ritz[0]), ritz[1][good])
    _, rel_cg, model_cg, _ = lmp_jit(bg, z0b, endb, z1b, stackedb, weights, depb, v2, None, 0)
    _, rel_pcg, model_pcg, _ = lmp_jit(bg, z0b, endb, z1b, stackedb, weights, depb, v2, precond, 0)
    report["lmp"] = {"iterations": n, "ritz_values": [float(x) for x in ritz[1]],
                     "ritz_residual_bounds": [float(x) for x in ritz[2]],
                     "outer1_cost": cost, "outer2_cost": cost2,
                     "outer2_cg": {"relative_residual": float(rel_cg), "quadratic_model": float(model_cg)},
                     "outer2_pcg_lmp": {"relative_residual": float(rel_pcg), "quadratic_model": float(model_pcg)}}
    print("lmp:", report["lmp"], flush=True)


if __name__ == "__main__":
    main()
