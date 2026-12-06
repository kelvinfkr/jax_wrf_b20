#!/usr/bin/env python3
"""Cost and fidelity of multi-resolution Gauss-Newton products vs grid size.

For each fine grid size ``nx`` (spacing ``dx``) a coarse case with ``nx/2`` points
at ``2 dx`` is built from the same ERA5 file. Both models are linearized about
their own trajectory over a window of ``--window`` steps. The coarse trajectory
starts from the restricted fine state, as in multi-incremental 4D-Var. For a
smooth random increment ``p`` (Gaussian-filtered noise) the script measures:

* the wall time of the window Gauss-Newton product ``J^T J p`` on the fine grid
  (one TL sweep and one AD sweep) and the same product through the coarse grid,
  ``R^T M_c'^T P^T P M_c' R p``. Here "observations" are the full state at every
  ``--obs-every`` steps, compared with a few fields;
* fidelity: the cosine between the fine and multi-resolution ``J p``, and the
  ratio of their Rayleigh quotients ``p^T J^T J p``.

GPUs at small grid sizes are latency-bound, so the ratio of costs depends
strongly on ``nx``. Measuring it over sizes is the point.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_real_cases as B  # noqa: E402
from wrf_jax.core.state import ModelState  # noqa: E402
from wrf_jax.da.multires import restrict, transfer_pair  # noqa: E402

MP_ONLY = {"cu_physics": 0, "ra_lw_physics": 0, "ra_sw_physics": 0, "bl_pbl_physics": 0,
           "sf_sfclay_physics": 0, "sf_surface_physics": 0}
OBS_FIELDS = ("t_2", "u_2", "v_2", "qvapor")


def _build(ds, root, nx, nz, dx, dt, physics):
    d = B.build_case_from_era5(ds, root / f"mr_{physics}_{nx}_{int(dx)}", nx=nx, ny=nx, nz=nz, dx=dx, dt=dt,
                               physics_mode="dynamics_only" if physics == "dynamics_only" else "conus",
                               physics_overrides=MP_ONLY if physics == "mp_only" else None)
    asm = B.assemble_runtime(d)
    return asm, B.init_state_from_assembly(asm)


def _timed(fn, *a, reps=3):
    t0 = perf_counter()
    out = jax.block_until_ready(fn(*a))
    first = perf_counter() - t0
    best = np.inf
    for _ in range(reps):
        t0 = perf_counter()
        out = jax.block_until_ready(fn(*a))
        best = min(best, perf_counter() - t0)
    return out, first, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="great_plains")
    p.add_argument("--sizes", default="28,56,96,128")
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--dx", type=float, default=4000.0)
    p.add_argument("--dt", type=float, default=20.0)
    p.add_argument("--window", type=int, default=18)
    p.add_argument("--obs-every", type=int, default=3)
    p.add_argument("--physics", choices=("mp_only", "dynamics_only"), default="mp_only")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    case = B.CASES[args.case]
    ds, _ = B._background_ds(case, args.data_root / case.subdir, B._time(case.first_scan), False)
    report = {"config": {k: str(v) for k, v in vars(args).items()}, "device": jax.devices()[0].device_kind, "rows": []}
    obs_steps = set(range(0, args.window + 1, args.obs_every))
    rng = np.random.default_rng(0)

    for nx in (int(s) for s in args.sizes.split(",")):
        row = {"nx": nx}
        try:
            asm_f, x_f = _build(ds, args.cases_dir, nx, args.nz, args.dx, args.dt, args.physics)
            asm_c, _ = _build(ds, args.cases_dir, nx // 2, args.nz, 2 * args.dx, args.dt, args.physics)
            names = x_f.array_names
            sel = [i for i, n in enumerate(names) if n in OBS_FIELDS]
            kern_f = B.make_differentiable_step(asm_f, smooth_physics=True)
            kern_c = B.make_differentiable_step(asm_c, smooth_physics=True)
            step_f, step_c = jax.jit(kern_f), jax.jit(kern_c)
            tan_f, adj_f = B._derivative_ops(kern_f, compiled=True)
            tan_c, adj_c = B._derivative_ops(kern_c, compiled=True)
            r_, rt_, p_, pt_ = transfer_pair(names, x_f.arrays, restrict(names, x_f.arrays))
            r, rt, pr, pt = jax.jit(r_), jax.jit(rt_), jax.jit(p_), jax.jit(pt_)

            traj_f, x = [x_f], x_f
            for _ in range(args.window):
                x = step_f(x)
                traj_f.append(x)
            xc = ModelState(names, r(x_f.arrays), x_f.time)
            traj_c = [xc]
            for _ in range(args.window):
                xc = step_c(xc)
                traj_c.append(xc)

            def pick(arrs):
                return tuple(arrs[i] for i in sel)

            def zeros_like_state(s):
                return tuple(jnp.zeros_like(a) for a in s.arrays)

            def gn_fine(dx0):
                outs, dx = [], dx0
                for k in range(args.window + 1):
                    if k in obs_steps:
                        outs.append(pick(dx))
                    if k < args.window:
                        dx = tan_f(traj_f[k], dx)
                g = zeros_like_state(traj_f[-1])
                for k in range(args.window, -1, -1):
                    if k < args.window:
                        g = adj_f(traj_f[k], g)
                    if k in obs_steps:
                        y = outs.pop()
                        g = tuple(a + (y[sel.index(i)] if i in sel else 0.0) for i, a in enumerate(g))
                return g

            def jp_fine(dx0):
                outs, dx = [], dx0
                for k in range(args.window + 1):
                    if k in obs_steps:
                        outs.append(pick(dx))
                    if k < args.window:
                        dx = tan_f(traj_f[k], dx)
                return outs

            def gn_coarse(dx0):
                outs, dxc = [], r(dx0)
                for k in range(args.window + 1):
                    if k in obs_steps:
                        outs.append(pick(pr(dxc)))
                    if k < args.window:
                        dxc = tan_c(traj_c[k], dxc)
                g = zeros_like_state(traj_c[-1])
                for k in range(args.window, -1, -1):
                    if k < args.window:
                        g = adj_c(traj_c[k], g)
                    if k in obs_steps:
                        y = outs.pop()
                        full = tuple(y[sel.index(i)] if i in sel else jnp.zeros_like(a)
                                     for i, a in enumerate(traj_f[0].arrays))
                        g = tuple(a + b for a, b in zip(g, pt(full)))
                return rt(g)

            def jp_coarse(dx0):
                outs, dxc = [], r(dx0)
                for k in range(args.window + 1):
                    if k in obs_steps:
                        outs.append(pick(pr(dxc)))
                    if k < args.window:
                        dxc = tan_c(traj_c[k], dxc)
                return outs

            # Smooth increment: blurred noise in the observed fields (as the B filter makes them).
            def smooth_noise(a):
                z = jnp.asarray(rng.standard_normal(a.shape), a.dtype)
                if a.ndim >= 3:
                    for ax in (0, 2):
                        for _ in range(4):
                            z = 0.25 * jnp.roll(z, 1, ax) + 0.5 * z + 0.25 * jnp.roll(z, -1, ax)
                return z
            dx0 = tuple(smooth_noise(a) if i in sel else jnp.zeros_like(a)
                        for i, a in enumerate(x_f.arrays))

            gf, first_f, best_f = _timed(gn_fine, dx0)
            gc, first_c, best_c = _timed(gn_coarse, dx0)
            jf = jp_fine(dx0)
            jc = jp_coarse(dx0)
            dot = sum(float(jnp.vdot(a, b)) for ya, yb in zip(jf, jc) for a, b in zip(ya, yb))
            nf = np.sqrt(sum(float(jnp.vdot(a, a)) for y in jf for a in y))
            nc = np.sqrt(sum(float(jnp.vdot(a, a)) for y in jc for a in y))
            row.update(fine_s=best_f, coarse_s=best_c, speedup=best_f / best_c,
                       fine_first_s=first_f, coarse_first_s=first_c,
                       jp_cosine=dot / (nf * nc), rayleigh_ratio=(nc * nc) / (nf * nf),
                       finite=bool(all(bool(jnp.all(jnp.isfinite(a))) for a in gf + gc)))
        except Exception as exc:  # e.g. out of memory at the largest size
            row["error"] = repr(exc)[:400]
        report["rows"].append(row)
        print(json.dumps(row), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
