#!/usr/bin/env python3
"""Time one model step: forward, tangent-linear (jvp) and adjoint (vjp), compiled.

Separates compile time from run time so slow derivative steps can be located.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp

import benchmark_real_cases as brc
from wrf_jax.core.state import ModelState
from wrf_jax.data.wrf_case_builder import build_case_from_era5
from wrf_jax.differentiable.rollout import init_state_from_assembly, make_differentiable_step
from wrf_jax.runtime import assemble_runtime


def _timed(fn, *a, reps=3):
    t0 = perf_counter()
    jax.block_until_ready(fn(*a))
    first = perf_counter() - t0
    times = []
    for _ in range(reps):
        t0 = perf_counter()
        jax.block_until_ready(fn(*a))
        times.append(perf_counter() - t0)
    return {"first_call_s": first, "run_s": min(times)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="great_plains")
    p.add_argument("--physics-mode", default="conus")
    p.add_argument("--nx", type=int, default=28)
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--smooth", choices=("yes", "no", "both"), default="both")
    p.add_argument("--override", default="", help="physics flag overrides, e.g. mp_physics=8,cu_physics=0")
    p.add_argument("--skip-tangent", action="store_true")
    p.add_argument("--pure", action="store_true", help="trace with pure_elementwise() (no Pallas kernels)")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    overrides = {k: int(v) for k, v in (kv.split("=") for kv in args.override.split(",") if kv)}
    case = brc.CASES[args.case]
    start = brc._time(case.first_scan)
    ds, _ = brc._background_ds(case, args.data_root / case.subdir, start, False)
    case_dir = Path(build_case_from_era5(ds, args.cases_dir / args.case, nx=args.nx, ny=args.nx, nz=args.nz,
                                         dx=4000.0, dt=20, physics_mode=args.physics_mode,
                                         physics_overrides=overrides))
    assembly = assemble_runtime(case_dir)
    state = init_state_from_assembly(assembly)
    report = {"case": args.case, "physics_mode": args.physics_mode, "grid": [args.nx, args.nx, args.nz],
              "device": jax.devices()[0].device_kind, "overrides": overrides, "runs": {}}
    if args.pure:
        from wrf_jax.core.elementwise import _PURE

        _PURE[0] = True
        report["pure_elementwise"] = True
    for smooth in ((True, False) if args.smooth == "both" else (args.smooth == "yes",)):
        step = make_differentiable_step(assembly, smooth_physics=smooth)
        fwd = jax.jit(lambda a: step(ModelState(state.array_names, a, state.time)).arrays)
        tl = jax.jit(lambda a, d: jax.jvp(lambda x: step(ModelState(state.array_names, x, state.time)).arrays,
                                          (a,), (d,))[1])
        ad = jax.jit(lambda a, g: jax.vjp(lambda x: step(ModelState(state.array_names, x, state.time)).arrays,
                                          a)[1](g)[0])
        ones = jax.tree_util.tree_map(lambda x: jnp.ones_like(x) * 1e-3 if jnp.issubdtype(x.dtype, jnp.floating)
                                      else x, state.arrays)
        row = {}
        todo = [("forward", fwd, (state.arrays,)), ("tangent", tl, (state.arrays, ones)),
                ("adjoint", ad, (state.arrays, ones))]
        for name, fn, a in [t for t in todo if not (args.skip_tangent and t[0] == "tangent")]:
            try:
                row[name] = _timed(fn, *a)
            except Exception as exc:
                row[name] = {"error": repr(exc)[:300]}
            print(f"smooth={smooth} {name}: {row[name]}", flush=True)
            report["runs"]["smooth" if smooth else "exact"] = row
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2))
        report["runs"]["smooth" if smooth else "exact"] = row
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
