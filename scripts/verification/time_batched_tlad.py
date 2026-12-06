#!/usr/bin/env python3
"""Throughput of batched derivative sweeps: k directions in one compiled step.

At convective-scale domain sizes one tangent-linear (TL) or adjoint (AD) step
leaves a GPU mostly idle. ``jax.vmap`` over the perturbation (TL), cotangent
(AD) or the whole state (forward ensemble) turns k sequential sweeps into one
wider program. This script reports, for each k, the wall time of the batched
step and the cost per direction relative to k = 1.

Per-direction cost well below 1 is what makes multi-direction algorithms
cheap on a GPU: randomized low-rank Hessians (posterior covariance in two
batched sweeps), block Krylov solvers, and ensemble-variational hybrids.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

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
    return {"compile_and_first_s": first, "run_s": min(times)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="great_plains")
    p.add_argument("--physics-mode", default="dynamics_only")
    p.add_argument("--override", default="")
    p.add_argument("--nx", type=int, default=28)
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--ks", default="1,2,4,8,16")
    p.add_argument("--modes", default="tangent,adjoint,forward")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    overrides = {k: int(v) for k, v in (kv.split("=") for kv in args.override.split(",") if kv)}
    case = brc.CASES[args.case]
    ds, _ = brc._background_ds(case, args.data_root / case.subdir, brc._time(case.first_scan), False)
    case_dir = Path(build_case_from_era5(ds, args.cases_dir / f"{args.case}_{args.physics_mode}", nx=args.nx,
                                         ny=args.nx, nz=args.nz, dx=4000.0, dt=20,
                                         physics_mode=args.physics_mode, physics_overrides=overrides))
    assembly = assemble_runtime(case_dir)
    state = init_state_from_assembly(assembly)
    step = make_differentiable_step(assembly, smooth_physics=True)
    names, time = state.array_names, state.time

    def f(a):
        return step(ModelState(names, a, time)).arrays

    def tl(a, d):
        return jax.jvp(f, (a,), (d,))[1]

    def ad(a, g):
        return jax.vjp(f, a)[1](g)[0]

    fns = {
        "tangent": jax.jit(jax.vmap(tl, in_axes=(None, 0))),
        "adjoint": jax.jit(jax.vmap(ad, in_axes=(None, 0))),
        "forward": jax.jit(jax.vmap(f)),
    }
    rng = np.random.default_rng(0)
    floating = [jnp.issubdtype(x.dtype, jnp.floating) for x in state.arrays]
    report = {"case": args.case, "physics_mode": args.physics_mode, "overrides": overrides,
              "grid": [args.nx, args.nx, args.nz], "device": jax.devices()[0].device_kind,
              "state_floats": int(sum(x.size for x, fl in zip(state.arrays, floating) if fl)), "rows": []}
    for mode in args.modes.split(","):
        base = None
        for k in (int(x) for x in args.ks.split(",")):
            def batch(scale):
                return tuple(jnp.asarray(x)[None] + scale * jnp.asarray(rng.standard_normal((k,) + x.shape), x.dtype)
                             if fl else jnp.broadcast_to(x, (k,) + x.shape)
                             for x, fl in zip(state.arrays, floating))
            if mode == "forward":
                a = (batch(1e-4),)
            else:
                d = tuple(jnp.asarray(rng.standard_normal((k,) + x.shape), x.dtype) * 1e-3 if fl
                          else jnp.zeros((k,) + x.shape, x.dtype) for x, fl in zip(state.arrays, floating))
                a = (state.arrays, d)
            try:
                row = _timed(fns[mode], *a)
            except Exception as exc:  # e.g. out of memory at large k
                row = {"error": repr(exc)[:300]}
            row.update(mode=mode, k=k)
            if "run_s" in row:
                base = row["run_s"] if k == 1 else base
                if base:
                    row["per_direction_vs_k1"] = row["run_s"] / (k * base)
            report["rows"].append(row)
            print(json.dumps(row), flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
