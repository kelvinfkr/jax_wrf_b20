#!/usr/bin/env python3
"""Check that compiled single-step tangent-linear/adjoint maps match the per-kernel ones.

Builds one case, advances a few steps, then compares at that state:
  * compiled vs per-kernel tangent-linear and adjoint (relative max difference),
  * the dot-product identity <TL dx, g> = <dx, AD g> for both,
  * wall time per call after compilation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmark_real_cases import _background_ds, _derivative_ops, CASES, _time
from wrf_jax.data.wrf_case_builder import build_case_from_era5
from wrf_jax.differentiable.rollout import init_state_from_assembly, make_differentiable_step
from wrf_jax.runtime import assemble_runtime


def _random_like(arrays, key):
    keys = jax.random.split(key, len(arrays))
    out = []
    for k, a in zip(keys, arrays):
        a = jnp.asarray(a)
        if jnp.issubdtype(a.dtype, jnp.floating):
            scale = jnp.maximum(jnp.std(a), 1e-12)
            out.append((jax.random.normal(k, a.shape, a.dtype) * scale * 1e-3).astype(a.dtype))
        else:
            out.append(jnp.zeros_like(a))
    return tuple(out)


def _dot(a, b):
    return float(sum(jnp.vdot(x.astype(jnp.float64) if x.dtype == jnp.float64 else x, y)
                     for x, y in zip(a, b) if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating)))


def _rel(a, b):
    num = max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(a, b) if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating))
    den = max(float(jnp.max(jnp.abs(y))) for y in b if jnp.issubdtype(jnp.asarray(y).dtype, jnp.floating))
    return num / max(den, 1e-30)


def _timed(fn, *args, repeat=3):
    out = jax.block_until_ready(fn(*args))
    t0 = perf_counter()
    for _ in range(repeat):
        out = jax.block_until_ready(fn(*args))
    return out, (perf_counter() - t0) / repeat


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", default="great_plains", choices=CASES)
    p.add_argument("--physics-mode", default="dynamics_only", choices=("dynamics_only", "conus"))
    p.add_argument("--nx", type=int, default=16)
    p.add_argument("--ny", type=int, default=16)
    p.add_argument("--nz", type=int, default=12)
    p.add_argument("--dx", type=float, default=4000.0)
    p.add_argument("--dt", type=int, default=20)
    p.add_argument("--spinup-steps", type=int, default=3)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--data-root", type=Path, default=Path("event_inputs"))
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    case = CASES[args.case]
    ds, _ = _background_ds(case, args.data_root / case.subdir, _time(case.first_scan), args.offline)
    case_dir = build_case_from_era5(ds, args.cases_dir / args.case, nx=args.nx, ny=args.ny, nz=args.nz,
                                    dx=args.dx, dt=args.dt, physics_mode=args.physics_mode)
    assembly = assemble_runtime(case_dir)
    state = init_state_from_assembly(assembly)
    step = make_differentiable_step(assembly, smooth_physics=True)
    fwd = jax.jit(step)
    for _ in range(args.spinup_steps):
        state = fwd(state)
    state = jax.block_until_ready(state)

    dx = _random_like(state.arrays, jax.random.PRNGKey(0))
    g = _random_like(state.arrays, jax.random.PRNGKey(1))
    report = {"case": args.case, "physics_mode": args.physics_mode, "grid": [args.nx, args.ny, args.nz],
              "device": jax.devices()[0].device_kind}
    results = {}
    for name, compiled in (("per_kernel", False), ("compiled", True)):
        tl, ad = _derivative_ops(step, compiled=compiled)
        t0 = perf_counter()
        jax.block_until_ready(tl(state, dx)); jax.block_until_ready(ad(state, g))
        first = perf_counter() - t0
        tl_out, tl_s = _timed(tl, state, dx)
        ad_out, ad_s = _timed(ad, state, g)
        lhs, rhs = _dot(tl_out, g), _dot(dx, ad_out)
        results[name] = (tl_out, ad_out)
        report[name] = {"first_call_s": first, "tl_s": tl_s, "ad_s": ad_s,
                        "dot_lhs": lhs, "dot_rhs": rhs, "dot_rel_err": abs(lhs - rhs) / max(abs(lhs), 1e-30),
                        "finite": bool(all(bool(jnp.all(jnp.isfinite(x))) for x in tl_out + ad_out
                                           if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating)))}
        print(name, json.dumps(report[name]), flush=True)
    report["tl_rel_diff"] = _rel(results["compiled"][0], results["per_kernel"][0])
    report["ad_rel_diff"] = _rel(results["compiled"][1], results["per_kernel"][1])
    report["speedup_tl"] = report["per_kernel"]["tl_s"] / report["compiled"]["tl_s"]
    report["speedup_ad"] = report["per_kernel"]["ad_s"] / report["compiled"]["ad_s"]
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_kernel", "compiled")}, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
