"""Bisect the cost of the conus surface/PBL stage adjoint (``_surface_pbl_driver_stage``).

At the stage's actual input after a short spin-up, compile and time the forward and the adjoint
(vjp) of: the surface part (surface layer + land surface), the PBL part (surface part included as
its input, so the difference is the PBL), and the whole stage. Optionally dump the compiled HLO of
each adjoint and a JAX profiler trace, to find the operation whose GPU lowering is slow.

  python scripts/verification/pbl_adjoint_split.py --nx 96 --parts surface,pbl,stage \
      --data-root DATA --cases-dir CASES --out-dir OUT [--dump-hlo] [--trace]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import benchmark_real_cases as B  # noqa: E402
import wrf_jax.core.direct_step as DS  # noqa: E402
import wrf_jax.runtime as R  # noqa: E402


def stage_input(kern, x):
    captured = {}
    orig = DS._apply

    def hook(fn, state, **ctx):
        if fn is not None and getattr(fn, "__name__", "") == "_surface_pbl_driver_stage" and not captured:
            st = dict(state)
            st.update(ctx)
            captured.update(st)
        orig(fn, state, **ctx)

    DS._apply = hook
    try:
        kern(x)
    finally:
        DS._apply = orig
    return captured


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="great_plains")
    p.add_argument("--nx", type=int, default=96)
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--spinup", type=int, default=2)
    p.add_argument("--parts", default="surface,pbl,stage")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--dump-hlo", action="store_true")
    p.add_argument("--trace", action="store_true", help="JAX profiler trace of one adjoint call per part")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    case = B.CASES[args.case]
    ds, _ = B._background_ds(case, args.data_root / case.subdir, B._time(case.first_scan), False)
    d = B.build_case_from_era5(ds, args.cases_dir / f"pbl_split_{args.nx}", nx=args.nx, ny=args.nx, nz=args.nz,
                               dx=4000.0, dt=20.0, physics_mode="conus")
    asm = B.assemble_runtime(d)
    x = B.init_state_from_assembly(asm)
    kern = B.make_differentiable_step(asm, smooth_physics=True)
    step = jax.jit(kern)
    for _ in range(args.spinup):
        x = step(x)
    state = stage_input(kern, x)
    fl = {k: v for k, v in state.items()
          if isinstance(v, jax.Array) and v.ndim > 0 and jnp.issubdtype(v.dtype, jnp.floating)}
    rest = {k: v for k, v in state.items() if k not in fl}

    def part(name):
        def f(fl_):
            st = dict(rest)
            st.update(fl_)
            if name == "surface":
                out, local = R._surface_driver_local_updates(st)
                out = dict(out)
                out.update({"_local_" + k: v for k, v in local.items() if isinstance(v, jax.Array)})
            elif name == "pbl":
                _, local = R._surface_driver_local_updates(st)
                out = R._pbl_driver_local_updates(local)
            else:
                out = R._surface_pbl_driver_stage(st)
            return {k: v for k, v in out.items()
                    if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.floating)}
        return f

    rng = np.random.default_rng(0)
    rows = []
    for name in args.parts.split(","):
        f = part(name)
        fwd = jax.jit(f)
        out = jax.block_until_ready(fwd(fl))
        ct = {k: jnp.asarray(rng.standard_normal(v.shape), v.dtype) for k, v in out.items()}
        ad = jax.jit(lambda a, g, f=f: jax.vjp(f, a)[1](g)[0])
        t0 = time.perf_counter()
        jax.block_until_ready(ad(fl, ct))
        first = time.perf_counter() - t0
        times = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            jax.block_until_ready(ad(fl, ct))
            times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        jax.block_until_ready(fwd(fl))
        tf = time.perf_counter() - t0
        row = {"part": name, "nx": args.nx, "fwd_ms": round(1e3 * tf, 3), "ad_ms": round(1e3 * min(times), 3),
               "ad_first_s": round(first, 2)}
        if args.dump_hlo:
            hlo = ad.lower(fl, ct).compile().as_text()
            path = args.out_dir / f"pbl_split_{name}_nx{args.nx}.hlo.txt"
            path.write_text(hlo)
            ops = {}
            for line in hlo.splitlines():
                for op in ("scatter(", "gather(", "while(", "sort(", "custom-call(", "dynamic-update-slice(",
                           "reduce-window(", "select-and-scatter("):
                    if op in line:
                        ops[op[:-1]] = ops.get(op[:-1], 0) + 1
            row["hlo_ops"] = ops
        if args.trace:
            with jax.profiler.trace(str(args.out_dir / f"trace_{name}_nx{args.nx}")):
                jax.block_until_ready(ad(fl, ct))
        rows.append(row)
        print("[pbl-split] " + json.dumps(row), flush=True)
    (args.out_dir / f"pbl_split_nx{args.nx}.json").write_text(
        json.dumps({"device": str(jax.devices()[0].device_kind), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
