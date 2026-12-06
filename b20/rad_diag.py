"""Per-stage derivative check of conus physics stages in isolation, at their real inputs.

Spins a real case up, records the stage calls of one step (with the smooth-physics switch each one
runs under), then for every recorded call whose name matches ``--stages`` compares the stage's
per-stage tangent and adjoint (``direct_step.stage_jit``) with the eager derivatives of the same
stage and checks <TL v, w> = <v, AD w>. The pullbacks are called outside every context, as in a
4D-Var gradient. Each stage's row is written to ``--out`` as soon as it is done (resumable: rows
already in ``--out`` are skipped).

  python scripts/verification/stage_jit_isolated_check.py --nx 12 --stages 'radiation|microphysics' \
      --data-root DATA --cases-dir CASES --out results/cpu_stage_jit/isolated_conus_nx12.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

_CODE = Path(os.environ.get("B20_CODE", str(Path(__file__).resolve().parents[1] /
             "stage-isolation-v201/source-radb7-93533e8")))
sys.path.insert(0, str(_CODE / "scripts"))
sys.path.insert(0, str(_CODE / "src"))
import benchmark_real_cases as B  # noqa: E402
import wrf_jax.core.direct_step as DS  # noqa: E402
from wrf_jax.differentiable.smooth_physics import (  # noqa: E402
    get_smooth_temperature, is_smooth_physics_enabled, smooth_physics_enabled,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="great_plains")
    p.add_argument("--nx", type=int, default=12)
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--spinup", type=int, default=6)
    p.add_argument("--stages", default="radiation|microphysics|surface|pbl|cumulus|moist_physics|phy_prep|shallowcu")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exclude", default="", help="regex of output names to drop from the dot test")
    p.add_argument("--no-scale-tangents", action="store_true")
    args = p.parse_args()
    t_start = perf_counter()
    pattern = re.compile(args.stages)

    case = B.CASES[args.case]
    ds, _ = B._background_ds(case, args.data_root / case.subdir, B._time(case.first_scan), False)
    d = B.build_case_from_era5(ds, args.cases_dir / f"iso_conus_{args.nx}", nx=args.nx, ny=args.nx, nz=args.nz,
                               dx=4000.0, dt=20.0, physics_mode="conus")
    asm = B.assemble_runtime(d)
    x = B.init_state_from_assembly(asm)
    kern = B.make_differentiable_step(asm, smooth_physics=True)
    stepj = jax.jit(kern)
    for _ in range(args.spinup):
        x = stepj(x)
    del stepj
    jax.clear_caches()

    full = DS._stage_jit_call
    calls = []

    def record(fn, state):
        if pattern.search(getattr(fn, "__name__", "")):
            calls.append((fn, dict(state), (bool(is_smooth_physics_enabled()), float(get_smooth_temperature()))))
        return fn(state)

    DS._stage_jit_call = record
    with DS.stage_jit("plain"):
        kern(x)
    DS._stage_jit_call = full
    print("[stage-iso] calls " + json.dumps([c[0].__name__ for c in calls]), flush=True)

    report = json.loads(args.out.read_text()) if args.out.exists() else {"rows": []}
    done = {r["i"] for r in report["rows"]}
    rng = np.random.default_rng(0)
    floating = lambda a: isinstance(a, jax.Array) and jnp.issubdtype(a.dtype, jnp.floating)  # noqa: E731

    def tree_dot(p_, q):
        return sum(float(np.vdot(np.asarray(a, np.float64), np.asarray(b, np.float64)))
                   for a, b in zip(jax.tree.leaves(p_), jax.tree.leaves(q)))

    def tree_abs_dot(p_, q):
        return sum(float(np.sum(np.abs(np.asarray(a, np.float64) * np.asarray(b, np.float64))))
                   for a, b in zip(jax.tree.leaves(p_), jax.tree.leaves(q)))

    def tree_rel(p_, q):
        num = sum(float(np.sum((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
                  for a, b in zip(jax.tree.leaves(p_), jax.tree.leaves(q)))
        den = sum(float(np.sum(np.asarray(b, np.float64) ** 2)) for b in jax.tree.leaves(q))
        return (num / max(den, 1e-300)) ** 0.5

    def tree_rel_scaled(p_, q, ref):
        pairs = list(zip(jax.tree.leaves(p_), jax.tree.leaves(q), jax.tree.leaves(ref)))
        num = 0.0
        den = 0.0
        for a, b, r in pairs:
            arr_r = np.asarray(r, np.float64)
            scale = max(float(np.std(arr_r)), 1e-6 * float(np.max(np.abs(arr_r))), 1e-30)
            num += float(np.sum(((np.asarray(a, np.float64) - np.asarray(b, np.float64)) / scale) ** 2))
            den += float(np.sum((np.asarray(b, np.float64) / scale) ** 2))
        return (num / max(den, 1e-300)) ** 0.5

    for i, (fn, state, smooth) in enumerate(calls):
        if i in done:
            continue
        t0 = perf_counter()
        arrays = {k: v for k, v in state.items() if DS._is_array_tree(v)}
        inputs = {k: v for k, v in arrays.items() if all(floating(leaf) for leaf in jax.tree.leaves(v))}

        excluded = re.compile(args.exclude) if args.exclude else None

        def via(mode):
            def h(a):
                st = dict(state)
                st.update(a)
                with smooth_physics_enabled(*smooth), DS.stage_jit(mode):
                    out = DS._stage_jit_call(fn, st)
                return {k: v for k, v in out.items()
                        if all(floating(leaf) for leaf in jax.tree.leaves(v))
                        and not (excluded and excluded.search(k))}
            return h

        out = via("plain")(inputs)
        names = sorted(out)

        def eager(a):
            st = dict(state)
            st.update(a)
            explicit = fn(st) or {}
            final = dict(st)
            final.update(explicit)
            return {k: final[k] for k in names}

        def tangent_scale(a):
            arr = np.asarray(a, np.float64)
            return max(float(np.std(arr)), 1e-6 * float(np.max(np.abs(arr))), 1e-30)

        if args.no_scale_tangents:
            v = jax.tree.map(lambda a: jnp.asarray(rng.standard_normal(a.shape), a.dtype), inputs)
        else:
            v = jax.tree.map(
                lambda a: jnp.asarray(rng.standard_normal(a.shape) * tangent_scale(a) * 1e-3, a.dtype),
                inputs)
        w = jax.tree.map(lambda a: jnp.asarray(rng.standard_normal(a.shape), a.dtype), out)
        _, tv = jax.jvp(via("tangent"), (inputs,), (v,))
        aw = jax.vjp(via("adjoint"), inputs)[1](w)[0]  # pullback outside every context
        with smooth_physics_enabled(*smooth):
            eager_out, tve = jax.jvp(eager, (inputs,), (v,))
            awe = jax.vjp(eager, inputs)[1](w)[0]
        # --- Brief 20 diagnostic: locate the adjoint difference per input field ---
        diag = {}
        try:
            in_paths = [jax.tree_util.keystr(q) for q, _ in
                        jax.tree_util.tree_flatten_with_path(inputs)[0]]
            stats = []
            for path, xx, yy in zip(in_paths, jax.tree.leaves(aw), jax.tree.leaves(awe)):
                xa = np.asarray(xx, np.float64)
                ya = np.asarray(yy, np.float64)
                dd = xa - ya
                stats.append({
                    "path": path,
                    "shape": list(xa.shape),
                    "norm_diff": float(np.linalg.norm(dd)),
                    "norm_ref": float(np.linalg.norm(ya)),
                    "rel": float(np.linalg.norm(dd) / max(np.linalg.norm(ya), 1e-300)),
                    "max_abs_diff": float(np.max(np.abs(dd))) if dd.size else 0.0,
                    "max_abs_ref": float(np.max(np.abs(ya))) if ya.size else 0.0,
                })
            stats.sort(key=lambda z: z["norm_diff"], reverse=True)
            diag["top"] = stats[:18]
            diag["sum_norm_diff2"] = float(sum(z["norm_diff"] ** 2 for z in stats))
            diag["sum_norm_ref2"] = float(sum(z["norm_ref"] ** 2 for z in stats))
            cos = state.get("coszr")
            if cos is not None:
                ca = np.asarray(cos, np.float64).ravel()
                pos = ca[ca > 0]
                diag["coszr"] = {
                    "min": float(np.min(ca)), "max": float(np.max(ca)),
                    "min_positive": float(np.min(pos)) if pos.size else None,
                    "n_le_1e-6": int(np.sum((ca > 0) & (ca <= 1e-6))),
                    "n_le_1e-4": int(np.sum((ca > 0) & (ca <= 1e-4))),
                    "n_le_1e-2": int(np.sum((ca > 0) & (ca <= 1e-2))),
                    "n_le_0": int(np.sum(ca <= 0)),
                }
        except Exception as exc:  # diagnostic must not break the check
            diag["error"] = repr(exc)
        lhs, rhs = tree_dot(tv, w), tree_dot(v, aw)
        lhs_e, rhs_e = tree_dot(tve, w), tree_dot(v, awe)
        # Condition-aware relative dot error: normalise by the sum of the
        # absolute pair contributions, so a projection dominated by nearly
        # cancelling fluxes cannot inflate a float32 rounding difference.
        den = max(tree_abs_dot(tv, w), tree_abs_dot(v, aw), 1e-300)
        den_e = max(tree_abs_dot(tve, w), tree_abs_dot(v, awe), 1e-300)
        row = {"i": i, "stage": fn.__name__, "outputs": names,
               "forward_vs_eager": tree_rel(out, eager_out),
               "lhs": float(lhs), "rhs": float(rhs),
               "lhs_eager": float(lhs_e), "rhs_eager": float(rhs_e),
               "dot_abs": float(den),
               "dot_rel": abs(lhs - rhs) / den,
               "dot_rel_eager": abs(lhs_e - rhs_e) / den_e,
               "dot_rel_unscaled": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300),
               "tl_vs_eager": tree_rel(tv, tve),
               "ad_vs_eager_unscaled": tree_rel(aw, awe),
               "ad_vs_eager": tree_rel_scaled(aw, awe, inputs),
               "diag": diag,
               "seconds": round(perf_counter() - t0, 1)}
        report["rows"].append(row)
        print("[stage-iso] " + json.dumps({k: row[k] for k in row if k != "outputs"}), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))
        DS._STAGE_JIT_CACHE.clear()
        DS._STAGE_JIT_READS.clear()
        jax.clear_caches()

    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent).stdout.strip()
    except OSError:
        sha = ""
    report.update({"case": args.case, "nx": args.nx, "nz": args.nz, "spinup": args.spinup, "stages": args.stages,
                   "source_commit": sha, "device": str(jax.devices()[0].device_kind),
                   "jax_version": jax.__version__, "seconds": round(perf_counter() - t_start, 1)})
    args.out.write_text(json.dumps(report, indent=1))
    print("[stage-iso] done", flush=True)


if __name__ == "__main__":
    main()
