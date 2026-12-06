#!/usr/bin/env python3
"""Brief 20: gated derivative check or forward smoke for one MesoDiff v1 case.

The 25 case definitions come from experiments/mesodiff_cases_v1.yaml; the ERA5
init crop for each is staged under $R/b20/cases/<id>/era5_37lvl.nc by
b20-fetch-cases.py (mounted era5-1979-2024:v1).  This script registers the case
in benchmark_real_cases.CASES and runs the Brief-7 isolated stage check on one
GPU, or a short forward integration.

Task exit code 0 means the task ran; the scientific verdict is in result.json
and in the DONE file (`exit_code=0` pass, `exit_code=1` gate fail).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter

R = Path(os.environ.get(
    "B20_ROOT",
    "/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/fengkairui-25026/kairuifeng"))
CODE = Path(os.environ.get("B20_CODE", R / "stage-isolation-v201" / "source-radb7-93533e8"))
LIMITS = {"dot_rel": 1e-4, "dot_rel_eager": 1e-4, "tl_vs_eager": 1e-5, "ad_vs_eager": 1e-5}


def load_b7():
    path = Path(os.environ.get("B20_CHECK_LIB",
                str(CODE / "scripts" / "verification" / "stage_jit_isolated_check_b7.py")))
    spec = importlib.util.spec_from_file_location("b7check", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def register(mod, cid, meta):
    lat, lon = (float(v) for v in meta["center"])
    init = meta["init_utc"].replace("Z", "")
    mod.B.CASES[cid] = mod.B.Case(cid, cid, (lat, lon), init, ())


def gate_verdict(path):
    result = json.loads(path.read_text())
    rows = result.get("rows") or []
    fails = []
    for row in rows:
        for key, limit in LIMITS.items():
            value = row.get(key)
            if value is None or not math.isfinite(value) or value > limit:
                fails.append({"i": row.get("i"), "stage": row.get("stage"),
                              "metric": key, "value": value, "limit": limit})
    return {"gate_pass": bool(rows) and not fails, "rows": len(rows), "failures": fails,
            "values": [{k: row.get(k) for k in ("i", "stage", *LIMITS)} for row in rows]}


def forward(mod, cid, nx, steps, out):
    import jax
    import numpy as np
    B = mod.B
    case = B.CASES[cid]
    data_root = Path(os.environ["B20_DATA"])
    ds, prov = B._background_ds(case, data_root / cid, B._time(case.first_scan), False)
    with tempfile.TemporaryDirectory(prefix=f"b20-fwd-{cid}-") as tmp:
        d = B.build_case_from_era5(ds, Path(tmp) / f"fwd_{nx}", nx=nx, ny=nx, nz=20,
                                   dx=4000.0, dt=20.0, physics_mode="conus")
        asm = B.assemble_runtime(d)
        x = B.init_state_from_assembly(asm)
        kern = B.make_differentiable_step(asm, smooth_physics=True)
        step = jax.jit(kern)
        for _ in range(6):
            x = step(x)
        jax.block_until_ready(x)
        t0 = perf_counter()
        for _ in range(steps):
            x = step(x)
        jax.block_until_ready(x)
        wall = perf_counter() - t0
    leaves = jax.tree.leaves(x)
    total = 0.0
    absmax = 0.0
    nonfinite = 0
    nan_leaves = 0
    for arr in leaves:
        a = np.asarray(arr, np.float64)
        if a.size == 0:
            continue
        good = np.isfinite(a)
        nonfinite += int(a.size - int(good.sum()))
        if not good.all():
            nan_leaves += 1
            continue
        total += float(a.sum())
        absmax = max(absmax, float(np.max(np.abs(a))))
    row = {"task": "forward", "case": cid, "nx": nx, "steps": steps, "spinup": 6,
           "seconds": round(wall, 3), "ms_per_step": round(1000.0 * wall / max(steps, 1), 3),
           "leaves": len(leaves), "nonfinite": nonfinite, "nonfinite_leaves": nan_leaves,
           "sum": total, "absmax": absmax, "provenance": prov,
           "forward_ok": nonfinite == 0, "device": str(jax.devices()[0].device_kind)}
    out.write_text(json.dumps(row, indent=1) + "\n")
    print("FWD " + json.dumps({k: row[k] for k in row if k != "provenance"}), flush=True)
    return 0 if nonfinite == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--nx", type=int, default=16)
    ap.add_argument("--stage", default="radiation", choices=("radiation", "microphysics"))
    ap.add_argument("--mode", default="gate", choices=("gate", "forward"))
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    case_dir = R / "b20" / "cases" / args.case_id
    meta = json.loads((case_dir / "case.json").read_text())
    os.environ.setdefault("B20_DATA", str(R / "b20" / "cases"))
    mod = load_b7()
    register(mod, args.case_id, meta)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "forward":
        return forward(mod, args.case_id, args.nx, args.steps, args.out)

    import shutil
    cases_dir = Path(tempfile.mkdtemp(prefix=f"b20-cases-{args.case_id}-"))
    work_out = args.out.with_name(args.out.stem + ".raw.json")
    argv = [sys.argv[0], "--case", args.case_id, "--nx", str(args.nx), "--spinup", "6",
            "--stages", args.stage, "--data-root", str(R / "b20" / "cases"),
            "--cases-dir", str(cases_dir / f"iso_{args.nx}"), "--out", str(work_out)]
    if args.stage == "radiation":
        argv += ["--exclude", "^swcf$"]
    print("ARGV " + json.dumps(argv), flush=True)
    old = sys.argv
    sys.argv = argv
    try:
        mod.main()
    finally:
        sys.argv = old
    verdict = gate_verdict(work_out)
    shutil.rmtree(cases_dir, ignore_errors=True)
    summary = {"case": args.case_id, "nx": args.nx, "stage": args.stage, **verdict}
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    print("GATE " + json.dumps({k: summary[k] for k in ("case", "nx", "stage", "gate_pass", "failures")}),
          flush=True)
    return 0 if summary["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
