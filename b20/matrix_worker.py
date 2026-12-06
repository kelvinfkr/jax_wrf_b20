#!/usr/bin/env python3
"""Brief 20 GPU matrix worker: one process per card, serial gated checks/forwards.

The 25-case metadata is embedded, so the job needs no project-shared files: the
ERA5 init crop is fetched from the mounted era5-1979-2024:v1 / gdex-d633000:v1
datasets and interpolated from the 13 archived levels to the 37 WRF levels.
Every result is printed as one `RESULT {json}` line for the platform log.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import zlib
from pathlib import Path
from time import perf_counter

import numpy as np

R = Path("/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/fengkairui-25026/kairuifeng")
CODE = Path(os.environ.get("B20_CODE", str(R / "stage-isolation-v201" / "source-radb7-93533e8")))
CASES = [{"id": "winter_midwest_ice_20200111", "center": [43.0, -85.0], "init": "2020-01-11T00:00:00"}, {"id": "winter_plains_snow_20200117", "center": [44.5, -96.0], "init": "2020-01-17T00:00:00"}, {"id": "winter_northeast_20200206", "center": [42.5, -73.5], "init": "2020-02-06T00:00:00"}, {"id": "winter_highplains_20200314", "center": [39.5, -104.8], "init": "2020-03-14T00:00:00"}, {"id": "winter_greatlakes_20201130", "center": [42.0, -83.0], "init": "2020-11-30T00:00:00"}, {"id": "winter_noreaster_20201216", "center": [41.5, -72.5], "init": "2020-12-16T12:00:00"}, {"id": "severe_nashville_20200303", "center": [36.2, -86.8], "init": "2020-03-02T12:00:00"}, {"id": "severe_easter_20200412", "center": [32.8, -87.5], "init": "2020-04-12T00:00:00"}, {"id": "severe_oklahoma_20200422", "center": [35.5, -97.5], "init": "2020-04-22T00:00:00"}, {"id": "severe_texas_20200515", "center": [31.5, -97.0], "init": "2020-05-15T00:00:00"}, {"id": "severe_highplains_20200523", "center": [37.0, -100.0], "init": "2020-05-23T00:00:00"}, {"id": "severe_minnesota_20200607", "center": [46.0, -94.0], "init": "2020-06-07T00:00:00"}, {"id": "severe_midwest_20200621", "center": [41.5, -88.0], "init": "2020-06-21T00:00:00"}, {"id": "severe_derecho_20200810", "center": [42.0, -93.5], "init": "2020-08-10T00:00:00"}, {"id": "hurricane_hanna_20200725", "center": [27.2, -97.4], "init": "2020-07-25T12:00:00"}, {"id": "hurricane_isaias_20200803", "center": [33.9, -78.4], "init": "2020-08-03T12:00:00"}, {"id": "hurricane_laura_20200826", "center": [29.8, -93.3], "init": "2020-08-26T12:00:00"}, {"id": "hurricane_sally_20200915", "center": [30.3, -87.7], "init": "2020-09-15T12:00:00"}, {"id": "hurricane_delta_20201009", "center": [29.8, -93.0], "init": "2020-10-09T12:00:00"}, {"id": "hurricane_zeta_20201028", "center": [29.3, -90.7], "init": "2020-10-28T12:00:00"}, {"id": "hurricane_eta_20201111", "center": [29.1, -83.0], "init": "2020-11-11T12:00:00"}, {"id": "orographic_pnw_20200126", "center": [46.5, -122.0], "init": "2020-01-26T00:00:00"}, {"id": "orographic_california_20200206", "center": [38.5, -121.5], "init": "2020-02-05T12:00:00"}, {"id": "orographic_socal_20200322", "center": [34.2, -118.5], "init": "2020-03-22T00:00:00"}, {"id": "orographic_pnw_20201113", "center": [47.0, -122.5], "init": "2020-11-13T00:00:00"}]
TARGET = np.arange(1000.0, 99.0, -25.0)
LIMITS = {"dot_rel": 1e-4, "dot_rel_eager": 1e-4, "tl_vs_eager": 1e-5, "ad_vs_eager": 1e-5}
CACHE = Path(os.environ.get("B20_CASE_CACHE", "/tmp/b20-cases"))


def load_check():
    os.environ["B20_CODE"] = str(CODE)
    path = CODE / "scripts" / "verification" / "stage_jit_isolated_check_b7.py"
    spec = importlib.util.spec_from_file_location("b7check", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_case(meta, dest):
    from wrf_jax.data.mounted_era5_loader import (
        DEFAULT_2D_VARS, DEFAULT_3D_VARS, fetch_era5_region_jaxwrf,
    )
    lat, lon = (float(v) for v in meta["center"])
    h = 4.0
    with fetch_era5_region_jaxwrf(
        meta["init"], meta["init"], (lat - h, lat + h), (lon - h, lon + h),
        variables_3d=DEFAULT_3D_VARS, variables_2d=DEFAULT_2D_VARS,
        source="netcdf", fallback_skin_to_t2m=True,
    ) as source:
        ds = source
        if int(source.sizes.get("level", 0)) != 37:
            vars3d = [v for v in source.data_vars if "level" in source[v].dims]
            base = source.drop_vars(vars3d).drop_dims("level")
            logt = np.log(TARGET)
            for name in vars3d:
                da = source[name].sortby("level")
                out = da.assign_coords(level=np.log(da["level"].values)).interp(level=logt)
                base[name] = out.assign_coords(level=TARGET).drop_vars("level")
            ds = base.assign_coords(level=TARGET)
        with tempfile.TemporaryDirectory(prefix=".era5-", dir=dest.parent) as staging:
            tmp = Path(staging) / dest.name
            ds.to_netcdf(tmp)
            tmp.replace(dest)


def ensure_case(meta):
    dest = CACHE / meta["id"] / "era5_37lvl.nc"
    if dest.is_file():
        return dest.parent
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / ".era5.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.is_file():
            write_case(meta, dest)
    return dest.parent


def register(mod, meta):
    lat, lon = (float(v) for v in meta["center"])
    mod.B.CASES[meta["id"]] = mod.B.Case(meta["id"], meta["id"], (lat, lon), meta["init"], ())


def gate_verdict(path, expected_seed):
    result = json.loads(path.read_text())
    if result.get("seed") != expected_seed:
        raise ValueError(f"checker did not report the requested seed {expected_seed}")
    rows = result.get("rows") or []
    fails = []
    for row in rows:
        for key, limit in LIMITS.items():
            value = row.get(key)
            if value is None or not math.isfinite(value) or value > limit:
                fails.append({"i": row.get("i"), "metric": key, "value": value})
    values = [{k: row.get(k) for k in ("i", "stage", *LIMITS)} for row in rows]
    return bool(rows) and not fails, values, fails


def run_gate(mod, meta, stage, nx, seed, spinup=6):
    t0 = perf_counter()
    ensure_case(meta)
    register(mod, meta)
    outdir = Path(tempfile.mkdtemp(prefix=f"b20-gate-{meta['id']}-"))
    raw = outdir / "raw.json"
    argv = [sys.argv[0], "--case", meta["id"], "--nx", str(nx), "--spinup", str(spinup), "--seed", str(seed),
            "--stages", stage, "--data-root", str(CACHE), "--cases-dir", str(outdir / "cases"),
            "--out", str(raw)]
    if stage == "radiation":
        argv += ["--exclude", "^swcf$"]
    old = sys.argv
    sys.argv = argv
    try:
        mod.main()
    finally:
        sys.argv = old
    ok, values, fails = gate_verdict(raw, seed)
    return {"mode": "gate", "gate_pass": ok, "values": values, "failures": fails,
            "seconds": round(perf_counter() - t0, 1)}


def run_forward(mod, meta, nx, steps):
    import jax
    t0 = perf_counter()
    ensure_case(meta)
    register(mod, meta)
    B = mod.B
    case = B.CASES[meta["id"]]
    ds, _ = B._background_ds(case, CACHE / meta["id"], B._time(case.first_scan), False)
    work = Path(tempfile.mkdtemp(prefix=f"b20-fwd-{meta['id']}-"))
    d = B.build_case_from_era5(ds, work / f"fwd_{nx}", nx=nx, ny=nx, nz=20,
                               dx=4000.0, dt=20.0, physics_mode="conus")
    asm = B.assemble_runtime(d)
    x = B.init_state_from_assembly(asm)
    step = jax.jit(B.make_differentiable_step(asm, smooth_physics=True))
    for _ in range(6):
        x = step(x)
    jax.block_until_ready(x)
    t1 = perf_counter()
    for _ in range(steps):
        x = step(x)
    jax.block_until_ready(x)
    wall = perf_counter() - t1
    nonfinite = 0
    total = 0.0
    absmax = 0.0
    for arr in jax.tree.leaves(x):
        a = np.asarray(arr, np.float64)
        if a.size == 0:
            continue
        good = np.isfinite(a)
        nonfinite += int(a.size - int(good.sum()))
        if good.any():
            total += float(a[good].sum())
            absmax = max(absmax, float(np.max(np.abs(a[good]))))
    shutil.rmtree(work, ignore_errors=True)
    return {"mode": "forward", "forward_ok": nonfinite == 0, "nonfinite": nonfinite,
            "steps": steps, "ms_per_step": round(1000.0 * wall / steps, 3),
            "sum": total, "absmax": absmax, "seconds": round(perf_counter() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, default=8)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--ngpu", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--stages", default="radiation,microphysics")
    ap.add_argument("--modes", default="gate,forward")
    ap.add_argument("--prefetch", action="store_true")
    args = ap.parse_args()

    stages = [v for v in args.stages.split(",") if v]
    modes = [v for v in args.modes.split(",") if v]
    if args.prefetch:
        for meta in CASES:
            ensure_case(meta)
            print("PREFETCH " + meta["id"], flush=True)
        print("PREFETCH_DONE", flush=True)
        return

    tasks = []
    for meta in CASES:
        if "gate" in modes:
            for stage in stages:
                for nx in (16, 20):
                    for seed in range(args.seeds):
                        tid = f"{meta['id']}-{stage}-nx{nx}-gate-s{seed}"
                        if zlib.crc32(tid.encode()) % args.nshards == args.shard:
                            tasks.append((tid, meta, stage, nx, "gate", seed))
        if "forward" in modes:
            for nx in (64, 128):
                tid = f"{meta['id']}-radiation-nx{nx}-forward-s0"
                if zlib.crc32(tid.encode()) % args.nshards == args.shard:
                    tasks.append((tid, meta, "radiation", nx, "forward", 0))
    mine = tasks[args.gpu::args.ngpu]
    print(f"WORKER gpu={args.gpu} shard={args.shard}/{args.nshards} tasks={len(mine)}", flush=True)
    mod = load_check()
    failures = 0
    for tid, meta, stage, nx, mode, seed in mine:
        t0 = perf_counter()
        try:
            if mode == "gate":
                res = run_gate(mod, meta, stage, nx, seed)
            else:
                res = run_forward(mod, meta, nx, 20)
        except Exception as exc:
            res = {"error": repr(exc)}
            failures += 1
        line = {"task": tid, "case": meta["id"], "stage": stage, "nx": nx,
                "mode": mode, "seed": seed, **res,
                "wall_s": round(perf_counter() - t0, 1)}
        print("RESULT " + json.dumps(line), flush=True)
    print(f"WORKER_DONE gpu={args.gpu} shard={args.shard} errors={failures}", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
