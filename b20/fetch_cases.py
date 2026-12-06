#!/usr/bin/env python3
"""Stage one ERA5 37-level init crop per MesoDiff v1 case from the mounted ERA5 dataset.

Runs on a node with `--dataset era5-1979-2024:v1` mounted at
/inspire/dataset/era5-1979-2024/v1 (read-only).  Writes
$R/b20/cases/<id>/era5_37lvl.nc in exactly the layout `_background_ds` expects.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

R = Path(os.environ.get(
    "B20_ROOT",
    "/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/fengkairui-25026/kairuifeng"))
CODE = R / "stage-isolation-v201" / "source-radb7-93533e8"
CASES = R / "b20" / "mesodiff_cases_v1.yaml"
if not CASES.exists():
    CASES = CODE / "experiments" / "mesodiff_cases_v1.yaml"

sys.path.insert(0, str(CODE / "src"))
from wrf_jax.data.mounted_era5_loader import (  # noqa: E402
    DEFAULT_2D_VARS, DEFAULT_3D_VARS, _interp_levels_lnp, fetch_era5_region_jaxwrf,
)

TARGET_LEVELS = np.arange(1000.0, 99.0, -25.0)  # 37 WRF/ARCO levels 1000..100 hPa


def ensure_37_levels(ds):
    """The mounted ERA5 archive carries 13 pressure levels; interpolate to the 37
    levels the WRF case builder and the Brief-7 reference cases use."""
    if int(ds.sizes.get("level", 0)) == 37:
        return ds, "native37"
    vars3d = [v for v in ds.data_vars if "level" in ds[v].dims]
    base = ds.drop_vars(vars3d).drop_dims("level")
    for name in vars3d:
        base[name] = _interp_levels_lnp(ds[name], TARGET_LEVELS).drop_vars("level")
    return base.assign_coords(level=TARGET_LEVELS), "interp13to37"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="case ids; default all")
    ap.add_argument("--half-width", type=float, default=4.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    spec = yaml.safe_load(CASES.read_text())
    cases = spec["cases"]
    if args.only:
        wanted = set(args.only)
        cases = [c for c in cases if c["id"] in wanted]
    out_root = R / "b20" / "cases"
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = out_root / "manifest.jsonl"
    done = 0
    for case in cases:
        cid = case["id"]
        dest = out_root / cid / "era5_37lvl.nc"
        meta = out_root / cid / "case.json"
        if dest.exists() and not args.force:
            print(f"SKIP {cid} {dest.stat().st_size} B", flush=True)
            done += 1
            continue
        lat, lon = (float(v) for v in case["center"])
        start = case["init_utc"].replace("Z", "")
        h = args.half_width
        t0 = time.time()
        try:
            ds = fetch_era5_region_jaxwrf(
                start, start, (lat - h, lat + h), (lon - h, lon + h),
                variables_3d=DEFAULT_3D_VARS, variables_2d=DEFAULT_2D_VARS,
                source="netcdf", fallback_skin_to_t2m=True,
            )
            ds, level_source = ensure_37_levels(ds)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp.nc")
            ds.to_netcdf(tmp)
            tmp.replace(dest)
            row = {"id": cid, "init_utc": case["init_utc"], "center": [lat, lon],
                   "shape": {k: int(v) for k, v in ds.sizes.items()},
                   "bytes": dest.stat().st_size, "level_source": level_source,
                   "seconds": round(time.time() - t0, 1)}
            meta.write_text(json.dumps(row, indent=1) + "\n")
            with manifest.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print("OK " + json.dumps(row), flush=True)
            done += 1
        except Exception as exc:  # keep going; report per case
            print(f"FAIL {cid}: {exc!r}", flush=True)
    print(f"STAGED {done}/{len(cases)}", flush=True)
    return 0 if done == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
