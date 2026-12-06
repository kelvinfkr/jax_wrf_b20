#!/usr/bin/env python3
"""Interpolate the staged 13-level ERA5 crops to the 37 levels the WRF case builder uses."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr

R = Path(os.environ.get(
    "B20_ROOT",
    "/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/fengkairui-25026/kairuifeng"))
CODE = R / "stage-isolation-v201" / "source-radb7-93533e8"
sys.path.insert(0, str(CODE / "src"))

TARGET = np.arange(1000.0, 99.0, -25.0)


def main() -> int:
    root = R / "b20" / "cases"
    done = 0
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        nc = d / "era5_37lvl.nc"
        if not nc.exists():
            print("MISS", d.name)
            continue
        ds = xr.open_dataset(nc).load()
        if int(ds.sizes.get("level", 0)) == 37:
            print("SKIP", d.name, 37)
            done += 1
            continue
        vars3d = [v for v in ds.data_vars if "level" in ds[v].dims]
        base = ds.drop_vars(vars3d).drop_dims("level")
        log_target = np.log(TARGET)
        for name in vars3d:
            da = ds[name].sortby("level")
            out = da.assign_coords(level=np.log(da["level"].values)).interp(level=log_target)
            base[name] = out.assign_coords(level=TARGET).drop_vars("level")
        base = base.assign_coords(level=TARGET)
        tmp = nc.with_suffix(".interp.nc")
        base.to_netcdf(tmp)
        tmp.replace(nc)
        print("OK", d.name, dict(base.sizes), nc.stat().st_size)
        done += 1
    print("DONE", done)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
