#!/usr/bin/env python3
"""Grid staged NEXRAD Level II volumes to 3D reflectivity and dealiased radial velocity.

Reads the raw volumes that ``stage_m2c_observations.py`` already selected (its
``nexrad_<site>_<time>.nc`` files record the source volume) and adds, on the same
0.02 degree latitude/longitude grid, height levels above the radar of 1-10 km:

* ``dbz3d``: mean of linear reflectivity factor of usable gates in each bin, in dBZ,
  with sampled below-threshold gates set to the same -32 dBZ floor,
* ``vr3d``: mean region-based dealiased radial velocity of gates with echo,
* ``dbz3d_count`` and ``vr3d_count``: gates per bin.

The 3D fields are written into the existing files, so every assimilation method
reads the same observations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

FLOOR_DBZ = -32.0
HEIGHTS_M = np.arange(1000.0, 10001.0, 1000.0)


def _raw_path(nc_path: Path, raw_dir: Path) -> Path:
    with xr.open_dataset(nc_path) as ds:
        source = ds.attrs["source"]
    name = source.rsplit("/", 1)[-1].replace("::", "__")
    path = raw_dir / name
    if not path.exists():
        raise FileNotFoundError(f"{path} (source {source})")
    return path


def grid_volume(raw: Path, grid_lat: np.ndarray, grid_lon: np.ndarray) -> dict[str, np.ndarray]:
    import pyart

    radar = pyart.io.read_nexrad_archive(str(raw))
    gatefilter = pyart.filters.GateFilter(radar)
    gatefilter.exclude_masked("reflectivity")
    try:
        vel = pyart.correct.dealias_region_based(radar, vel_field="velocity", gatefilter=gatefilter)
        radar.add_field("vel_dealiased", vel, replace_existing=True)
        vel_name = "vel_dealiased"
    except Exception as exc:  # keep reflectivity even when dealiasing fails
        print(f"  dealiasing failed for {raw.name}: {exc!r}")
        vel_name = None

    shape = (grid_lat.size, grid_lon.size, HEIGHTS_M.size)
    z_sum = np.zeros(shape); z_n = np.zeros(shape, dtype=np.int32)
    v_sum = np.zeros(shape); v_n = np.zeros(shape, dtype=np.int32)
    dlat = grid_lat[1] - grid_lat[0]
    dlon = grid_lon[1] - grid_lon[0]
    for sweep in range(radar.nsweeps):
        sl = radar.get_slice(sweep)
        lat = radar.gate_latitude["data"][sl]
        lon = ((radar.gate_longitude["data"][sl] + 180.0) % 360.0) - 180.0
        alt = radar.gate_altitude["data"][sl] - float(radar.altitude["data"][0])
        rng = np.broadcast_to(radar.range["data"][None, :], lat.shape)
        i = np.rint((lat - grid_lat[0]) / dlat).astype(np.int64)
        j = np.rint((lon - grid_lon[0]) / dlon).astype(np.int64)
        k = np.rint((alt - HEIGHTS_M[0]) / 1000.0).astype(np.int64)
        inside = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1]) & (k >= 0) & (k < shape[2])
        inside &= (rng >= 1000.0) & (rng <= 230000.0) & (np.abs(alt - (HEIGHTS_M[0] + 1000.0 * k)) <= 500.0)
        ref = radar.fields["reflectivity"]["data"][sl]
        sampled = inside & ~np.ma.getmaskarray(ref)
        dbz = np.where(np.ma.getmaskarray(ref), FLOOR_DBZ, np.ma.getdata(ref)).astype(np.float64)
        if "reflectivity" in radar.fields and sweep_has(radar, sweep, "reflectivity"):
            np.add.at(z_sum, (i[sampled], j[sampled], k[sampled]), 10.0 ** (dbz[sampled] / 10.0))
            np.add.at(z_n, (i[sampled], j[sampled], k[sampled]), 1)
        if vel_name is not None and sweep_has(radar, sweep, vel_name):
            vr = radar.fields[vel_name]["data"][sl]
            echo = inside & ~np.ma.getmaskarray(vr) & (dbz > 5.0)
            np.add.at(v_sum, (i[echo], j[echo], k[echo]), np.ma.getdata(vr)[echo])
            np.add.at(v_n, (i[echo], j[echo], k[echo]), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        dbz3d = np.where(z_n > 0, 10.0 * np.log10(np.maximum(z_sum / np.maximum(z_n, 1), 1e-30)), np.nan)
        vr3d = np.where(v_n > 0, v_sum / np.maximum(v_n, 1), np.nan)
    dbz3d = np.where(np.isfinite(dbz3d), np.maximum(dbz3d, FLOOR_DBZ), np.nan)
    return {"dbz3d": dbz3d.astype(np.float32), "vr3d": vr3d.astype(np.float32),
            "dbz3d_count": z_n, "vr3d_count": v_n,
            "radar_altitude_m": float(radar.altitude["data"][0])}


def sweep_has(radar, sweep: int, field: str) -> bool:
    data = radar.fields[field]["data"][radar.get_slice(sweep)]
    return not bool(np.ma.getmaskarray(data).all())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="event_inputs directory with raw_nexrad/")
    args = p.parse_args()
    raw_dir = args.root / "raw_nexrad"
    for nc_path in sorted(args.root.glob("*/nexrad_*.nc")):
        raw = _raw_path(nc_path, raw_dir)
        with xr.open_dataset(nc_path) as ds:
            ds = ds.load()
        lat = ds["latitude"].values
        lon = ((ds["longitude"].values + 180.0) % 360.0) - 180.0
        fields = grid_volume(raw, lat, lon)
        dims = ("latitude", "longitude", "height")
        ds = ds.assign_coords(height=("height", HEIGHTS_M, {"units": "m", "long_name": "height above radar"}))
        ds["dbz3d"] = (dims, fields["dbz3d"], {"units": "dBZ", "long_name": "bin-mean reflectivity (linear Z)"})
        ds["vr3d"] = (dims, fields["vr3d"], {"units": "m s-1", "long_name": "bin-mean dealiased radial velocity"})
        ds["dbz3d_count"] = (dims, fields["dbz3d_count"])
        ds["vr3d_count"] = (dims, fields["vr3d_count"])
        ds.attrs["radar_altitude_m"] = fields["radar_altitude_m"]
        ds.attrs["radar3d_description"] = __doc__.split("\n\n")[1].replace("\n", " ")
        pending = nc_path.with_suffix(".3d.partial.nc")
        ds.to_netcdf(pending, encoding={v: {"zlib": True, "complevel": 3} for v in ds.data_vars})
        pending.replace(nc_path)
        n_z = int(np.isfinite(fields["dbz3d"]).sum())
        n_v = int(np.isfinite(fields["vr3d"]).sum())
        print(f"{nc_path.parent.name}/{nc_path.name}: dbz3d bins {n_z}, vr3d bins {n_v}, "
              f"max {np.nanmax(fields['dbz3d']):.1f} dBZ, |vr| max {np.nanmax(np.abs(fields['vr3d'])):.1f} m/s",
              flush=True)


if __name__ == "__main__":
    main()
