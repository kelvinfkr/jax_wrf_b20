#!/usr/bin/env python3
"""Extract genuine hourly, 37-level ARCO ERA5 states using Zarr chunk metadata."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numcodecs
import numpy as np
import requests
import xarray as xr


SOURCE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
CASES = {
    "great_plains": ("2024-05-07T01:00:00", (32.0, 42.0), (256.0, 268.0)),
    "milton": ("2024-10-10T00:00:00", (18.0, 32.0), (267.0, 285.0)),
    "houston_derecho": ("2024-05-16T23:00:00", (27.0, 33.0), (261.0, 268.0)),
}
FIELDS = [
    "temperature", "u_component_of_wind", "v_component_of_wind", "geopotential",
    "specific_humidity", "surface_pressure", "geopotential_at_surface",
    "land_sea_mask", "skin_temperature", "2m_temperature", "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]


def _http(url: str) -> bytes:
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=(12, 90))
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            if attempt == 2:
                raise
            print(f"retry {attempt + 1} {url}: {exc}", flush=True)
            time.sleep(1.0 + attempt)
    raise AssertionError("retry loop exhausted")


def _decode(raw: bytes, spec: dict[str, object]) -> np.ndarray:
    compressor = spec["compressor"]
    raw_data = numcodecs.get_codec(compressor).decode(raw) if compressor else raw
    return np.frombuffer(raw_data, dtype=np.dtype(spec["dtype"])).reshape(spec["chunks"])


def stage(root: Path, case: str, workers: int) -> None:
    raw_metadata = _http(f"{SOURCE}/.zmetadata")
    meta = json.loads(raw_metadata)["metadata"]
    timestamp, (lat_min, lat_max), (lon_min, lon_max) = CASES[case]
    dt = np.datetime64(timestamp, "h")
    epoch = np.datetime64("1900-01-01T00:00:00", "h")
    ti = int((dt - epoch) / np.timedelta64(1, "h"))

    def coord(name: str) -> np.ndarray:
        return _decode(_http(f"{SOURCE}/{name}/0"), meta[f"{name}/.zarray"])

    def attributes(name: str) -> dict[str, str]:
        return {k: v for k, v in meta[f"{name}/.zattrs"].items() if k != "_ARRAY_DIMENSIONS"}

    with ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
        lat, lon, level = pool.map(coord, ("latitude", "longitude", "level"))

    time_spec = meta["time/.zarray"]
    time_chunk_id, time_chunk_offset = divmod(ti, int(time_spec["chunks"][0]))
    time_chunk = _decode(_http(f"{SOURCE}/time/{time_chunk_id}"), time_spec)
    if int(time_chunk[time_chunk_offset]) != ti or not attributes("time")["units"].startswith("hours since 1900-01-01"):
        raise ValueError("ARCO archive time axis disagrees with the target timestamp")
    lat_ids = np.flatnonzero((lat >= lat_min) & (lat <= lat_max))
    lon_ids = np.flatnonzero((lon >= lon_min) & (lon <= lon_max))
    if level.size != 37 or lat_ids.size < 2 or lon_ids.size < 2:
        raise ValueError("Unexpected regional ERA5 grid or vertical coordinate")

    def load_var(name: str):
        spec = meta[f"{name}/.zarray"]
        dims = meta[f"{name}/.zattrs"]["_ARRAY_DIMENSIONS"]
        expected = (
            ("time", "level", "latitude", "longitude") if "level" in dims
            else ("time", "latitude", "longitude")
        )
        if tuple(dims) != expected or tuple(spec["chunks"][1:]) != tuple(spec["shape"][1:]) or spec["chunks"][0] != 1:
            raise ValueError(f"New ARCO layout for {name}: {dims}, {spec['chunks']}")
        key = ".".join([str(ti)] + ["0"] * (len(dims) - 1))
        url = f"{SOURCE}/{name}/{key}"
        start = time.perf_counter()
        raw = _http(url)
        arr = _decode(raw, spec)
        subset = np.take(np.take(arr, lat_ids, axis=-2), lon_ids, axis=-1)
        if not np.isfinite(subset).all():
            raise ValueError(f"Non-finite data in {case} {name} at {timestamp}")
        print(case, name, len(raw), f"{time.perf_counter() - start:.2f}s", flush=True)
        return name, (dims, subset.astype(np.float32, copy=False), attributes(name)), {
            "url": url, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        fields = list(pool.map(load_var, FIELDS))
    ds = xr.Dataset(
        data_vars={name: var for name, var, _ in fields},
        coords={
            "time": [dt.astype("datetime64[ns]")],
            "level": ("level", level, attributes("level")),
            "latitude": ("latitude", lat[lat_ids], attributes("latitude")),
            "longitude": ("longitude", lon[lon_ids], attributes("longitude")),
        },
        attrs={"source": SOURCE, "initial_time_utc": timestamp + "Z",
               "metadata_sha256": hashlib.sha256(raw_metadata).hexdigest()},
    ).sortby("latitude").sortby("level", ascending=False)
    case_dir = root / case
    case_dir.mkdir(parents=True, exist_ok=True)
    target = case_dir / "era5_37lvl.nc"
    temporary = case_dir / ".era5_37lvl.partial.nc"
    ds.to_netcdf(temporary, encoding={name: {"zlib": True, "complevel": 2} for name in FIELDS})
    temporary.replace(target)
    manifest = {"path": target.name, "shape": dict(ds.sizes), "initial_time_utc": timestamp + "Z",
                "netcdf_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "metadata_sha256": ds.attrs["metadata_sha256"],
                "chunks": {name: source for name, _, source in fields}}
    (case_dir / "era5_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{case}: {dict(ds.sizes)} -> {target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    stage(args.out, args.case, args.workers)


if __name__ == "__main__":
    main()
