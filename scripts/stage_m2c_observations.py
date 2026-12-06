#!/usr/bin/env python3
"""Stage short-window NEXRAD Level II and auxiliary HRRR for the M2c cases."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import sys

import numpy as np
import xarray as xr
from wrf_jax.data.hrrr_nexrad import NEXRAD_S3_BASE_URL, _http_get_with_retry, fetch_hrrr_obs, list_nexrad_s3_keys


CASES = {
    "great_plains": {
        "times": ["2024-05-07T02:05", "2024-05-07T02:10", "2024-05-07T02:20"],
        "sites": ["KINX", "KTLX", "KVNX"],
        "center": [36.55, -96.16],
        "hrrr_bounds": [(32.0, 42.0), (256.0, 268.0)],
        "event_source": "https://www.weather.gov/media/tsa/stormdata/tsamay24.pdf#page=13",
    },
    "milton": {
        "times": ["2024-10-10T00:15", "2024-10-10T00:20", "2024-10-10T00:30"],
        "sites": ["KTBW", "KMLB"],
        "center": [27.40, -82.60],
        "hrrr_bounds": [(18.0, 32.0), (267.0, 285.0)],
        "event_source": "https://www.nhc.noaa.gov/data/tcr/AL142024_Milton.pdf",
    },
    "houston_derecho": {
        "times": ["2024-05-16T23:30", "2024-05-16T23:35", "2024-05-16T23:45"],
        "sites": ["KHGX"],
        "center": [29.75, -95.37],
        "hrrr_bounds": [(27.0, 33.0), (261.0, 268.0)],
        "event_source": "https://www.ncei.noaa.gov/access/storm-events-database/event-details/1188416",
    },
}

REF_VARIABLES = (
    "REFC:entire atmosphere", "TMP:2 m above ground", "UGRD:10 m above ground",
    "VGRD:10 m above ground", "PRES:surface",
)
REF_CENSOR_FLOOR_DBZ = -32.0


def _stamp(dt: datetime) -> str:
    return dt.isoformat(timespec="milliseconds") + "Z"


NEXRAD_GCS_BUCKET = "gcp-public-data-nexrad-l2"
_GCS_TAR_SEP = "::"


def _list_nexrad_gcs_keys(site: str, low: datetime, high: datetime) -> list[tuple[datetime, str]]:
    """List volumes in the hourly ``gcp-public-data-nexrad-l2`` tar archives covering [low, high]."""
    import re
    import tarfile

    import gcsfs

    fs = gcsfs.GCSFileSystem(token="anon")
    pattern = re.compile(rf"{site.upper()}(\d{{8}})_(\d{{6}})_V0\d(\.ar2v)?$")
    entries = []
    hour = low.replace(minute=0, second=0, microsecond=0)
    while hour <= high:
        prefix = f"{NEXRAD_GCS_BUCKET}/{hour:%Y/%m/%d}/{site.upper()}/"
        names = [n for n in fs.ls(prefix) if n.endswith(".tar") and f"_{hour:%Y%m%d%H}0000_" in n]
        for name in names:
            with fs.open(name, "rb", block_size=2**24) as handle, tarfile.open(fileobj=handle, mode="r|") as archive:
                for member in archive:
                    match = pattern.search(member.name)
                    if match:
                        stamp = datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S")
                        entries.append((stamp, f"gs://{name}{_GCS_TAR_SEP}{member.name}"))
        hour += timedelta(hours=1)
    return entries


def _fetch_volume_bytes(key: str) -> tuple[bytes, str]:
    if _GCS_TAR_SEP not in key:
        url = f"{NEXRAD_S3_BASE_URL}/{key}"
        return _http_get_with_retry(url, timeout=45), url
    import tarfile

    import gcsfs

    tar_url, member_name = key.split(_GCS_TAR_SEP)
    fs = gcsfs.GCSFileSystem(token="anon")
    with fs.open(tar_url.removeprefix("gs://"), "rb", block_size=2**24) as handle, \
            tarfile.open(fileobj=handle, mode="r|") as archive:
        for member in archive:
            if member.name == member_name:
                payload = archive.extractfile(member).read()
                break
        else:
            raise FileNotFoundError(key)
    if payload[:2] == b"\x1f\x8b":
        import gzip
        payload = gzip.decompress(payload)
    return payload, key


def _read_volume(key: str, raw_dir: Path):
    from pyart.io.nexrad_level2 import NEXRADLevel2File

    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / key.rsplit("/", 1)[-1].replace(_GCS_TAR_SEP, "__")
    url = key if _GCS_TAR_SEP in key else f"{NEXRAD_S3_BASE_URL}/{key}"
    if not raw_path.exists():
        payload, url = _fetch_volume_bytes(key)
        if not payload.startswith(b"AR2V"):
            raise ValueError(f"Expected NEXRAD Archive II bytes at {url}")
        tmp_file = raw_path.with_suffix(".partial")
        tmp_file.write_bytes(payload)
        tmp_file.replace(raw_path)
    nfile = NEXRADLevel2File(str(raw_path))
    first_sec, elapsed = nfile.get_times()
    first = first_sec + timedelta(seconds=float(np.min(elapsed)))
    last = first_sec + timedelta(seconds=float(np.max(elapsed)))
    if last <= first or last - first > timedelta(minutes=12):
        nfile.close()
        raise ValueError(f"Unexpected volume ray interval {first}–{last} at {url}")
    return nfile, raw_path, url, first, last


def _composite_grid(nfile, center: list[float]) -> xr.Dataset:
    from pyart.core.transforms import antenna_vectors_to_cartesian, cartesian_to_geographic_aeqd

    lat0, lon0 = center
    grid_lat = lat0 + np.linspace(-1.25, 1.25, 126, dtype=np.float64)
    grid_lon = lon0 + np.linspace(-1.25, 1.25, 126, dtype=np.float64)
    grid_shape = (grid_lat.size, grid_lon.size)
    peak = np.full(grid_shape, -np.inf, dtype=np.float32)
    sample_count = np.zeros(grid_shape, dtype=np.int32)
    detected_count = np.zeros(grid_shape, dtype=np.int32)
    site_lat, site_lon, _ = nfile.location()

    for scan, info in enumerate(nfile.scan_info()):
        if "REF" not in info["moments"]:
            continue
        ranges = nfile.get_range(scan, "REF")
        azimuths = nfile.get_azimuth_angles([scan])
        elevations = nfile.get_elevation_angles([scan])
        raw = nfile.get_data("REF", len(ranges), scans=[scan], raw_data=True)
        dbz = nfile.get_data("REF", len(ranges), scans=[scan]).filled(REF_CENSOR_FLOOR_DBZ)
        x, y, _ = antenna_vectors_to_cartesian(ranges, azimuths, elevations)
        lon, lat = cartesian_to_geographic_aeqd(x, y, site_lon, site_lat)
        i = np.rint((lat - grid_lat[0]) / 0.02).astype(np.int64)
        j = np.rint((lon - grid_lon[0]) / 0.02).astype(np.int64)
        in_grid = (i >= 0) & (i < grid_shape[0]) & (j >= 0) & (j < grid_shape[1])
        # Raw 0 marks a sampled below-threshold bin. Raw 1 is range-folded,
        # absent, or padded by Py-ART. Limit long-range beam sampling.
        good = in_grid & (raw != 1) & (ranges[None, :] >= 1000) & (ranges[None, :] <= 250000)
        seen_echo = good & (raw >= 2)
        np.maximum.at(peak, (i[good], j[good]), dbz[good])
        np.add.at(sample_count, (i[good], j[good]), 1)
        np.add.at(detected_count, (i[seen_echo], j[seen_echo]), 1)

    hit = sample_count > 0
    peak[~hit] = np.nan
    if not hit.any():
        raise ValueError("No NEXRAD gates sampled the requested domain")
    dims = ("latitude", "longitude")
    return xr.Dataset(
        data_vars={
            "dbz": (dims, peak, {"units": "dBZ", "long_name": "Level II reflectivity volume maximum"}),
            "valid": (dims, hit.astype(np.int8), {"long_name": "At least one usable reflectivity gate"}),
            "sampled_gates": (dims, sample_count),
            "detected_gates": (dims, detected_count),
        },
        coords={"latitude": grid_lat, "longitude": grid_lon % 360.0},
        attrs={
            "radar_latitude": site_lat,
            "radar_longitude": site_lon,
            "below_detection_dbz_floor": REF_CENSOR_FLOOR_DBZ,
            "coverage_description": (
                "Bins with usable raw reflectivity gates are valid. Raw code 0 is a "
                "sampled below-threshold gate with a -32 dBZ floor. Raw code 1 denotes a "
                "range-folded or missing gate. Cells with no usable gate are NaN. All "
                "elevations within 1–250 km range are composited by the maximum of binned gates."
            ),
        },
    )


def _stage_site(root: Path, case: str, site: str, source_kind: str = "s3") -> list[dict[str, object]]:
    spec = CASES[case]
    targets = [datetime.fromisoformat(t) for t in spec["times"]]
    source = root / "raw_nexrad"
    out = root / case
    out.mkdir(parents=True, exist_ok=True)
    low = targets[0] - timedelta(minutes=25)
    high = targets[-1] + timedelta(minutes=3)
    if source_kind == "gcs":
        candidates = _list_nexrad_gcs_keys(site, low, high)
    else:
        candidates = list_nexrad_s3_keys(site, spec["times"][0], timeout=18)
    candidates = sorted([(t, k) for t, k in candidates if low <= t <= high], reverse=True)
    results: dict[int, dict[str, object]] = {}

    # Select the latest second volume first, then make the first volume
    # distinct and older. Check the ray timestamps, not the filename.
    for index in (1, 0, 2):
        target = targets[index]
        assimilation = index < 2
        candidate_list = []
        for key_start, key in candidates:
            if assimilation:
                if key_start >= target or key_start < target - timedelta(minutes=22):
                    continue
                if index == 0 and key_start >= datetime.fromisoformat(str(results[1]["scan_start_utc"]).rstrip("Z")):
                    continue
            elif not (targets[1] < key_start < target + timedelta(minutes=2)):
                continue
            # For verification order candidates by expected end-time proximity,
            # then enforce tolerance using actual ray timestamps.
            candidate_list.append((key_start, key))
        if not assimilation:
            candidate_list.sort(key=lambda pair: abs(
                pair[0] + timedelta(minutes=6) - target
            ))
        for _, key in candidate_list:
            nfile, raw_path, url, first, last = _read_volume(key, source)
            try:
                if assimilation:
                    if last > target or target - last > timedelta(minutes=14):
                        continue
                    if index == 0 and last >= datetime.fromisoformat(str(results[1]["scan_start_utc"]).rstrip("Z")):
                        continue
                elif first <= targets[1] or abs(last - target) > timedelta(minutes=3):
                    continue
                dataset = _composite_grid(nfile, spec["center"])
            finally:
                nfile.close()

            filename = f"nexrad_{site}_{target.strftime('%Y%m%dT%H%M')}Z.nc"
            meta = {
                "site": site, "source": url, "scan_start_utc": _stamp(first),
                "scan_time_utc": _stamp(last), "nominal_time_utc": _stamp(target),
                "scan_end_minus_nominal_s": (last - target).total_seconds(),
                "role": ("assim_start", "assim_end", "holdout")[index],
                "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                "event_source": spec["event_source"],
                "n_valid_grid_cells": int(dataset["valid"].sum().item()),
                "n_detected_grid_cells": int((dataset["detected_gates"] > 0).sum().item()),
                "n_grid_cells": int(dataset["valid"].size),
                "peak_dbz": float(dataset["dbz"].max(skipna=True).item()),
            }
            dataset.attrs.update(meta)
            tmp_file = out / f".{filename}.partial.nc"
            dataset.to_netcdf(tmp_file, encoding={v: {"zlib": True, "complevel": 3} for v in dataset.data_vars})
            tmp_file.replace(out / filename)
            results[index] = {"file": f"{case}/{filename}", **meta}
            print(case, site, meta["role"], meta["scan_start_utc"], meta["scan_time_utc"],
                  f"coverage={meta['n_valid_grid_cells']}/{meta['n_grid_cells']}",
                  f"peak={meta['peak_dbz']:.1f} dBZ", flush=True)
            break
        else:
            raise ValueError(f"No valid volume for {case} {site} at {target}")
    return [results[i] for i in range(3)]


def _stage_hrrr(root: Path, case: str, source_kind: str = "s3") -> dict[str, object]:
    spec = CASES[case]
    time = datetime.fromisoformat(spec["times"][0]).replace(minute=0)
    lat_bounds, lon_bounds = spec["hrrr_bounds"]
    cache = root / case
    ds = fetch_hrrr_obs(
        time=time.isoformat(), lat_bounds=lat_bounds, lon_bounds=lon_bounds,
        variables=REF_VARIABLES, cache_dir=str(cache), source=source_kind, strict_real=True,
        timeout=25,
    )
    if "refc" not in ds or not any(bucket in str(ds.attrs.get("source", ""))
                                   for bucket in ("noaa-hrrr-bdp-pds", "high-resolution-rapid-refresh")):
        raise ValueError(f"Expected native HRRR f00 REFC in {cache}")
    filename = f"hrrr_{time.strftime('%Y%m%dt%Hz')}_f00_refc_tmp_ugrd_vgrd_pres.nc"
    path = cache / filename
    if not path.exists():
        raise ValueError(f"Expected HRRR cache file {path}")
    normalized = ds.drop_vars("step", errors="ignore")
    normalized.attrs.update(forecast_hour=0, valid_time_utc=_stamp(time), observation_role="auxiliary_context")
    pending = path.with_suffix(".normalized.nc")
    normalized.to_netcdf(pending)
    pending.replace(path)
    print(case, "HRRR", _stamp(time), list(ds.data_vars), flush=True)
    return {"file": f"{case}/{filename}", "valid_time_utc": _stamp(time), "role": "auxiliary_only",
            "source": ds.attrs["source"], "variables": list(ds.data_vars)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=["radar", "hrrr"], required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--site")
    parser.add_argument("--primary-only", action="store_true", help="Stage only each case's primary radar")
    parser.add_argument("--source", choices=["s3", "gcs"], default="s3",
                        help="NOAA archive mirror: AWS Open Data (s3) or Google Cloud public data (gcs)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    errors = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.kind == "radar":
            tasks = {pool.submit(_stage_site, args.out, case, site, args.source): (case, site)
                     for case, spec in CASES.items()
                     for site in (spec["sites"][:1] if args.primary_only else spec["sites"])
                     if args.site is None or args.site == site}
        else:
            tasks = {pool.submit(_stage_hrrr, args.out, case, args.source): (case, "hrrr") for case in CASES}
        for future in concurrent.futures.as_completed(tasks):
            try:
                data = future.result()
                results.extend(data if isinstance(data, list) else [data])
            except Exception as exc:
                errors.append({"task": tasks[future], "error": repr(exc)})
                print(f"ERROR: {tasks[future]}: {exc!r}", file=sys.stderr, flush=True)
    manifest = {"files": sorted(results, key=lambda entry: entry["file"]), "errors": errors}
    manifest_suffix = f"_{args.site}" if args.site else ""
    (args.out / f"{args.kind}{manifest_suffix}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    os.environ.setdefault("PYART_QUIET", "1")
    main()
