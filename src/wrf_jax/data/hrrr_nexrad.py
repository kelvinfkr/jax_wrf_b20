"""HRRR byte-range GRIB2, WeatherBench2 ERA5, and synthetic observation loaders (F11).

Provides pure-Python anonymous GCS access to:
- NOAA HRRR 3 km CONUS forecasts/analyses (``gs://high-resolution-rapid-refresh/``)
  via ``.idx`` inventory parsing and targeted HTTP/GCS byte-range reads.
- WeatherBench2 ERA5 Zarr (``gs://weatherbench2/datasets/era5/...``) with
  automatic coordinate normalization (``level`` bottom-to-top, ``latitude``
  South-to-North, ``longitude`` in ``[0, 360)``) and optional ARCO-ERA5 delegation
  for post-2023 timestamps.
- Deterministic offline synthetic observation generation for unit/CI testing.
"""

from __future__ import annotations

import bz2
from datetime import datetime, timezone
import io
import logging
import os
from pathlib import Path
import re
import struct
import tempfile
import time as pytime
from typing import Any, Sequence
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)

HRRR_GCS_BUCKET: str = "high-resolution-rapid-refresh"
HRRR_S3_BASE_URL: str = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
NEXRAD_S3_BASE_URL: str = "https://unidata-nexrad-level2.s3.amazonaws.com"
WEATHERBENCH2_ERA5_URL: str = (
    "gs://weatherbench2/datasets/era5/"
    "1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr"
)
ARCO_ERA5_ZARR_URL: str = (
    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
)


def _parse_iso_time(time_str: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a timezone-naive UTC datetime."""
    cleaned = str(time_str).strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def parse_hrrr_idx(
    idx_text: str,
    patterns: Sequence[str] | None = ("REFC:entire atmosphere",),
) -> list[dict[str, Any]]:
    """Parse NOAA HRRR ``.idx`` inventory text into exact GRIB2 byte ranges.

    Each HRRR ``.idx`` line has the colon-delimited format:
        ``<msg_id>:<start_byte>:d=<YYYYMMDDHH>:<VAR>:<LEVEL>:<FORECAST>:...``

    Args:
        idx_text: Full text content of a ``.grib2.idx`` file.
        patterns: Optional sequence of filter patterns. A line matches if any
            pattern is a substring of the line OR matches ``var`` / ``var:level``.
            Pass ``None`` or an empty sequence to return all records.

    Returns:
        List of dicts with keys ``msg_id``, ``start_byte``, ``end_byte``
        (``None`` for the final record in the file), ``date``, ``var``,
        ``level``, ``forecast``, and ``line``.
    """
    raw_records: list[dict[str, Any]] = []
    for raw_line in idx_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(":")
        if len(parts) < 5:
            continue
        try:
            start_byte = int(parts[1])
        except ValueError:
            continue
        msg_id = parts[0]
        date_field = parts[2]
        var = parts[3]
        level = parts[4]
        forecast = parts[5] if len(parts) > 5 else ""
        raw_records.append(
            {
                "msg_id": msg_id,
                "start_byte": start_byte,
                "end_byte": None,
                "date": date_field,
                "var": var,
                "level": level,
                "forecast": forecast,
                "line": line,
            }
        )

    # Sort by start_byte to compute exact inclusive end_byte for each message.
    raw_records.sort(key=lambda rec: rec["start_byte"])
    for idx in range(len(raw_records) - 1):
        raw_records[idx]["end_byte"] = raw_records[idx + 1]["start_byte"] - 1

    if not patterns:
        return raw_records

    matched: list[dict[str, Any]] = []
    for rec in raw_records:
        var_level = f"{rec['var']}:{rec['level']}"
        for pat in patterns:
            if pat == rec["var"] or pat == var_level or pat in rec["line"]:
                matched.append(rec)
                break
    return matched


def build_synthetic_obs_dataset(
    time: str = "2024-05-06T18:00:00",
    lat_bounds: tuple[float, float] = (32.0, 42.0),
    lon_bounds: tuple[float, float] = (256.0, 268.0),
    n_lat: int = 32,
    n_lon: int = 32,
) -> xr.Dataset:
    """Build a deterministic offline synthetic HRRR/radar observation dataset.

    Generates a realistic convective supercell composite reflectivity field
    (``refc`` in dBZ, clear-air background around ``-30 dBZ``, convective core
    peaking near ``52 dBZ``) along with surface ``t2m``, ``u10``, ``v10``, and
    ``sp`` on a South-to-North ``latitude`` and ``[0, 360)`` ``longitude`` grid.
    """
    dt = _parse_iso_time(time)
    lat_min, lat_max = sorted((float(lat_bounds[0]), float(lat_bounds[1])))
    lon_min, lon_max = sorted((float(lon_bounds[0]) % 360.0, float(lon_bounds[1]) % 360.0))

    lats = np.linspace(lat_min, lat_max, int(n_lat), dtype=np.float32)
    lons = np.linspace(lon_min, lon_max, int(n_lon), dtype=np.float32)
    lon2d, lat2d = np.meshgrid(lons, lats)

    # Normalized coordinates in [-1, 1] for placing convective cells.
    y_norm = (lat2d - 0.5 * (lat_min + lat_max)) / max(0.5 * (lat_max - lat_min), 1.0e-3)
    x_norm = (lon2d - 0.5 * (lon_min + lon_max)) / max(0.5 * (lon_max - lon_min), 1.0e-3)

    # Two convective storm cells in linear Z_e (mm^6 m^-3) converted to dBZ.
    cell_1 = np.exp(-((x_norm - 0.1) ** 2 / 0.08 + (y_norm + 0.05) ** 2 / 0.06))
    cell_2 = 0.45 * np.exp(-((x_norm + 0.35) ** 2 / 0.12 + (y_norm - 0.25) ** 2 / 0.10))
    ze_linear = 1.0e-3 + 1.6e5 * cell_1 + 3.0e4 * cell_2
    refc = (10.0 * np.log10(ze_linear)).astype(np.float32)

    # Consistent surface meteorological fields.
    t2m = (298.0 - 4.0 * y_norm - 3.5 * cell_1).astype(np.float32)
    u10 = (6.0 + 4.0 * y_norm + 3.0 * cell_1).astype(np.float32)
    v10 = (8.0 - 2.0 * x_norm + 4.0 * cell_1).astype(np.float32)
    sp = (97500.0 - 400.0 * cell_1 + 150.0 * x_norm).astype(np.float32)

    ds = xr.Dataset(
        data_vars={
            "refc": (("latitude", "longitude"), refc, {"units": "dBZ", "long_name": "Composite Radar Reflectivity"}),
            "t2m": (("latitude", "longitude"), t2m, {"units": "K", "long_name": "2m Temperature"}),
            "u10": (("latitude", "longitude"), u10, {"units": "m s-1", "long_name": "10m U Wind"}),
            "v10": (("latitude", "longitude"), v10, {"units": "m s-1", "long_name": "10m V Wind"}),
            "sp": (("latitude", "longitude"), sp, {"units": "Pa", "long_name": "Surface Pressure"}),
        },
        coords={
            "latitude": ("latitude", lats, {"units": "degrees_north"}),
            "longitude": ("longitude", lons, {"units": "degrees_east"}),
            "time": np.datetime64(dt),
        },
        attrs={
            "source": "synthetic_hrrr_obs",
            "valid_time": dt.isoformat(),
        },
    )
    return ds


def _normalize_era5_coords(ds: xr.Dataset) -> xr.Dataset:
    """Normalize ERA5/WeatherBench2 dataset coordinates to project conventions.

    - ``latitude`` strictly ascending (South-to-North)
    - ``longitude`` in ``[0, 360)`` strictly ascending
    - ``level`` (if present) strictly descending (bottom-to-top: 1000 -> 1 hPa)
    """
    if "longitude" in ds.coords:
        lon_vals = np.asarray(ds["longitude"].values, dtype=np.float64) % 360.0
        ds = ds.assign_coords(longitude=lon_vals).sortby("longitude")
    if "latitude" in ds.coords:
        lat_vals = np.asarray(ds["latitude"].values, dtype=np.float64)
        if lat_vals.size > 1 and lat_vals[0] > lat_vals[-1]:
            ds = ds.isel(latitude=slice(None, None, -1))
    if "level" in ds.coords:
        lev_vals = np.asarray(ds["level"].values, dtype=np.float64)
        if lev_vals.size > 1 and lev_vals[0] < lev_vals[-1]:
            ds = ds.isel(level=slice(None, None, -1))
    return ds


def _subset_lat_lon(
    ds: xr.Dataset,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
) -> xr.Dataset:
    """Subset an xarray Dataset to ``lat_bounds`` and ``lon_bounds``."""
    lat_min, lat_max = sorted((float(lat_bounds[0]), float(lat_bounds[1])))
    lon_min = float(lon_bounds[0]) % 360.0
    lon_max = float(lon_bounds[1]) % 360.0
    if lon_min > lon_max:
        lon_min, lon_max = lon_max, lon_min

    # Handle 1D regular lat/lon coordinates (ERA5/WeatherBench2) vs 2D curvilinear (HRRR).
    if "latitude" in ds.coords and ds["latitude"].ndim == 1 and "longitude" in ds.coords and ds["longitude"].ndim == 1:
        ds = _normalize_era5_coords(ds)
        return ds.sel(latitude=slice(lat_min, lat_max), longitude=slice(lon_min, lon_max))

    if "latitude" in ds.coords and "longitude" in ds.coords and ds["latitude"].ndim == 2:
        lat2d = np.asarray(ds["latitude"].values, dtype=np.float64)
        lon2d = np.asarray(ds["longitude"].values, dtype=np.float64) % 360.0
        mask = (
            (lat2d >= lat_min)
            & (lat2d <= lat_max)
            & (lon2d >= lon_min)
            & (lon2d <= lon_max)
        )
        if np.any(mask):
            ys, xs = np.where(mask)
            y_dim, x_dim = ds["latitude"].dims
            return ds.isel({y_dim: slice(int(ys.min()), int(ys.max()) + 1), x_dim: slice(int(xs.min()), int(xs.max()) + 1)})
    return ds


def fetch_weatherbench2_era5(
    start_time: str | None = None,
    end_time: str | None = None,
    lat_bounds: tuple[float, float] = (32.0, 42.0),
    lon_bounds: tuple[float, float] = (256.0, 268.0),
    cache_path: str | None = None,
    *,
    time: str | None = None,
    cache_dir: str | None = None,
    store_url: str = WEATHERBENCH2_ERA5_URL,
    variables: Sequence[str] | None = (
        "u_component_of_wind",
        "v_component_of_wind",
        "temperature",
        "specific_humidity",
        "geopotential",
        "surface_pressure",
        "2m_temperature",
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
    ),
) -> xr.Dataset:
    """Fetch regional ERA5 observations from WeatherBench2 (or ARCO-ERA5 for post-2023 dates).

    Supports both calling conventions:
    - ``fetch_weatherbench2_era5(start_time=..., end_time=..., lat_bounds=..., lon_bounds=..., cache_path=...)``
    - ``fetch_weatherbench2_era5(time=..., lat_bounds=..., lon_bounds=..., cache_dir=...)``

    Returns:
        Regional ``xarray.Dataset`` with ``float32`` arrays, ``latitude`` South-to-North,
        ``longitude`` in ``[0, 360)``, and ``level`` bottom-to-top (1000 -> 1 hPa).
    """
    if start_time is None and time is not None:
        start_time = time
    if start_time is None:
        raise ValueError("Either 'start_time' or 'time' must be provided.")
    if end_time is None:
        end_time = start_time

    dt_start = _parse_iso_time(start_time)
    dt_end = _parse_iso_time(end_time)

    # Resolve cache file path if cache_path or cache_dir is specified.
    resolved_cache: Path | None = None
    if cache_path is not None:
        resolved_cache = Path(cache_path)
    elif cache_dir is not None:
        tag = f"wb2_era5_{dt_start.strftime('%Y%m%dT%H%M')}_{dt_end.strftime('%Y%m%dT%H%M')}.nc"
        resolved_cache = Path(cache_dir) / tag

    if resolved_cache is not None and resolved_cache.exists():
        with xr.open_dataset(resolved_cache) as cached:
            return cached.load()

    # WeatherBench2's 1959-2023 store ends on 2023-01-10. For later dates (e.g. 2024),
    # try ARCO-ERA5 first via wrf_jax.data.arco_era5 or direct Zarr read.
    if dt_start >= datetime(2023, 1, 11):
        try:
            from wrf_jax.data.arco_era5 import fetch_era5_region

            ds = fetch_era5_region(
                start_time=start_time,
                end_time=end_time,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                cache_path=str(resolved_cache) if resolved_cache is not None else None,
            )
            return ds
        except Exception as exc:
            logger.info(
                "arco_era5 delegation unavailable for %s (%s); attempting direct ARCO-ERA5 Zarr.",
                start_time,
                exc,
            )
            store_url = ARCO_ERA5_ZARR_URL

    ds_remote = xr.open_zarr(store_url, storage_options={"token": "anon"}, consolidated=None)
    if variables is not None:
        keep = [v for v in variables if v in ds_remote.data_vars]
        if keep:
            ds_remote = ds_remote[keep]

    ds_sub = _subset_lat_lon(ds_remote, lat_bounds=lat_bounds, lon_bounds=lon_bounds)
    if "time" in ds_sub.coords:
        if dt_start == dt_end:
            ds_sub = ds_sub.sel(time=np.datetime64(dt_start), method="nearest")
        else:
            ds_sub = ds_sub.sel(time=slice(np.datetime64(dt_start), np.datetime64(dt_end)))
            if ds_sub.sizes.get("time", 0) == 0:
                ds_sub = _subset_lat_lon(ds_remote, lat_bounds=lat_bounds, lon_bounds=lon_bounds).sel(
                    time=np.datetime64(dt_start), method="nearest"
                )

    ds_loaded = ds_sub.load()
    for var_name in list(ds_loaded.data_vars):
        arr = ds_loaded[var_name]
        if np.issubdtype(arr.dtype, np.floating):
            ds_loaded[var_name] = arr.astype(np.float32)

    ds_loaded = _normalize_era5_coords(ds_loaded)
    ds_loaded.attrs["source"] = store_url

    if resolved_cache is not None:
        resolved_cache.parent.mkdir(parents=True, exist_ok=True)
        ds_loaded.to_netcdf(resolved_cache)

    return ds_loaded


def _http_get_with_retry(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    max_retries: int = 3,
) -> bytes:
    """Perform an HTTPS GET with exponential backoff retries."""
    import requests

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.content
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                pytime.sleep(min(2.0 ** attempt, 6.0))
    assert last_exc is not None
    raise last_exc


def _fetch_hrrr_bytes_s3(
    date_str: str,
    hour_str: str,
    product: str,
    fhr_str: str,
    variables: Sequence[str],
    *,
    timeout: float = 30.0,
) -> tuple[bytes, list[dict[str, Any]], str]:
    """Fetch matched HRRR GRIB2 messages directly over HTTPS from ``noaa-hrrr-bdp-pds``."""
    grib_rel = f"hrrr.{date_str}/conus/hrrr.t{hour_str}z.{product}f{fhr_str}.grib2"
    grib_url = f"{HRRR_S3_BASE_URL}/{grib_rel}"
    idx_url = f"{grib_url}.idx"
    idx_text = _http_get_with_retry(idx_url, timeout=timeout).decode("utf-8", errors="replace")
    records = parse_hrrr_idx(idx_text, patterns=variables)
    if not records:
        raise ValueError(f"No HRRR .idx records matched patterns={variables!r} in {idx_url}")
    chunks: list[bytes] = []
    for rec in records:
        start_b = int(rec["start_byte"])
        end_b = rec["end_byte"]
        range_hdr = f"bytes={start_b}-" if end_b is None else f"bytes={start_b}-{int(end_b)}"
        chunks.append(_http_get_with_retry(grib_url, headers={"Range": range_hdr}, timeout=timeout))
    return b"".join(chunks), records, grib_url


def _decode_hrrr_grib2_bytes(
    grib_bytes: bytes,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
) -> xr.Dataset:
    """Decode multi-level-type HRRR GRIB2 byte chunks via ``cfgrib`` and subset to region."""
    import cfgrib

    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tmp_f:
        tmp_path = tmp_f.name
        tmp_f.write(grib_bytes)
    try:
        try:
            dsets = cfgrib.open_datasets(tmp_path, backend_kwargs={"indexpath": ""})
        except Exception:
            dsets = [xr.open_dataset(tmp_path, engine="cfgrib", backend_kwargs={"indexpath": ""})]

        merged_vars: dict[str, Any] = {}
        ref_coords: dict[str, Any] = {}
        for ds_part in dsets:
            sub = _subset_lat_lon(ds_part, lat_bounds=lat_bounds, lon_bounds=lon_bounds).load()
            for cname in ("latitude", "longitude", "time", "valid_time"):
                if cname in sub.coords and cname not in ref_coords:
                    ref_coords[cname] = sub.coords[cname]
            for vname in list(sub.data_vars):
                arr = sub[vname]
                if arr.ndim == 2:
                    vals = np.asarray(arr.values, dtype=np.float32)
                    fill = np.float32(-30.0) if "ref" in str(vname).lower() else np.float32(np.nanmedian(vals[np.isfinite(vals)]) if np.any(np.isfinite(vals)) else 0.0)
                    vals = np.where(np.isfinite(vals), vals, fill)
                    merged_vars[str(vname)] = (arr.dims, vals, arr.attrs)
                elif arr.ndim == 3 and arr.shape[0] == 1:
                    vals = np.asarray(arr.values[0], dtype=np.float32)
                    vals = np.where(np.isfinite(vals), vals, np.float32(0.0))
                    merged_vars[str(vname)] = (arr.dims[1:], vals, arr.attrs)
        return xr.Dataset(data_vars=merged_vars, coords=ref_coords)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def fetch_hrrr_obs(
    time: str,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    *,
    variables: Sequence[str] = ("REFC:entire atmosphere",),
    forecast_hour: int = 0,
    product: str = "wrfsfc",
    cache_dir: str | None = None,
    allow_synthetic_fallback: bool = False,
    source: str = "auto",
    strict_real: bool = False,
    timeout: float = 30.0,
) -> xr.Dataset:
    """Fetch regional NOAA HRRR observations via pre-staged NetCDF, S3 HTTPS, or GCS ``.idx`` byte-range reads.

    Supports ``source="auto"`` (check local cache -> S3 direct HTTPS ``noaa-hrrr-bdp-pds`` ->
    GCS ``high-resolution-rapid-refresh``), ``source="s3"``, or ``source="gcs"``.
    When ``strict_real=True``, refuses silent ERA5 fallback if ``cfgrib`` is unavailable.
    """
    dt = _parse_iso_time(time)
    date_str = dt.strftime("%Y%m%d")
    hour_str = dt.strftime("%H")
    fhr_str = f"{int(forecast_hour):02d}"

    cache_file: Path | None = None
    if cache_dir is not None:
        var_tag = "_".join(v.split(":")[0].lower() for v in variables) or "all"
        for cand in (
            Path(cache_dir) / f"hrrr_{date_str}t{hour_str}z_f{fhr_str}_{var_tag}.nc",
            Path(cache_dir) / f"hrrr_{date_str}t{hour_str}z_f{fhr_str}.nc",
            Path(cache_dir) / f"hrrr_{date_str}t{hour_str}z.nc",
        ):
            if cand.exists():
                with xr.open_dataset(cand) as cached:
                    return cached.load()
        cache_file = Path(cache_dir) / f"hrrr_{date_str}t{hour_str}z_f{fhr_str}_{var_tag}.nc"

    grib_rel = f"{HRRR_GCS_BUCKET}/hrrr.{date_str}/conus/hrrr.t{hour_str}z.{product}f{fhr_str}.grib2"
    idx_rel = f"{grib_rel}.idx"

    grib_bytes: bytes | None = None
    records: list[dict[str, Any]] = []
    source_used = ""
    last_exc: Exception | None = None

    if source in ("auto", "s3"):
        try:
            grib_bytes, records, source_used = _fetch_hrrr_bytes_s3(
                date_str,
                hour_str,
                product,
                fhr_str,
                variables,
                timeout=timeout,
            )
        except Exception as exc:
            last_exc = exc

    if grib_bytes is None and source in ("auto", "gcs"):
        try:
            import gcsfs

            fs = gcsfs.GCSFileSystem(token="anon")
            with fs.open(idx_rel, "r", encoding="utf-8") as f_idx:
                idx_text = f_idx.read()

            records = parse_hrrr_idx(idx_text, patterns=variables)
            if not records:
                raise ValueError(f"No HRRR .idx records matched patterns={variables!r} in gs://{idx_rel}")

            chunks: list[bytes] = []
            for rec in records:
                start_b = int(rec["start_byte"])
                end_b = rec["end_byte"]
                if end_b is None:
                    chunk = fs.cat_file(grib_rel, start=start_b)
                else:
                    chunk = fs.cat_file(grib_rel, start=start_b, end=int(end_b) + 1)
                chunks.append(chunk)
            grib_bytes = b"".join(chunks)
            source_used = f"gs://{grib_rel}"
        except Exception as exc:
            last_exc = exc

    if grib_bytes is None:
        if allow_synthetic_fallback:
            warnings.warn(
                f"HRRR fetch failed ({last_exc}); returning synthetic observation dataset.",
                RuntimeWarning,
                stacklevel=2,
            )
            return build_synthetic_obs_dataset(time=time, lat_bounds=lat_bounds, lon_bounds=lon_bounds)
        assert last_exc is not None
        raise last_exc

    # Decode downloaded GRIB2 bytes using cfgrib if available.
    try:
        ds_sub = _decode_hrrr_grib2_bytes(grib_bytes, lat_bounds=lat_bounds, lon_bounds=lon_bounds)
        ds_sub.attrs["source"] = source_used
        ds_sub.attrs["hrrr_idx_matches"] = len(records)
        ds_sub.attrs["hrrr_bytes_downloaded"] = len(grib_bytes)

        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            ds_sub.to_netcdf(cache_file)
        return ds_sub

    except ImportError:
        msg = (
            "cfgrib/eccodes is not installed; HRRR GRIB2 byte-range download succeeded "
            f"({len(grib_bytes)} bytes, {len(records)} messages) but GRIB2 decoding requires "
            "'pip install cfgrib eccodes' (or pre-staged NetCDF in cache_dir)."
        )
        if allow_synthetic_fallback:
            warnings.warn(msg + " Falling back to synthetic observation dataset.", RuntimeWarning, stacklevel=2)
            return build_synthetic_obs_dataset(time=time, lat_bounds=lat_bounds, lon_bounds=lon_bounds)
        if strict_real:
            raise RuntimeError(msg)

        logger.warning("%s Falling back to real GCS WeatherBench2/ARCO-ERA5 observations.", msg)
        ds_fb = fetch_weatherbench2_era5(
            time=time,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
            cache_dir=cache_dir,
        )
        ds_fb.attrs["hrrr_idx_matches"] = len(records)
        ds_fb.attrs["hrrr_bytes_downloaded"] = len(grib_bytes)
        ds_fb.attrs["hrrr_decoder_note"] = "cfgrib_unavailable_used_era5_fallback"
        return ds_fb


def fetch_hrrr_refc(
    time: str,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    *,
    forecast_hour: int = 0,
    cache_dir: str | None = None,
    allow_synthetic_fallback: bool = False,
    source: str = "auto",
    strict_real: bool = False,
) -> xr.Dataset:
    """Convenience wrapper fetching HRRR composite reflectivity (``REFC``)."""
    return fetch_hrrr_obs(
        time=time,
        lat_bounds=lat_bounds,
        lon_bounds=lon_bounds,
        variables=("REFC:entire atmosphere",),
        forecast_hour=forecast_hour,
        cache_dir=cache_dir,
        allow_synthetic_fallback=allow_synthetic_fallback,
        source=source,
        strict_real=strict_real,
    )


_NEXRAD_KEY_TIME_RE = re.compile(r"^[A-Z0-9]{4}(\d{8})_(\d{6})_V06$")
# Known radar coordinates (lat, lon_deg_E) for pure-Python Archive-II fallback gridding.
_NEXRAD_STATION_COORDS: dict[str, tuple[float, float]] = {
    "KTLX": (35.3331, -97.2778),
    "KVNX": (36.7408, -98.1278),
    "KINX": (36.1750, -95.5644),
    "KTBW": (27.7055, -82.4017),
    "KMLB": (28.1133, -80.6542),
    "KAMX": (25.6111, -80.4128),
    "KHGX": (29.4719, -95.0792),
    "KDMX": (41.7311, -93.7228),
    "KMUX": (37.1553, -121.8983),
}


def list_nexrad_s3_keys(
    site: str,
    time: str,
    *,
    timeout: float = 30.0,
) -> list[tuple[datetime, str]]:
    """List ``unidata-nexrad-level2`` S3 keys for ``site`` on the UTC date of ``time``."""
    dt = _parse_iso_time(time)
    prefix = f"{dt.strftime('%Y/%m/%d')}/{site.upper()}/"
    url = f"{NEXRAD_S3_BASE_URL}/?list-type=2&prefix={prefix}"
    xml_bytes = _http_get_with_retry(url, timeout=timeout)
    root = ET.fromstring(xml_bytes)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    entries: list[tuple[datetime, str]] = []
    for elem in root.findall(".//s3:Contents/s3:Key", ns) or root.findall(".//Contents/Key"):
        key = (elem.text or "").strip()
        if not key or key.endswith("_MDM"):
            continue
        fname = key.split("/")[-1]
        m = _NEXRAD_KEY_TIME_RE.match(fname)
        if m:
            scan_dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            entries.append((scan_dt, key))
    entries.sort(key=lambda item: abs((item[0] - dt).total_seconds()))
    return entries


def _decode_nexrad_msg31_ref_python(raw_bytes: bytes, site_hint: str = "KTLX") -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Minimal pure-Python NEXRAD Archive-II (V06 + bzip2 Message 31) REF extractor.

    Returns ``(radar_lat, radar_lon, gate_lats, gate_lons, ref_dbz)`` for all valid
    reflectivity gates.
    """
    if len(raw_bytes) < 24 or not raw_bytes[:4].startswith(b"AR2V"):
        raise ValueError("Not a valid NEXRAD Archive-II V06 volume.")

    # Extract 4-char site ID from bytes 20..24 if available.
    site_bytes = raw_bytes[20:24].decode("ascii", errors="ignore").strip()
    site_id = site_bytes if site_bytes in _NEXRAD_STATION_COORDS else site_hint.upper()
    radar_lat, radar_lon = _NEXRAD_STATION_COORDS.get(site_id, (35.3331, -97.2778))

    offset = 24
    # First 134*2432 bytes are uncompressed metadata records if starting with compressed records afterwards,
    # or standard 4-byte signed int size followed by BZh9 bzip2 stream.
    gate_lats_list: list[np.ndarray] = []
    gate_lons_list: list[np.ndarray] = []
    gate_dbz_list: list[np.ndarray] = []

    while offset + 4 <= len(raw_bytes):
        rec_size = abs(struct.unpack(">i", raw_bytes[offset : offset + 4])[0])
        offset += 4
        if rec_size == 0 or offset + rec_size > len(raw_bytes):
            break
        chunk = raw_bytes[offset : offset + rec_size]
        offset += rec_size
        try:
            decompressed = bz2.decompress(chunk)
        except Exception:
            continue

        pos = 0
        while pos + 28 <= len(decompressed):
            # Each radial record inside a chunk starts with 12-byte CTM header + 16-byte msg header.
            msg_size_hw = struct.unpack(">H", decompressed[pos + 12 : pos + 14])[0]
            msg_type = decompressed[pos + 15]
            if msg_type == 31 and msg_size_hw > 0:
                msg_bytes = msg_size_hw * 2
                payload_start = pos + 28
                if payload_start + 68 <= len(decompressed):
                    az_deg = struct.unpack(">f", decompressed[payload_start + 12 : payload_start + 16])[0]
                    elev_deg = struct.unpack(">f", decompressed[payload_start + 24 : payload_start + 28])[0]
                    data_block_cnt = struct.unpack(">H", decompressed[payload_start + 30 : payload_start + 32])[0]
                    if 0 < data_block_cnt <= 12:
                        ptrs = struct.unpack(f">{data_block_cnt}I", decompressed[payload_start + 32 : payload_start + 32 + 4 * data_block_cnt])
                        for ptr in ptrs:
                            blk = payload_start + ptr
                            if blk + 28 <= len(decompressed) and decompressed[blk : blk + 4] == b"DREF":
                                n_gates, first_gate_m, gate_step_m = struct.unpack(">HHH", decompressed[blk + 8 : blk + 14])
                                word_size = decompressed[blk + 19]
                                scale, offset_val = struct.unpack(">ff", decompressed[blk + 20 : blk + 28])
                                data_off = blk + 28
                                if word_size == 8 and data_off + n_gates <= len(decompressed) and scale != 0.0:
                                    raw_u8 = np.frombuffer(decompressed[data_off : data_off + n_gates], dtype=np.uint8).astype(np.float32)
                                    valid = raw_u8 >= 2.0
                                    if np.any(valid):
                                        dbz = (raw_u8[valid] - offset_val) / scale
                                        rng_km = (first_gate_m + np.arange(n_gates, dtype=np.float32)[valid] * gate_step_m) * 1.0e-3 * np.cos(np.deg2rad(elev_deg))
                                        az_rad = np.deg2rad(az_deg)
                                        dlat = (rng_km * np.cos(az_rad)) / 111.19
                                        dlon = (rng_km * np.sin(az_rad)) / (111.19 * max(np.cos(np.deg2rad(radar_lat)), 0.2))
                                        gate_lats_list.append(radar_lat + dlat)
                                        gate_lons_list.append(radar_lon + dlon)
                                        gate_dbz_list.append(dbz)
                pos += 12 + msg_bytes
            else:
                pos += 2432

    if not gate_dbz_list:
        raise ValueError("Decoded zero Message-31 REF gates from NEXRAD V06 bytes.")
    return (
        radar_lat,
        radar_lon,
        np.concatenate(gate_lats_list),
        np.concatenate(gate_lons_list),
        np.concatenate(gate_dbz_list),
    )


def decode_nexrad_v06_to_grid(
    v06_source: str | Path | bytes,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    *,
    n_lat: int = 64,
    n_lon: int = 64,
    site_hint: str = "KTLX",
) -> xr.Dataset:
    """Decode a NEXRAD Level-II ``V06`` file/bytes and grid composite reflectivity onto ``(n_lat, n_lon)``."""
    lat_min, lat_max = sorted((float(lat_bounds[0]), float(lat_bounds[1])))
    lon_min_raw, lon_max_raw = float(lon_bounds[0]), float(lon_bounds[1])
    lon_min_360, lon_max_360 = sorted((lon_min_raw % 360.0, lon_max_raw % 360.0))

    lats_1d = np.linspace(lat_min, lat_max, int(n_lat), dtype=np.float32)
    lons_360 = np.linspace(lon_min_360, lon_max_360, int(n_lon), dtype=np.float32)
    lons_180 = ((lons_360 + 180.0) % 360.0) - 180.0

    gate_lats: np.ndarray | None = None
    gate_lons_180: np.ndarray | None = None
    gate_dbz: np.ndarray | None = None
    decoder_used = "pyart"

    # 1. Prefer arm-pyart when installed.
    try:
        import pyart  # type: ignore[import-not-found]

        tmp_cleanup: str | None = None
        if isinstance(v06_source, (bytes, bytearray)):
            with tempfile.NamedTemporaryFile(suffix="_V06", delete=False) as tf:
                tf.write(v06_source)
                tmp_cleanup = tf.name
            path_to_read = tmp_cleanup
        else:
            path_to_read = str(v06_source)
        try:
            radar = pyart.io.read_nexrad_archive(path_to_read)
            lat_all, lon_all, _ = radar.get_gate_lat_lon_alt(0)
            ref_field = "reflectivity" if "reflectivity" in radar.fields else next(iter(radar.fields))
            # Composite max across all sweeps onto lowest-sweep/combined gate locations.
            lats_acc, lons_acc, dbz_acc = [], [], []
            for sw_idx in range(radar.nsweeps):
                glat, glon, _ = radar.get_gate_lat_lon_alt(sw_idx)
                sw_slice = radar.get_slice(sw_idx)
                gref = np.ma.filled(radar.fields[ref_field]["data"][sw_slice], np.nan)
                valid = np.isfinite(gref) & (gref > -32.0)
                if np.any(valid):
                    lats_acc.append(np.asarray(glat[valid], dtype=np.float32))
                    lons_acc.append((((np.asarray(glon[valid], dtype=np.float32) + 180.0) % 360.0) - 180.0))
                    dbz_acc.append(np.asarray(gref[valid], dtype=np.float32))
            if lats_acc:
                gate_lats = np.concatenate(lats_acc)
                gate_lons_180 = np.concatenate(lons_acc)
                gate_dbz = np.concatenate(dbz_acc)
        finally:
            if tmp_cleanup is not None:
                try:
                    os.remove(tmp_cleanup)
                except OSError:
                    pass
    except ImportError:
        decoder_used = "python_msg31"
        raw = v06_source if isinstance(v06_source, (bytes, bytearray)) else Path(v06_source).read_bytes()
        _, _, gate_lats, gate_lons_180, gate_dbz = _decode_nexrad_msg31_ref_python(raw, site_hint=site_hint)

    if gate_lats is None or gate_lons_180 is None or gate_dbz is None or gate_dbz.size == 0:
        raise ValueError("NEXRAD V06 decoding produced zero valid reflectivity gates.")

    # Bin/composite-max valid radar gates onto regular target (n_lat, n_lon) grid.
    grid_dbz = np.full((int(n_lat), int(n_lon)), -30.0, dtype=np.float32)
    dlat = max((lat_max - lat_min) / max(int(n_lat) - 1, 1), 1.0e-4)
    dlon = max((lons_180[-1] - lons_180[0]) / max(int(n_lon) - 1, 1), 1.0e-4)

    iy = np.rint((gate_lats - lat_min) / dlat).astype(np.int64)
    ix = np.rint((gate_lons_180 - lons_180[0]) / dlon).astype(np.int64)
    in_dom = (iy >= 0) & (iy < int(n_lat)) & (ix >= 0) & (ix < int(n_lon))
    if np.any(in_dom):
        np.maximum.at(grid_dbz, (iy[in_dom], ix[in_dom]), gate_dbz[in_dom])

    return xr.Dataset(
        data_vars={
            "dbz": (("latitude", "longitude"), grid_dbz, {"units": "dBZ", "long_name": "NEXRAD Composite Reflectivity"}),
            "refc": (("latitude", "longitude"), grid_dbz, {"units": "dBZ", "long_name": "NEXRAD Composite Reflectivity"}),
        },
        coords={
            "latitude": ("latitude", lats_1d, {"units": "degrees_north"}),
            "longitude": ("longitude", lons_360, {"units": "degrees_east"}),
        },
        attrs={
            "source": f"unidata-nexrad-level2:{decoder_used}",
            "site": site_hint.upper(),
            "n_valid_gates": int(np.sum(in_dom)),
        },
    )


def fetch_nexrad_level2_obs(
    site: str,
    time: str,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    *,
    n_lat: int = 64,
    n_lon: int = 64,
    cache_dir: str | None = None,
    allow_synthetic_fallback: bool = False,
    timeout: float = 30.0,
) -> xr.Dataset:
    """Fetch & grid NEXRAD Level-II ``V06`` reflectivity from ``unidata-nexrad-level2`` or staged cache."""
    dt = _parse_iso_time(time)
    tag = f"nexrad_{site.upper()}_{dt.strftime('%Y%m%dT%H%M')}Z"
    cache_nc: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        for cand in (cdir / f"{tag}.nc", cdir / f"nexrad_{site.upper()}.nc"):
            if cand.exists():
                with xr.open_dataset(cand) as cached:
                    return cached.load()
        cache_nc = cdir / f"{tag}.nc"

    try:
        keys = list_nexrad_s3_keys(site, time, timeout=timeout)
        if not keys:
            raise FileNotFoundError(f"No NEXRAD Level-II scans found for {site} near {time}")
        scan_dt, best_key = keys[0]
        v06_url = f"{NEXRAD_S3_BASE_URL}/{best_key}"
        raw_bytes = _http_get_with_retry(v06_url, timeout=timeout)
        ds = decode_nexrad_v06_to_grid(
            raw_bytes,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
            n_lat=n_lat,
            n_lon=n_lon,
            site_hint=site,
        )
        ds.attrs["source"] = v06_url
        ds.attrs["scan_time_utc"] = scan_dt.isoformat()
        if cache_nc is not None:
            cache_nc.parent.mkdir(parents=True, exist_ok=True)
            ds.to_netcdf(cache_nc)
        return ds
    except Exception as exc:
        if allow_synthetic_fallback:
            warnings.warn(
                f"NEXRAD Level-II fetch failed ({exc}); returning synthetic radar dBZ dataset.",
                RuntimeWarning,
                stacklevel=2,
            )
            syn = build_synthetic_obs_dataset(time=time, lat_bounds=lat_bounds, lon_bounds=lon_bounds, n_lat=n_lat, n_lon=n_lon)
            return syn.assign(dbz=syn["refc"])
        raise


__all__ = [
    "ARCO_ERA5_ZARR_URL",
    "HRRR_GCS_BUCKET",
    "HRRR_S3_BASE_URL",
    "NEXRAD_S3_BASE_URL",
    "WEATHERBENCH2_ERA5_URL",
    "build_synthetic_obs_dataset",
    "decode_nexrad_v06_to_grid",
    "fetch_hrrr_obs",
    "fetch_hrrr_refc",
    "fetch_nexrad_level2_obs",
    "fetch_weatherbench2_era5",
    "list_nexrad_s3_keys",
    "parse_hrrr_idx",
]
