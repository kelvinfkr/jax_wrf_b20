"""Anonymous GCS ARCO-ERA5 Zarr-v3 regional slicer with local NetCDF4 caching."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile

import numpy as np
import xarray as xr


def _load_mounted_fetch_fn():
    override = os.environ.get("WRF_JAX_MOUNTED_ERA5_LOADER", "").strip()
    if override:
        loader_path = Path(override)
        if loader_path.is_file():
            spec = importlib.util.spec_from_file_location(
                "wrf_jax_mounted_era5_loader_override", loader_path
            )
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return getattr(mod, "fetch_era5_region_jaxwrf", None)
    try:
        from wrf_jax.data.mounted_era5_loader import fetch_era5_region_jaxwrf as _fn

        return _fn
    except Exception:
        return None


fetch_era5_region_jaxwrf = _load_mounted_fetch_fn()

ARCO_ERA5_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"

DEFAULT_3D_VARS: tuple[str, ...] = (
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "geopotential",
    "specific_humidity",
)

DEFAULT_2D_VARS: tuple[str, ...] = (
    "surface_pressure",
    "geopotential_at_surface",
    "land_sea_mask",
    "skin_temperature",
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
)


def _normalize_lon(lon: float, *, allow_360: bool = False) -> float:
    val = float(lon)
    if allow_360 and val == 360.0:
        return 360.0
    return val % 360.0


def _sanitize_token(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(text)).strip("_")


def _resolve_cache_path(
    cache_path: str | Path | None,
    start_time: str,
    end_time: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> Path | None:
    if cache_path is not None:
        return Path(cache_path)
    content_dir = Path("/content")
    if content_dir.exists() and os.access(content_dir, os.W_OK):
        cache_dir = content_dir / "cache"
        fname = (
            f"era5_{_sanitize_token(start_time)}_{_sanitize_token(end_time)}"
            f"_lat{lat_min:.2f}_{lat_max:.2f}_lon{lon_min:.2f}_{lon_max:.2f}.nc"
        )
        return cache_dir / fname
    return None


def _ensure_canonical_orientation(ds: xr.Dataset) -> xr.Dataset:
    """Ensure level is descending (1000 -> 1 hPa) and latitude is ascending (S -> N)."""
    if "level" in ds.coords and ds.sizes.get("level", 0) > 1:
        lev = np.asarray(ds["level"].values, dtype=np.float64)
        if lev[0] < lev[-1]:
            ds = ds.isel(level=slice(None, None, -1))
    if "latitude" in ds.coords and ds.sizes.get("latitude", 0) > 1:
        lat = np.asarray(ds["latitude"].values, dtype=np.float64)
        if lat[0] > lat[-1]:
            ds = ds.isel(latitude=slice(None, None, -1))
    return ds


def fetch_era5_region(
    start_time: str,
    end_time: str,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    cache_path: str | None = None,
    *,
    variables_3d: tuple[str, ...] = DEFAULT_3D_VARS,
    variables_2d: tuple[str, ...] = DEFAULT_2D_VARS,
    store_url: str = ARCO_ERA5_URL,
) -> xr.Dataset:
    """Fetch a regional space-time slice of ARCO-ERA5 anonymously from GCS.

    Returns an in-memory ``xarray.Dataset`` with:
      - ``level`` strictly descending in hPa (bottom-to-top: 1000 -> 1 hPa),
      - ``latitude`` strictly ascending in degrees (South-to-North),
      - ``longitude`` normalized to ``[0, 360)``.

    If ``cache_path`` is provided (or ``/content`` is writable when ``cache_path`` is
    ``None``), the compact NetCDF4 slice is cached locally and reused on subsequent calls.
    """
    if len(lat_bounds) != 2 or len(lon_bounds) != 2:
        raise ValueError(
            f"Expected 2-tuples for lat_bounds/lon_bounds, got {lat_bounds!r}, {lon_bounds!r}"
        )
    lat_min, lat_max = float(lat_bounds[0]), float(lat_bounds[1])
    if not (np.isfinite(lat_min) and np.isfinite(lat_max)):
        raise ValueError(f"lat_bounds must be finite, got {lat_bounds!r}")
    if lat_min < -90.0 or lat_max > 90.0:
        raise ValueError(f"lat_bounds must be within [-90, 90], got {lat_bounds!r}")
    if lat_min >= lat_max:
        raise ValueError(f"lat_bounds must satisfy south < north, got {lat_bounds!r}")

    lon_raw0, lon_raw1 = float(lon_bounds[0]), float(lon_bounds[1])
    if not (np.isfinite(lon_raw0) and np.isfinite(lon_raw1)):
        raise ValueError(f"lon_bounds must be finite, got {lon_bounds!r}")
    lon_min = _normalize_lon(lon_raw0, allow_360=False)
    lon_max = _normalize_lon(lon_raw1, allow_360=(lon_raw1 == 360.0))

    resolved_cache = _resolve_cache_path(
        cache_path, start_time, end_time, lat_min, lat_max, lon_min, lon_max
    )
    if resolved_cache is not None and resolved_cache.exists():
        with xr.open_dataset(resolved_cache, engine="netcdf4") as cached:
            ds = cached.load()
        return _ensure_canonical_orientation(ds)

    source_mode = os.environ.get("WRF_JAX_ERA5_SOURCE", "auto").strip().lower()
    if source_mode not in {"auto", "gcs", "mounted", "mounted_first"}:
        raise ValueError(
            f"Unsupported WRF_JAX_ERA5_SOURCE={source_mode!r}; "
            "expected one of ('auto', 'gcs', 'mounted', 'mounted_first')"
        )
    mount_root = Path(
        os.environ.get("WRF_JAX_MOUNTED_ERA5_ROOT", "/inspire/dataset/era5-1979-2024/v1")
    )
    mount_exists = mount_root.exists()
    is_mounted_store = str(store_url).startswith("/inspire/dataset/")

    def _call_mounted() -> xr.Dataset:
        if fetch_era5_region_jaxwrf is None:
            raise RuntimeError("mounted_era5_loader.fetch_era5_region_jaxwrf is unavailable")
        return fetch_era5_region_jaxwrf(
            start_time=start_time,
            end_time=end_time,
            lat_bounds=(lat_min, lat_max),
            lon_bounds=lon_bounds,
            cache_path=str(resolved_cache) if resolved_cache is not None else None,
            variables_3d=variables_3d,
            variables_2d=variables_2d,
            era5_root=str(mount_root),
        )

    if is_mounted_store or source_mode == "mounted":
        return _call_mounted()
    if source_mode == "mounted_first" and store_url == ARCO_ERA5_URL and mount_exists:
        try:
            return _call_mounted()
        except Exception:
            pass

    try:
        remote = xr.open_zarr(
            store_url,
            chunks=None,
            storage_options={"token": "anon"},
        )

        requested = list(dict.fromkeys((*variables_3d, *variables_2d)))
        available = [v for v in requested if v in remote.data_vars]
        missing_3d = [v for v in variables_3d if v not in available]
        if missing_3d:
            raise KeyError(f"Required 3D ARCO-ERA5 variables missing from store: {missing_3d}")

        sub = remote[available].sel(time=slice(start_time, end_time))
        if sub.sizes.get("time", 0) == 0:
            raise ValueError(
                f"No ARCO-ERA5 time steps found in [{start_time}, {end_time}] at {store_url}"
            )

        lat_vals = np.asarray(sub["latitude"].values, dtype=np.float64)
        if lat_vals.size > 1 and lat_vals[0] > lat_vals[-1]:
            # ARCO-ERA5 native latitude is North-to-South (90 -> -90)
            sub = sub.sel(latitude=slice(lat_max, lat_min))
        else:
            sub = sub.sel(latitude=slice(lat_min, lat_max))

        if lon_min <= lon_max:
            sub = sub.sel(longitude=slice(lon_min, lon_max))
        else:
            # Handle domain crossing the 0E / 360E prime meridian
            east_part = sub.sel(longitude=slice(lon_min, 360.0))
            west_part = sub.sel(longitude=slice(0.0, lon_max))
            sub = xr.concat([east_part, west_part], dim="longitude")

        ds = sub.load()
    except Exception:
        if source_mode == "auto" and store_url == ARCO_ERA5_URL and mount_exists:
            return _call_mounted()
        raise
    ds = _ensure_canonical_orientation(ds)

    # Cast floating data variables to float32 to keep cache & memory compact
    for var_name in list(ds.data_vars):
        if np.issubdtype(ds[var_name].dtype, np.floating):
            ds[var_name] = ds[var_name].astype(np.float32)

    # Sanity-check ordering and non-empty data
    if "level" in ds.coords and ds.sizes["level"] > 1:
        lev = np.asarray(ds["level"].values, dtype=np.float64)
        if not (lev[0] > lev[-1]):
            raise RuntimeError(f"Expected bottom-to-top level ordering, got {lev[0]} -> {lev[-1]}")
    if "latitude" in ds.coords and ds.sizes["latitude"] > 1:
        lat = np.asarray(ds["latitude"].values, dtype=np.float64)
        if not (lat[0] < lat[-1]):
            raise RuntimeError(f"Expected South-to-North latitude ordering, got {lat[0]} -> {lat[-1]}")
    if "temperature" in ds.data_vars and np.all(np.isnan(ds["temperature"].values)):
        raise ValueError(
            f"ARCO-ERA5 slice for [{start_time}, {end_time}] returned all-NaN temperature values."
        )

    if resolved_cache is not None:
        resolved_cache.parent.mkdir(parents=True, exist_ok=True)
        encoding = {
            v: {"zlib": True, "complevel": 2}
            for v in ds.data_vars
        }
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=resolved_cache.parent,
                prefix=f".{resolved_cache.stem}_",
                suffix=".tmp.nc",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
            ds.to_netcdf(tmp_path, engine="netcdf4", encoding=encoding)
            os.replace(tmp_path, resolved_cache)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return ds


__all__ = [
    "ARCO_ERA5_URL",
    "DEFAULT_3D_VARS",
    "DEFAULT_2D_VARS",
    "fetch_era5_region",
    "fetch_era5_region_jaxwrf",
]
