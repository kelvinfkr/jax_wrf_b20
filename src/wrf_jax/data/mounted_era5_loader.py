"""Mounted ERA5 & NCAR GDEX loader compatible with jax_wrf fetch_era5_region."""

from __future__ import annotations

import datetime as dt
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
import xarray as xr
import zarr

IGNORE_NAMES = {chr(36) + 'RECYCLE.BIN', 'System Volume Information'}
G_STD = 9.80665

ARCO_ERA5_URL = 'gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'

DEFAULT_ERA5_ROOT = '/inspire/dataset/era5-1979-2024/v1'
DEFAULT_GDEX_ROOT = '/inspire/dataset/gdex-d633000/v1'

DEFAULT_3D_VARS: tuple[str, ...] = (
    'temperature',
    'u_component_of_wind',
    'v_component_of_wind',
    'geopotential',
    'specific_humidity',
)

DEFAULT_2D_VARS: tuple[str, ...] = (
    'surface_pressure',
    'geopotential_at_surface',
    'land_sea_mask',
    'skin_temperature',
    '2m_temperature',
    '10m_u_component_of_wind',
    '10m_v_component_of_wind',
)

UPPER_VARS = ('u', 'v', 't', 'q', 'z')
STATIC_VARS = ('lsm', 'z_sfc')
SURFACE_VARS = ('sp', 'msl', 't2m', 'd2m', 'u10', 'v10', 'tp', 'ssrd', 'csf', 'lsf', 'sst', 'skt', 'lsm', 'z_sfc')
DEFAULT_VARS = ('u', 'v', 't', 'q', 'z', 'sp', 'msl', 't2m', 'd2m', 'u10', 'v10')

VAR_ALIASES: dict[str, str] = {
    'u': 'u', 'uwnd': 'u', 'u_component_of_wind': 'u', 'eastward_wind': 'u',
    'v': 'v', 'vwnd': 'v', 'v_component_of_wind': 'v', 'northward_wind': 'v',
    't': 't', 'tatm': 't', 'temp': 't', 'temperature': 't', 'air_temperature': 't',
    'q': 'q', 'qhum': 'q', 'shum': 'q', 'specific_humidity': 'q',
    'z': 'z', 'geop': 'z', 'geopotential': 'z',
    'z_sfc': 'z_sfc', 'geopotential_at_surface': 'z_sfc', 'orog': 'z_sfc',
    'lsm': 'lsm', 'land_sea_mask': 'lsm', 'land_area_fraction': 'lsm',
    'skt': 'skt', 'skin_temperature': 'skt', 'SKT': 'skt',
    'sp': 'sp', 'surface_pressure': 'sp', 'SP': 'sp',
    'msl': 'msl', 'mslp': 'msl', 'mean_sea_level_pressure': 'msl', 'MSL': 'msl',
    't2m': 't2m', '2t': 't2m', '2m_temperature': 't2m', 'VAR_2T': 't2m',
    'd2m': 'd2m', '2d': 'd2m', '2m_dewpoint_temperature': 'd2m', 'VAR_2D': 'd2m',
    'u10': 'u10', '10u': 'u10', 'u10m': 'u10', '10m_u_component_of_wind': 'u10', 'VAR_10U': 'u10',
    'v10': 'v10', '10v': 'v10', 'v10m': 'v10', '10m_v_component_of_wind': 'v10', 'VAR_10V': 'v10',
    'tp': 'tp', 'total_precipitation': 'tp',
    'ssrd': 'ssrd', 'surface_solar_radiation_downwards': 'ssrd',
    'csf': 'csf', 'convective_snowfall': 'csf',
    'lsf': 'lsf', 'large_scale_snowfall': 'lsf',
    'sst': 'sst', 'sea_surface_temperature': 'sst',
}

CANON_TO_JAXWRF: dict[str, str] = {
    't': 'temperature',
    'u': 'u_component_of_wind',
    'v': 'v_component_of_wind',
    'z': 'geopotential',
    'q': 'specific_humidity',
    'sp': 'surface_pressure',
    'z_sfc': 'geopotential_at_surface',
    'lsm': 'land_sea_mask',
    'skt': 'skin_temperature',
    't2m': '2m_temperature',
    'd2m': '2m_dewpoint_temperature',
    'u10': '10m_u_component_of_wind',
    'v10': '10m_v_component_of_wind',
    'msl': 'mean_sea_level_pressure',
    'tp': 'total_precipitation',
    'ssrd': 'surface_solar_radiation_downwards',
    'csf': 'convective_snowfall',
    'lsf': 'large_scale_snowfall',
    'sst': 'sea_surface_temperature',
}

PL_PREFIX = {'u': 'uwnd', 'v': 'vwnd', 't': 'tatm', 'q': 'qhum', 'z': 'geop'}
USB5_SUBDIR = {
    'u10': '10m_u_component_of_wind',
    'v10': '10m_v_component_of_wind',
    't2m': '2m_temperature',
    'msl': 'mean_sea_level_pressure',
    'tp': 'total_precipitation',
    'ssrd': 'surface_solar_radiation_downwards',
    'csf': 'convective_snowfall',
    'lsf': 'large_scale_snowfall',
    'skt': 'skin_temperature',
}
GDEX_PATTERNS = {
    'sp': ('128_134_sp', 'SP'),
    'msl': ('128_151_msl', 'MSL'),
    'u10': ('128_165_10u', 'VAR_10U'),
    'v10': ('128_166_10v', 'VAR_10V'),
    't2m': ('128_167_2t', 'VAR_2T'),
    'd2m': ('128_168_2d', 'VAR_2D'),
}

_JAXWRF_KWARGS = frozenset({
    'cache_path',
    'variables_3d',
    'variables_2d',
    'store_url',
    'fallback_skin_to_t2m',
    'strict_2d',
})


class MissingTimeError(KeyError):
    """Raised when requested timestamps are missing or listed in ignore_dates."""


def _to_ts(val: str | dt.datetime | dt.date | pd.Timestamp | np.datetime64) -> pd.Timestamp:
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return ts


def _normalize_lon(lon: float, *, allow_360: bool = False) -> float:
    val = float(lon)
    if allow_360 and val == 360.0:
        return 360.0
    return val % 360.0


def _sanitize_token(text: str) -> str:
    return ''.join(ch if ch.isalnum() else '_' for ch in str(text)).strip('_')


def _resolve_cache_path(
    cache_path: str | Path | None,
    start_time: Any,
    end_time: Any,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> Path | None:
    if cache_path is not None:
        return Path(cache_path)
    content_dir = Path('/content')
    if content_dir.exists() and os.access(content_dir, os.W_OK):
        cache_dir = content_dir / 'cache'
        fname = (
            f'era5_{_sanitize_token(start_time)}_{_sanitize_token(end_time)}'
            f'_lat{lat_min:.2f}_{lat_max:.2f}_lon{lon_min:.2f}_{lon_max:.2f}.nc'
        )
        return cache_dir / fname
    return None


def _ensure_canonical_jaxwrf_orientation(ds: xr.Dataset) -> xr.Dataset:
    """Ensure level is descending (1000 -> 1 hPa) and latitude is ascending (S -> N)."""
    if 'level' in ds.coords and ds.sizes.get('level', 0) > 1:
        lev = np.asarray(ds['level'].values, dtype=np.float64)
        if lev[0] < lev[-1]:
            ds = ds.isel(level=slice(None, None, -1))
    if 'latitude' in ds.coords and ds.sizes.get('latitude', 0) > 1:
        lat = np.asarray(ds['latitude'].values, dtype=np.float64)
        if lat[0] > lat[-1]:
            ds = ds.isel(latitude=slice(None, None, -1))
    return ds


def _is_valid_entry(p: Path) -> bool:
    return p.name not in IGNORE_NAMES and not p.name.startswith('.')


def _find_pl_file(era5_root: Path, var: str, year: int, month: int) -> Path:
    pfx = PL_PREFIX[var]
    fname = f'{pfx}_{year:04d}_{month:02d}.nc'
    if 1979 <= year <= 1995:
        cand = era5_root / 'usb-4' / 'pressure_level_1979-1995' / f'{year:04d}' / fname
    elif 1996 <= year <= 1999:
        cand = era5_root / 'usb-3' / 'pressure_level_1996-1999' / f'{year:04d}' / fname
    elif 2000 <= year <= 2017:
        cand = era5_root / 'usb-2' / 'pressure_level_2000-2017' / f'{year:04d}' / fname
    elif 2018 <= year <= 2024:
        cand = era5_root / 'usb-3' / 'pressure_level_2018-2024' / f'{year:04d}' / fname
    else:
        raise FileNotFoundError(f'No mounted ERA5 pressure-level directory for year {year}')
    if cand.exists() and _is_valid_entry(cand):
        return cand
    # Fallback scan ignoring garbage directories for custom/synthetic layouts
    for usb in sorted(era5_root.glob('usb-*')):
        if not _is_valid_entry(usb) or not usb.is_dir():
            continue
        for sub in sorted(usb.iterdir()):
            if not _is_valid_entry(sub) or not sub.is_dir() or 'pressure_level' not in sub.name:
                continue
            for p in (sub / f'{year:04d}' / fname, sub / fname):
                if p.exists():
                    return p
    raise FileNotFoundError(f'Missing ERA5 pressure-level file: {cand}')


def _find_usb5_file(era5_root: Path, var: str, year: int, month: int) -> Path | None:
    if var not in USB5_SUBDIR:
        return None
    sub = USB5_SUBDIR[var]
    base = era5_root / 'usb-5' / 'surface_1979-2024' / f'{year:04d}' / sub
    for fname in (f'{sub}_{year:04d}{month:02d}.nc', f'{sub}_{year:04d}_{month:02d}.nc'):
        cand = base / fname
        if cand.exists() and _is_valid_entry(cand):
            return cand
    return None


def _find_gdex_file(gdex_root: Path, var: str, year: int, month: int) -> Path | None:
    if var not in GDEX_PATTERNS:
        return None
    code, _ = GDEX_PATTERNS[var]
    ym_dir = gdex_root / 'NCAR_GLOBAL' / 'e5.oper.an.sfc' / f'{year:04d}{month:02d}'
    if not ym_dir.exists():
        return None
    matches = sorted(p for p in ym_dir.glob(f'e5.oper.an.sfc.{code}.*.nc') if _is_valid_entry(p))
    return matches[0] if matches else None


def _slice_spatial_coords(
    da: xr.DataArray,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    lon_convention: Literal['-180_180', '0_360'],
    lat_ascending: bool,
) -> xr.DataArray:
    da = da.sortby('lat')
    lat_lo, lat_hi = lat_bounds
    da = da.sel(lat=slice(lat_lo, lat_hi))
    if da.sizes['lat'] == 0:
        raise ValueError(f'Empty latitude slice for bounds {lat_bounds}')
    if not lat_ascending:
        da = da.sortby('lat', ascending=False)

    # Normalize lon to [0, 360) without duplicate 0/360 seam
    lon_vals = np.mod(da['lon'].values.astype(np.float64), 360.0)
    da = da.assign_coords(lon=lon_vals).sortby('lon')
    _, unique_idx = np.unique(np.round(da['lon'].values, 6), return_index=True)
    if len(unique_idx) < da.sizes['lon']:
        da = da.isel(lon=np.sort(unique_idx))

    lon_lo, lon_hi = lon_bounds
    lo_360 = lon_lo % 360.0
    hi_360 = lon_hi % 360.0
    is_global = abs(lon_hi - lon_lo) >= 359.0 and (
        np.isclose(lo_360, hi_360) or np.isclose((hi_360 - lo_360) % 360.0, 359.75, atol=0.3)
    )
    if is_global:
        if lon_convention == '-180_180':
            l_conv = np.where(da['lon'].values >= 180.0, da['lon'].values - 360.0, da['lon'].values)
            da = da.assign_coords(lon=l_conv).sortby('lon')
    elif lon_hi == 360.0 and lon_lo >= 0.0:
        da = da.sel(lon=slice(lo_360, 360.0))
        if lon_convention == '-180_180' and lo_360 >= 180.0:
            da = da.assign_coords(lon=da['lon'].values - 360.0).sortby('lon')
    elif lo_360 <= hi_360:
        da = da.sel(lon=slice(lo_360, hi_360))
        if lon_convention == '-180_180' and lo_360 >= 180.0:
            da = da.assign_coords(lon=da['lon'].values - 360.0).sortby('lon')
    else:
        part1 = da.sel(lon=slice(lo_360, 360.0))
        part2 = da.sel(lon=slice(0.0, hi_360))
        if lon_convention == '-180_180':
            part1 = part1.assign_coords(lon=part1['lon'].values - 360.0)
        else:
            part2 = part2.assign_coords(lon=part2['lon'].values + 360.0)
        da = xr.concat([part1, part2], dim='lon')

    if da.sizes['lon'] == 0:
        raise ValueError(f'Empty longitude slice for bounds {lon_bounds}')
    return da


def _normalize_coords_and_slice(
    ds: xr.Dataset,
    var_name_in_ds: str,
    canon_var: str,
    req_times: pd.DatetimeIndex,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    lon_convention: Literal['-180_180', '0_360'],
    lat_ascending: bool,
) -> xr.DataArray:
    da = ds[var_name_in_ds]
    # Drop scalar/aux coords like number, expver
    drop_coords = [c for c in da.coords if c not in da.dims]
    if drop_coords:
        da = da.reset_coords(drop_coords, drop=True)

    # Rename dims to canonical names
    rename_map = {}
    for d in da.dims:
        dl = d.lower()
        if dl in ('time', 'valid_time'):
            rename_map[d] = 'time'
        elif dl in ('level', 'pressure_level', 'isobaricinhpa'):
            rename_map[d] = 'level'
        elif dl in ('latitude', 'lat'):
            rename_map[d] = 'lat'
        elif dl in ('longitude', 'lon'):
            rename_map[d] = 'lon'
    if rename_map:
        da = da.rename(rename_map)

    if 'time' in da.dims:
        tvals = pd.to_datetime(da['time'].values).tz_localize(None)
        da = da.assign_coords(time=tvals).sortby('time')
        avail_set = set(tvals)
        missing_t = [str(t) for t in req_times if t not in avail_set]
        if missing_t:
            raise MissingTimeError(f'Missing requested timestamps for {canon_var}: {missing_t[:5]}')
        da = da.sel(time=req_times.values)

    # Normalize vertical level units (Pa -> hPa) if 3D
    if 'level' in da.dims:
        lvls = da['level'].values.astype(np.float64)
        l_units = str(da['level'].attrs.get('units', '')).lower()
        if l_units == 'pa' or (len(lvls) > 0 and np.max(lvls) > 2000.0):
            lvls = lvls / 100.0
        da = da.assign_coords(level=lvls)

    da = _slice_spatial_coords(da, lat_bounds, lon_bounds, lon_convention, lat_ascending)

    # Unit normalization
    units = str(da.attrs.get('units', '')).strip().lower()
    if canon_var in ('sp', 'msl'):
        if 'hpa' in units or 'mb' in units or (units == '' and float(np.nanmedian(da.values)) < 5000.0):
            da = da * 100.0
        da.attrs['units'] = 'Pa'
    elif canon_var in ('t', 't2m', 'd2m', 'skt'):
        if 'c' in units and 'k' not in units:
            da = da + 273.15
        elif units == '' and float(np.nanmedian(da.values)) < 150.0:
            da = da + 273.15
        da.attrs['units'] = 'K'
    elif canon_var == 'z':
        # Distinguish geopotential (m^2/s^2, ~5e4 at 500 hPa) vs height (m, ~5000)
        is_height_units = units in (
            'm', 'meter', 'meters', 'metre', 'metres',
            'gpm', 'geopotential height', 'geopotential_height',
            'geopotential meter', 'geopotential meters',
        )
        is_geopotential_units = any(
            tok in units for tok in ('**2', '^2', 'm2/s2', 'm2 s-2', 'm^2/s^2', 'j kg', 'j/kg')
        )
        if is_height_units:
            da = da * G_STD
        elif not is_geopotential_units:
            has_upper_or_multi = True
            if 'level' in da.dims:
                lvls = da['level'].values.astype(np.float64)
                has_upper_or_multi = (len(lvls) > 1) or (len(lvls) > 0 and float(np.max(lvls)) <= 700.0)
            if has_upper_or_multi and float(np.nanmedian(da.values)) < 20000.0:
                da = da * G_STD
        da.attrs['units'] = 'm**2 s**-2'

    return da


def _find_land_mask_file(era5_root: Path) -> Path | None:
    for cand in (
        era5_root / 'era5.2002_2023.c71.p25' / 'land_mask.nc',
        era5_root / 'land_mask.nc',
    ):
        if cand.exists() and _is_valid_entry(cand):
            return cand
    return None


def _load_static_var(
    era5_root: Path,
    canon_var: str,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    lon_convention: Literal['-180_180', '0_360'],
    lat_ascending: bool,
) -> xr.DataArray | None:
    if canon_var == 'lsm':
        p = _find_land_mask_file(era5_root)
        if p is None:
            return None
        with xr.open_dataset(p) as ds:
            v_in = 'lsm' if 'lsm' in ds.data_vars else ('land_sea_mask' if 'land_sea_mask' in ds.data_vars else next(iter(ds.data_vars)))
            da = _normalize_coords_and_slice(
                ds, v_in, 'lsm', pd.DatetimeIndex([]), lat_bounds, lon_bounds, lon_convention, lat_ascending
            )
        da = da.clip(0.0, 1.0)
        da.attrs['units'] = '1'
        return da
    if canon_var == 'z_sfc':
        # Note: era5.2002_2023.c71.p25/const.nc channel 'orography' is min-max normalized to [0, 1]
        # without scale/offset metadata, so only load an explicit unnormalized geopotential_at_surface file if present.
        for cand in (
            era5_root / 'geopotential_at_surface.nc',
            era5_root / 'era5.2002_2023.c71.p25' / 'geopotential_at_surface.nc',
        ):
            if cand.exists() and _is_valid_entry(cand):
                with xr.open_dataset(cand) as ds:
                    v_in = 'geopotential_at_surface' if 'geopotential_at_surface' in ds.data_vars else next(iter(ds.data_vars))
                    da = _normalize_coords_and_slice(
                        ds, v_in, 'z', pd.DatetimeIndex([]), lat_bounds, lon_bounds, lon_convention, lat_ascending
                    )
                return da
        return None
    return None


def _load_from_zarr(
    era5_root: Path,
    req_vars: list[str],
    req_times: pd.DatetimeIndex,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    lon_convention: Literal['-180_180', '0_360'],
    lat_ascending: bool,
) -> dict[str, xr.DataArray]:
    zp = era5_root / 'era5.2002_2023.c71.p25'
    if not zp.exists():
        raise FileNotFoundError(f'Missing Zarr store: {zp}')
    ign_path = zp / 'ignore_dates.npy'
    if ign_path.exists():
        ign = {str(x)[:8] for x in np.load(ign_path, allow_pickle=True)}
        bad = [t.strftime('%Y-%m-%d') for t in req_times if t.strftime('%Y%m%d') in ign]
        if bad:
            raise MissingTimeError(f'Requested timestamps fall in Zarr ignore_dates: {bad}')

    mean_path = zp / 'mean.nc'
    std_path = zp / 'std.nc'
    if not mean_path.exists() or not std_path.exists():
        raise FileNotFoundError(f'Missing Zarr normalization stats (mean.nc / std.nc) in {zp}')

    g = zarr.open(str(zp), mode='r')
    channels = [str(x) for x in g['channel'][:]]
    ch_idx = {c: i for i, c in enumerate(channels)}

    with xr.open_dataset(mean_path) as m_ds, xr.open_dataset(std_path) as s_ds:
        m_var = 'mean' if 'mean' in m_ds.data_vars else next(iter(m_ds.data_vars))
        s_var = 'std' if 'std' in s_ds.data_vars else next(iter(s_ds.data_vars))
        if 'channel' in m_ds.coords:
            m_ch = [str(x) for x in m_ds['channel'].values]
            mean_by_ch = dict(zip(m_ch, np.asarray(m_ds[m_var].values, dtype=np.float32)))
        else:
            mean_by_ch = dict(zip(channels, np.asarray(m_ds[m_var].values, dtype=np.float32)))
        if 'channel' in s_ds.coords:
            s_ch = [str(x) for x in s_ds['channel'].values]
            std_by_ch = dict(zip(s_ch, np.asarray(s_ds[s_var].values, dtype=np.float32)))
        else:
            std_by_ch = dict(zip(channels, np.asarray(s_ds[s_var].values, dtype=np.float32)))

    t_raw = g['time'][:]
    t_avail = pd.Timestamp('2002-01-01 00:00:00') + pd.to_timedelta(t_raw, unit='h')
    t_map = {t: i for i, t in enumerate(t_avail)}
    t_indices = []
    for t in req_times:
        if t not in t_map:
            raise MissingTimeError(f'Timestamp {t} absent from Zarr store')
        t_indices.append(t_map[t])

    lat_arr = g['lat'][:].astype(np.float64)
    lon_arr = g['lon'][:].astype(np.float64)
    z_lvls = [50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0, 700.0, 850.0, 925.0, 1000.0]

    zarr_sfc_map = {'t2m': 't2m', 'u10': 'u10m', 'v10': 'v10m', 'msl': 'msl', 'tp': 'tp'}
    out: dict[str, xr.DataArray] = {}
    data_arr = g['data']
    for cv in req_vars:
        if cv in UPPER_VARS:
            c_names = [f'{cv}{int(lv)}' for lv in z_lvls]
            c_indices = [ch_idx[cn] for cn in c_names]
            # Denormalize in float32 (never float16) using channel mean.nc and std.nc
            block = np.asarray(data_arr.get_orthogonal_selection((t_indices, c_indices, slice(None), slice(None))), dtype=np.float32)
            std_vec = np.array([std_by_ch[cn] for cn in c_names], dtype=np.float32)[None, :, None, None]
            mean_vec = np.array([mean_by_ch[cn] for cn in c_names], dtype=np.float32)[None, :, None, None]
            block = block * std_vec + mean_vec
            if cv == 'q':
                # c71 stores specific humidity in g/kg; convert to canonical kg/kg
                block = block / np.float32(1000.0)
            da = xr.DataArray(
                block,
                dims=('time', 'level', 'lat', 'lon'),
                coords={'time': req_times.values, 'level': z_lvls, 'lat': lat_arr, 'lon': lon_arr},
                name=cv,
                attrs={'units': {'u': 'm s**-1', 'v': 'm s**-1', 't': 'K', 'q': 'kg kg**-1', 'z': 'm**2 s**-2'}[cv]},
            )
        elif cv in STATIC_VARS:
            static_da = _load_static_var(era5_root, cv, lat_bounds, lon_bounds, lon_convention, lat_ascending)
            if static_da is None:
                raise KeyError(f'Static variable {cv!r} not available in mounted ERA5 root {era5_root}')
            out[cv] = static_da
            continue
        else:
            if cv not in zarr_sfc_map or zarr_sfc_map[cv] not in ch_idx:
                raise KeyError(f'Variable {cv!r} not available in era5.2002_2023.c71.p25 Zarr')
            cn = zarr_sfc_map[cv]
            ci = ch_idx[cn]
            block = np.asarray(data_arr.get_orthogonal_selection((t_indices, [ci], slice(None), slice(None))), dtype=np.float32)[:, 0, :, :]
            block = block * np.float32(std_by_ch[cn]) + np.float32(mean_by_ch[cn])
            attrs = {'units': {'t2m': 'K', 'u10': 'm s**-1', 'v10': 'm s**-1', 'msl': 'Pa', 'tp': 'm'}[cv]}
            if cv == 'tp':
                # c71 tp is log1p(6h_accum_tp_mm) with mean=0, std=1; invert to 6h accum meters
                block = np.expm1(block) / np.float32(1000.0)
                attrs['accumulation_period'] = '6h'
            da = xr.DataArray(
                block,
                dims=('time', 'lat', 'lon'),
                coords={'time': req_times.values, 'lat': lat_arr, 'lon': lon_arr},
                name=cv,
                attrs=attrs,
            )
        ds_tmp = xr.Dataset({cv: da})
        out[cv] = _normalize_coords_and_slice(ds_tmp, cv, cv, req_times, lat_bounds, lon_bounds, lon_convention, lat_ascending)
    return out


def _interp_levels_lnp(da: xr.DataArray, target_levels: np.ndarray) -> xr.DataArray:
    p_src = da['level'].values.astype(np.float64)
    order = np.argsort(p_src)
    da_sorted = da.isel(level=order)
    x_src = np.log(p_src[order])
    x_dst = np.log(target_levels)
    vals = da_sorted.values.astype(np.float64)
    # axis=1 is level (time, level, lat, lon)
    T, L, Y, X = vals.shape
    flat = vals.transpose(1, 0, 2, 3).reshape(L, -1)
    out_flat = np.empty((len(target_levels), flat.shape[1]), dtype=np.float64)
    for i, xd in enumerate(x_dst):
        if xd < x_src[0] or xd > x_src[-1]:
            raise ValueError(f'Cannot extrapolate level {target_levels[i]} hPa outside [{p_src[order][0]}, {p_src[order][-1]}] hPa')
        idx = int(np.clip(np.searchsorted(x_src, xd) - 1, 0, L - 2))
        w = (xd - x_src[idx]) / (x_src[idx + 1] - x_src[idx])
        out_flat[i] = (1.0 - w) * flat[idx] + w * flat[idx + 1]
    res = out_flat.reshape(len(target_levels), T, Y, X).transpose(1, 0, 2, 3)
    return xr.DataArray(
        res,
        dims=da.dims,
        coords={'time': da['time'], 'level': target_levels, 'lat': da['lat'], 'lon': da['lon']},
        attrs=da.attrs,
        name=da.name,
    )


def _fetch_era5_region_legacy(
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    start_time: str | dt.datetime | dt.date | pd.Timestamp | np.datetime64,
    end_time: str | dt.datetime | dt.date | pd.Timestamp | np.datetime64,
    *,
    levels_hpa: Sequence[int | float] | None = None,
    variables: Sequence[str] | None = None,
    time_step_hours: int = 6,
    source: Literal['auto', 'netcdf', 'zarr', 'gdex'] = 'auto',
    era5_root: str | Path = DEFAULT_ERA5_ROOT,
    gdex_root: str | Path = DEFAULT_GDEX_ROOT,
    lon_convention: Literal['-180_180', '0_360'] = '-180_180',
    lat_ascending: bool = True,
    level_ascending: bool = False,
    strict_levels: bool = False,
    interpolate_levels: bool = False,
    geopotential_as_height: bool = False,
    dtype: str | np.dtype = 'float32',
) -> xr.Dataset:
    lat_lo, lat_hi = float(lat_bounds[0]), float(lat_bounds[1])
    lon_lo, lon_hi = float(lon_bounds[0]), float(lon_bounds[1])
    if not (np.isfinite(lat_lo) and np.isfinite(lat_hi)) or lat_lo >= lat_hi or lat_lo < -90.0 or lat_hi > 90.0:
        raise ValueError(f'Invalid lat_bounds={lat_bounds}; expected -90 <= lat_min < lat_max <= 90')
    if not (np.isfinite(lon_lo) and np.isfinite(lon_hi)) or lon_lo < -180.0 or lon_lo > 360.0 or lon_hi < -180.0 or lon_hi > 360.0:
        raise ValueError(f'Invalid lon_bounds={lon_bounds}; expected values in [-180, 360]')
    if time_step_hours <= 0:
        raise ValueError(f'time_step_hours must be > 0, got {time_step_hours}')

    t0 = _to_ts(start_time)
    t1 = _to_ts(end_time)
    if t0 > t1:
        raise ValueError(f'start_time ({t0}) must be <= end_time ({t1})')
    req_times = pd.date_range(t0, t1, freq=f'{int(time_step_hours)}h')
    if len(req_times) == 0:
        raise ValueError('Empty time range')

    if variables is None:
        req_vars = list(DEFAULT_VARS)
    else:
        req_vars = []
        for v in variables:
            if v not in VAR_ALIASES:
                raise KeyError(f'Unknown ERA5 variable: {v!r}')
            cv = VAR_ALIASES[v]
            if cv not in req_vars:
                req_vars.append(cv)

    era5_p = Path(era5_root)
    gdex_p = Path(gdex_root)
    if source in ('auto', 'netcdf', 'zarr') and not era5_p.exists():
        raise FileNotFoundError(f'ERA5 mount path not found: {era5_p}')
    if source == 'gdex' and not gdex_p.exists():
        raise FileNotFoundError(f'GDEX mount path not found: {gdex_p}')

    # Determine backend (exclude 'tp' from auto-Zarr since c71 tp is 6h log1p(mm) vs 1h m in usb-5)
    zarr_capable_vars = set(UPPER_VARS) | {'t2m', 'u10', 'v10', 'msl'}
    zarr_eligible = (
        era5_p.joinpath('era5.2002_2023.c71.p25').exists()
        and req_times[0].year >= 2002
        and req_times[-1].year <= 2023
        and time_step_hours % 6 == 0
        and all((v in zarr_capable_vars or (v == 'lsm' and _find_land_mask_file(era5_p) is not None)) for v in req_vars)
    )
    if zarr_eligible and (era5_p / 'era5.2002_2023.c71.p25' / 'ignore_dates.npy').exists():
        ign = {str(x)[:8] for x in np.load(era5_p / 'era5.2002_2023.c71.p25' / 'ignore_dates.npy', allow_pickle=True)}
        if any(t.strftime('%Y%m%d') in ign for t in req_times):
            zarr_eligible = False

    used_source = source
    arrays: dict[str, xr.DataArray] = {}
    if source == 'zarr' or (source == 'auto' and zarr_eligible):
        used_source = 'zarr'
        arrays = _load_from_zarr(era5_p, req_vars, req_times, (lat_lo, lat_hi), (lon_lo, lon_hi), lon_convention, lat_ascending)
    else:
        ym_groups: dict[tuple[int, int], pd.DatetimeIndex] = {}
        for t in req_times:
            ym_groups.setdefault((t.year, t.month), []).append(t)  # type: ignore[arg-type]
        ym_groups = {k: pd.DatetimeIndex(v) for k, v in ym_groups.items()}

        if source == 'gdex':
            used_source = 'gdex'
        else:
            used_source = 'netcdf'

        for cv in req_vars:
            if source == 'gdex' and cv not in GDEX_PATTERNS:
                raise KeyError(f'Variable {cv!r} is surface-only in GDEX; not present in gdex-d633000')
            if cv in STATIC_VARS:
                static_da = _load_static_var(era5_p, cv, (lat_lo, lat_hi), (lon_lo, lon_hi), lon_convention, lat_ascending)
                if static_da is None:
                    raise KeyError(f'Static variable {cv!r} not found in mounted ERA5 root {era5_p}')
                arrays[cv] = static_da
                continue

            monthly_parts = []
            for (yr, mo), sub_times in sorted(ym_groups.items()):
                if cv in UPPER_VARS:
                    nc_path = _find_pl_file(era5_p, cv, yr, mo)
                    with xr.open_dataset(nc_path) as ds:
                        v_in = cv if cv in ds.data_vars else list(ds.data_vars)[0]
                        part = _normalize_coords_and_slice(ds, v_in, cv, sub_times, (lat_lo, lat_hi), (lon_lo, lon_hi), lon_convention, lat_ascending)
                else:
                    nc_path = None
                    v_in = None
                    if source != 'gdex':
                        nc_path = _find_usb5_file(era5_p, cv, yr, mo)
                        if nc_path is not None:
                            v_in = cv
                    if nc_path is None:
                        if not gdex_p.exists():
                            raise FileNotFoundError(f'GDEX root missing ({gdex_p}) needed for surface variable {cv!r}')
                        nc_path = _find_gdex_file(gdex_p, cv, yr, mo)
                        if nc_path is not None:
                            v_in = GDEX_PATTERNS[cv][1]
                    if nc_path is None or v_in is None:
                        raise KeyError(f'Surface variable {cv!r} not found in usb-5 or gdex for {yr:04d}-{mo:02d}')
                    with xr.open_dataset(nc_path) as ds:
                        if v_in not in ds.data_vars:
                            v_in = [k for k in ds.data_vars if k != 'utc_date'][0]
                        part = _normalize_coords_and_slice(ds, v_in, cv, sub_times, (lat_lo, lat_hi), (lon_lo, lon_hi), lon_convention, lat_ascending)
                monthly_parts.append(part)
            arrays[cv] = xr.concat(monthly_parts, dim='time') if len(monthly_parts) > 1 else monthly_parts[0]

    # Handle pressure level filtering / ordering / optional interpolation
    for cv, da in list(arrays.items()):
        if 'level' in da.dims:
            avail_lvls = da['level'].values.astype(np.float64)
            if levels_hpa is not None:
                req_lvls = np.array([float(x) for x in levels_hpa], dtype=np.float64)
                missing = [float(x) for x in req_lvls if not np.any(np.isclose(avail_lvls, x))]
                if missing:
                    if strict_levels:
                        raise ValueError(f'Requested pressure levels {missing} unavailable in mounted levels {sorted(avail_lvls.tolist())}')
                    if interpolate_levels:
                        da = _interp_levels_lnp(da, req_lvls)
                    else:
                        warnings.warn(f'Requested levels {missing} absent in mounted data; returning available intersection only.', stacklevel=2)
                        keep = [lv for lv in req_lvls if np.any(np.isclose(avail_lvls, lv))]
                        if not keep:
                            raise ValueError(f'No requested levels {req_lvls.tolist()} match available {avail_lvls.tolist()}')
                        da = da.sel(level=keep)
                else:
                    da = da.sel(level=req_lvls)
            da = da.sortby('level', ascending=level_ascending)
        if cv == 'z' and geopotential_as_height:
            da = da / G_STD
            da.attrs['units'] = 'm'
        da = da.astype(dtype)
        vals = da.values
        if cv != 'sst' and not np.all(np.isfinite(vals)):
            raise ValueError(f'Non-finite values detected in variable {cv!r}')
        arrays[cv] = da

    ds_out = xr.Dataset(arrays)
    ds_out.attrs['source_backend'] = used_source
    ds_out.attrs['era5_root'] = str(era5_p)
    ds_out.attrs['gdex_root'] = str(gdex_p)
    ds_out.attrs['geopotential_as_height'] = int(geopotential_as_height)
    return ds_out


def fetch_era5_region_jaxwrf(
    start_time: str | dt.datetime | dt.date | pd.Timestamp | np.datetime64,
    end_time: str | dt.datetime | dt.date | pd.Timestamp | np.datetime64,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
    cache_path: str | Path | None = None,
    *,
    variables_3d: tuple[str, ...] = DEFAULT_3D_VARS,
    variables_2d: tuple[str, ...] = DEFAULT_2D_VARS,
    store_url: str = ARCO_ERA5_URL,
    era5_root: str | Path = DEFAULT_ERA5_ROOT,
    gdex_root: str | Path = DEFAULT_GDEX_ROOT,
    time_step_hours: int = 6,
    source: Literal['auto', 'netcdf', 'zarr', 'gdex'] = 'auto',
    levels_hpa: Sequence[int | float] | None = None,
    strict_levels: bool = False,
    interpolate_levels: bool = False,
    fallback_skin_to_t2m: bool = False,
    strict_2d: bool = False,
) -> xr.Dataset:
    """Fetch a mounted QZ ERA5 region with exact ``wrf_jax.data.arco_era5.fetch_era5_region`` parity.

    Returns an in-memory ``xarray.Dataset`` with:
      - ``time`` (``datetime64[ns]``),
      - ``level`` strictly descending in hPa (``1000 -> 50`` hPa),
      - ``latitude`` strictly ascending (South-to-North),
      - ``longitude`` normalized to ``[0, 360)``,
      - ``float32`` SI long-named data variables.

    Note on ``DEFAULT_2D_VARS`` vs QZ mounted files:
      - ``land_sea_mask`` is loaded from ``era5.2002_2023.c71.p25/land_mask.nc``.
      - ``surface_pressure``, ``2m_temperature``, ``10m_u_component_of_wind``, and
        ``10m_v_component_of_wind`` are loaded from ``usb-5`` / ``gdex-d633000`` / ``c71``.
      - ``skin_temperature`` (``skt``) is absent from mounted ``usb-5`` / ``gdex-d633000`` / ``c71``
        and ``geopotential_at_surface`` in SI ``m**2/s**2`` is absent (``const.nc`` ``orography`` is
        normalized to ``[0, 1]`` without scale metadata). When ``variables_2d == DEFAULT_2D_VARS``
        and ``strict_2d=False``, unavailable optional 2D variables are omitted (matching
        ``arco_era5.py`` + ``wrf_case_builder.py`` fallbacks). Pass ``fallback_skin_to_t2m=True``
        to map ``2m_temperature`` to ``skin_temperature`` explicitly, or pass custom
        ``variables_2d`` / ``strict_2d=True`` to raise ``KeyError`` transparently.
    """
    lat_lo, lat_hi = float(lat_bounds[0]), float(lat_bounds[1])
    if not (np.isfinite(lat_lo) and np.isfinite(lat_hi)) or lat_lo >= lat_hi or lat_lo < -90.0 or lat_hi > 90.0:
        raise ValueError(f'Invalid lat_bounds={lat_bounds}; expected -90 <= lat_min < lat_max <= 90')
    lon_raw0, lon_raw1 = float(lon_bounds[0]), float(lon_bounds[1])
    if not (np.isfinite(lon_raw0) and np.isfinite(lon_raw1)):
        raise ValueError(f'Invalid lon_bounds={lon_bounds}; expected finite bounds')

    lon_min = _normalize_lon(lon_raw0, allow_360=False)
    lon_max = _normalize_lon(lon_raw1, allow_360=(lon_raw1 == 360.0))

    resolved_cache = _resolve_cache_path(
        cache_path, start_time, end_time, lat_lo, lat_hi, lon_min, lon_max
    )
    if resolved_cache is not None and resolved_cache.exists():
        with xr.open_dataset(resolved_cache, engine='netcdf4') as cached:
            ds_cached = cached.load()
        return _ensure_canonical_jaxwrf_orientation(ds_cached)

    # Validate requested 3D & 2D variable names up front
    req_3d_pairs: list[tuple[str, str]] = []
    for name in variables_3d:
        if name not in VAR_ALIASES:
            raise KeyError(f'Required 3D ERA5 variable unknown: {name!r}')
        cv = VAR_ALIASES[name]
        if cv not in UPPER_VARS:
            raise KeyError(f'Required 3D ERA5 variable {name!r} is not an upper-air variable')
        req_3d_pairs.append((name, cv))

    req_2d_pairs: list[tuple[str, str]] = []
    for name in variables_2d:
        if name not in VAR_ALIASES:
            raise KeyError(f'Unknown 2D ERA5 variable: {name!r}')
        req_2d_pairs.append((name, VAR_ALIASES[name]))

    era5_p = Path(era5_root)
    gdex_p = Path(gdex_root)
    if source in ('auto', 'netcdf', 'zarr') and not era5_p.exists():
        raise FileNotFoundError(f'ERA5 mount path not found: {era5_p}')
    if source == 'gdex' and not gdex_p.exists():
        raise FileNotFoundError(f'GDEX mount path not found: {gdex_p}')

    t0 = _to_ts(start_time)
    t1 = _to_ts(end_time)
    if t0 > t1:
        raise ValueError(f'start_time ({t0}) must be <= end_time ({t1})')
    req_times = pd.date_range(t0, t1, freq=f'{int(time_step_hours)}h')
    if len(req_times) == 0:
        raise ValueError(f'No ERA5 time steps found in [{start_time}, {end_time}]')

    # Determine which optional 2D vars exist on mounted disk
    is_custom_2d = tuple(variables_2d) != DEFAULT_2D_VARS
    require_all_2d = bool(strict_2d or is_custom_2d)

    canon_to_load: list[str] = [cv for _, cv in req_3d_pairs]
    load_targets: list[tuple[str, str]] = list(req_3d_pairs)
    omitted_2d: list[str] = []
    need_skin_from_t2m = False

    ym_first = (int(req_times[0].year), int(req_times[0].month))
    for out_name, cv in req_2d_pairs:
        if cv in STATIC_VARS:
            if cv == 'lsm' and _find_land_mask_file(era5_p) is not None and source != 'gdex':
                if cv not in canon_to_load:
                    canon_to_load.append(cv)
                load_targets.append((out_name, cv))
            elif cv == 'z_sfc' and any(
                (era5_p / rel).exists()
                for rel in ('geopotential_at_surface.nc', 'era5.2002_2023.c71.p25/geopotential_at_surface.nc')
            ) and source != 'gdex':
                if cv not in canon_to_load:
                    canon_to_load.append(cv)
                load_targets.append((out_name, cv))
            else:
                if require_all_2d:
                    raise KeyError(
                        f'2D variable {out_name!r} ({cv}) is unavailable on mounted QZ stores at {era5_p} '
                        '(const.nc orography is normalized [0, 1] without SI scale metadata).'
                    )
                omitted_2d.append(out_name)
        elif cv == 'skt':
            has_skt = source != 'gdex' and _find_usb5_file(era5_p, 'skt', ym_first[0], ym_first[1]) is not None
            if has_skt:
                if cv not in canon_to_load:
                    canon_to_load.append(cv)
                load_targets.append((out_name, cv))
            elif fallback_skin_to_t2m:
                need_skin_from_t2m = True
                if 't2m' not in canon_to_load:
                    canon_to_load.append('t2m')
            elif require_all_2d:
                raise KeyError(
                    f'2D variable {out_name!r} (skt) is absent from mounted QZ usb-5/gdex/c71 stores; '
                    'pass fallback_skin_to_t2m=True to map 2m_temperature to skin_temperature explicitly.'
                )
            else:
                omitted_2d.append(out_name)
        else:
            if cv not in canon_to_load:
                canon_to_load.append(cv)
            load_targets.append((out_name, cv))

    # Preserve global bounds vs [0, 360) bounds when calling legacy loader
    is_global_span = abs(lon_raw1 - lon_raw0) >= 359.0
    legacy_lon_bounds = (-180.0, 180.0) if is_global_span else (lon_min, lon_max)
    ds_raw = _fetch_era5_region_legacy(
        lat_bounds=(lat_lo, lat_hi),
        lon_bounds=legacy_lon_bounds,
        start_time=start_time,
        end_time=end_time,
        levels_hpa=levels_hpa,
        variables=canon_to_load,
        time_step_hours=time_step_hours,
        source=source,
        era5_root=era5_p,
        gdex_root=gdex_p,
        lon_convention='0_360',
        lat_ascending=True,
        level_ascending=False,
        strict_levels=strict_levels,
        interpolate_levels=interpolate_levels,
        geopotential_as_height=False,
        dtype='float32',
    )

    out_vars: dict[str, xr.DataArray] = {}
    for out_name, cv in load_targets:
        da = ds_raw[cv].rename({'lat': 'latitude', 'lon': 'longitude'})
        # Ensure longitude values strictly lie in [0, 360) (e.g. Prime-Meridian wrap)
        lon_mod = np.mod(da['longitude'].values.astype(np.float64), 360.0)
        da = da.assign_coords(longitude=lon_mod)
        if np.issubdtype(da.dtype, np.floating):
            da = da.astype(np.float32)
        out_vars[out_name] = da

    if need_skin_from_t2m:
        skt_da = ds_raw['t2m'].rename({'lat': 'latitude', 'lon': 'longitude'})
        lon_mod = np.mod(skt_da['longitude'].values.astype(np.float64), 360.0)
        skt_da = skt_da.assign_coords(longitude=lon_mod).astype(np.float32)
        skt_da.attrs = dict(skt_da.attrs)
        skt_da.attrs['fallback_from'] = '2m_temperature'
        out_vars['skin_temperature'] = skt_da

    ds = xr.Dataset(out_vars)
    ds = _ensure_canonical_jaxwrf_orientation(ds)

    if 'time' in ds.coords:
        ds = ds.assign_coords(time=ds['time'].values.astype('datetime64[ns]'))

    if 'level' in ds.coords and ds.sizes.get('level', 0) > 1:
        lev = np.asarray(ds['level'].values, dtype=np.float64)
        if not (lev[0] > lev[-1]):
            raise RuntimeError(f'Expected bottom-to-top level ordering, got {lev[0]} -> {lev[-1]}')
    if 'latitude' in ds.coords and ds.sizes.get('latitude', 0) > 1:
        lat = np.asarray(ds['latitude'].values, dtype=np.float64)
        if not (lat[0] < lat[-1]):
            raise RuntimeError(f'Expected South-to-North latitude ordering, got {lat[0]} -> {lat[-1]}')
    if 'longitude' in ds.coords and ds.sizes.get('longitude', 0) > 0:
        lons = np.asarray(ds['longitude'].values, dtype=np.float64)
        if not np.all((lons >= 0.0) & (lons < 360.0)):
            raise RuntimeError(f'Expected longitude in [0, 360), got [{lons.min()}, {lons.max()}]')

    for temp_key in ('temperature', 't'):
        if temp_key in ds.data_vars and np.all(np.isnan(ds[temp_key].values)):
            raise ValueError(f'ERA5 slice for [{start_time}, {end_time}] returned all-NaN {temp_key} values.')

    ds.attrs['source_backend'] = str(ds_raw.attrs.get('source_backend', source))
    ds.attrs['era5_root'] = str(era5_p)
    ds.attrs['gdex_root'] = str(gdex_p)
    ds.attrs['store_url'] = str(store_url)
    if omitted_2d:
        ds.attrs['omitted_2d_vars'] = ','.join(omitted_2d)

    if resolved_cache is not None:
        resolved_cache.parent.mkdir(parents=True, exist_ok=True)
        encoding = {v: {'zlib': True, 'complevel': 2} for v in ds.data_vars}
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=resolved_cache.parent,
                prefix=f'.{resolved_cache.stem}_',
                suffix='.tmp.nc',
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
            ds.to_netcdf(tmp_path, engine='netcdf4', encoding=encoding)
            os.replace(tmp_path, resolved_cache)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return ds


def fetch_era5_region(*args: Any, **kwargs: Any) -> xr.Dataset:
    """Polymorphic ERA5 loader supporting both QZ legacy and ``jax_wrf`` signatures.

    Dispatch rules:
      1. Positional ``jax_wrf`` signature:
         ``fetch_era5_region(start_time, end_time, lat_bounds, lon_bounds, cache_path=None, ...)``
         when ``args[0]`` is ``str | datetime | date | np.datetime64 | pd.Timestamp``.
      2. Keyword-only ``jax_wrf`` signature:
         when no positional args are passed and any of ``cache_path``, ``variables_3d``,
         ``variables_2d``, ``store_url``, ``fallback_skin_to_t2m``, ``strict_2d`` is in kwargs.
      3. Legacy QZ signature (100% backwards compatible):
         ``fetch_era5_region(lat_bounds, lon_bounds, start_time, end_time, *, ...)``.
    """
    use_jaxwrf = False
    if args:
        if isinstance(args[0], (str, dt.datetime, dt.date, np.datetime64, pd.Timestamp)):
            use_jaxwrf = True
    elif any(k in kwargs for k in _JAXWRF_KWARGS):
        use_jaxwrf = True

    if use_jaxwrf:
        return fetch_era5_region_jaxwrf(*args, **kwargs)
    return _fetch_era5_region_legacy(*args, **kwargs)


__all__ = [
    'ARCO_ERA5_URL',
    'DEFAULT_3D_VARS',
    'DEFAULT_2D_VARS',
    'DEFAULT_ERA5_ROOT',
    'DEFAULT_GDEX_ROOT',
    'MissingTimeError',
    'fetch_era5_region',
    'fetch_era5_region_jaxwrf',
]
