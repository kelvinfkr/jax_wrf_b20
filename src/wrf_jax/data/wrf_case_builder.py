"""Zero-WPS hydrostatic ERA5 -> WRF-JAX case builder (wrfinput_d01, wrfbdy_d01, namelist.input)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from netCDF4 import Dataset
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import xarray as xr

# Exact WRF dynamical core constants (matching module_big_step_utilities_em & runtime.py)
R_D = 287.0
R_V = 461.6
CP = 3.5 * R_D  # 1004.5 J/(kg K), exact R_D/CP = 2/7
CPOVCV = 1.4
G = 9.81
P00 = 100000.0
T0 = 300.0
T00 = 290.0
TLP = 50.0
OMEGA = 7.2921159e-5
R_EARTH = 6370000.0


def build_synthetic_era5_dataset(
    *,
    n_times: int | None = None,
    dt_hours: int = 1,
    start_time: str = "2024-05-06T00:00:00",
    end_time: str | None = None,
    lat_bounds: tuple[float, float] = (32.0, 40.0),
    lon_bounds: tuple[float, float] = (258.0, 266.0),
    n_lat: int = 17,
    n_lon: int = 17,
    levels_hpa: tuple[float, ...] = (
        1000.0, 975.0, 950.0, 925.0, 900.0, 850.0, 800.0, 750.0, 700.0,
        650.0, 600.0, 550.0, 500.0, 450.0, 400.0, 350.0, 300.0, 250.0,
        200.0, 150.0, 100.0, 70.0, 50.0, 30.0, 20.0, 10.0,
    ),
) -> xr.Dataset:
    """Build a deterministic, hydrostatically balanced synthetic ERA5-like dataset.

    Matches the exact ARCO-ERA5 schema, variable names, SI units, and canonical
    orientation (``level`` descending 1000 -> 10 hPa, ``latitude`` ascending S -> N,
    ``longitude`` in ``[0, 360)``) for offline unit tests and CI without network access.
    """
    dt_h = int(dt_hours)
    if dt_h < 1:
        raise ValueError(f"dt_hours must be >= 1, got {dt_hours}")

    lat_min, lat_max = sorted((float(lat_bounds[0]), float(lat_bounds[1])))
    lon_min = float(lon_bounds[0]) % 360.0
    lon_max = float(lon_bounds[1]) % 360.0
    if lon_max <= lon_min:
        lon_max = lon_min + 8.0

    t0 = np.datetime64(start_time, "ns")
    if end_time is not None:
        t_end = np.datetime64(end_time, "ns")
        if t_end < t0:
            raise ValueError(
                f"end_time ({end_time}) must be >= start_time ({start_time})"
            )
        step_ns = np.timedelta64(dt_h, "h").astype("timedelta64[ns]")
        computed_n = 1 + int((t_end - t0) // step_ns)
        if n_times is not None and int(n_times) != computed_n:
            raise ValueError(
                f"Conflicting n_times={n_times} and end_time={end_time} "
                f"(expected n_times={computed_n} for start_time={start_time}, dt_hours={dt_h})"
            )
        eff_n_times = computed_n
    else:
        eff_n_times = 3 if n_times is None else int(n_times)
        if eff_n_times < 1:
            raise ValueError(f"n_times must be >= 1, got {n_times}")

    times = np.array(
        [t0 + np.timedelta64(int(i * dt_h), "h") for i in range(eff_n_times)],
        dtype="datetime64[ns]",
    )
    levels = np.array(sorted((float(p) for p in levels_hpa), reverse=True), dtype=np.float32)
    lats = np.linspace(lat_min, lat_max, n_lat, dtype=np.float32)
    lons = np.linspace(lon_min, lon_max, n_lon, dtype=np.float32)

    lat_c = 0.5 * (lat_min + lat_max)
    lon_c = 0.5 * (lon_min + lon_max)
    lat_span = max(lat_max - lat_min, 1.0)
    lon_span = max(lon_max - lon_min, 1.0)

    lon2d, lat2d = np.meshgrid(lons.astype(np.float64), lats.astype(np.float64))
    y_norm = (lat2d - lat_c) / (0.5 * lat_span)
    x_norm = (lon2d - lon_c) / (0.5 * lon_span)

    # Gentle localized hill (250 m peak) away from boundaries
    hgt = 250.0 * np.exp(-3.0 * (x_norm**2 + y_norm**2))
    z_sfc = G * hgt

    p_pa = levels.astype(np.float64) * 100.0
    n_lev = levels.size

    temp = np.zeros((eff_n_times, n_lev, n_lat, n_lon), dtype=np.float64)
    u_wind = np.zeros((eff_n_times, n_lev, n_lat, n_lon), dtype=np.float64)
    v_wind = np.zeros((eff_n_times, n_lev, n_lat, n_lon), dtype=np.float64)
    q_spec = np.zeros((eff_n_times, n_lev, n_lat, n_lon), dtype=np.float64)
    geopot = np.zeros((eff_n_times, n_lev, n_lat, n_lon), dtype=np.float64)
    p_sfc = np.zeros((eff_n_times, n_lat, n_lon), dtype=np.float64)
    t_sfc = np.zeros((eff_n_times, n_lat, n_lon), dtype=np.float64)
    u10 = np.zeros((eff_n_times, n_lat, n_lon), dtype=np.float64)
    v10 = np.zeros((eff_n_times, n_lat, n_lon), dtype=np.float64)

    lapse_exp = R_D * 0.0065 / G
    p_ratio = (p_pa / P00)[:, None, None]
    # Jet vertical profile peaking around 250 hPa
    jet_prof = np.exp(-0.5 * ((np.log(p_pa / 25000.0)) / 0.65) ** 2)[:, None, None]

    for ti in range(eff_n_times):
        phase = 0.25 * ti
        # Surface pressure with gentle synoptic wave
        ps = 101325.0 * np.exp(-hgt / 8400.0) + 250.0 * np.sin(np.pi * x_norm + phase) * np.cos(0.5 * np.pi * y_norm)
        p_sfc[ti] = ps

        # Surface temperature with gentle meridional baroclinic gradient (-6 K S->N)
        ts = 294.0 - 3.0 * y_norm - 0.0065 * hgt + 0.5 * np.cos(np.pi * x_norm + phase)
        t_sfc[ti] = ts

        # 3D Temperature with isothermal stratosphere floor (215 K)
        t3d = np.maximum(215.0, ts[None, :, :] * (p_ratio**lapse_exp))
        temp[ti] = t3d

        # Westerly jet (~22 m/s peak at 250 hPa, ~4 m/s near surface) + weak meridional wave
        u3d = 4.0 + 18.0 * jet_prof * (1.0 - 0.25 * y_norm[None, :, :] ** 2)
        v3d = 3.0 * (0.4 + 0.6 * jet_prof) * np.cos(np.pi * x_norm[None, :, :] + phase)
        u_wind[ti] = u3d
        v_wind[ti] = v3d
        u10[ti] = u3d[0]
        v10[ti] = v3d[0]

        # Specific humidity decaying smoothly with altitude
        q3d = np.clip(0.010 * (p_ratio**2.5) * (1.0 - 0.2 * y_norm[None, :, :]), 1e-6, 0.02)
        q_spec[ti] = q3d

        # Hydrostatic geopotential on pressure levels
        tv3d = t3d * (1.0 + 0.608 * q3d)
        phi = np.zeros_like(t3d)
        phi[0] = z_sfc + R_D * tv3d[0] * np.log(np.maximum(ps, p_pa[0]) / p_pa[0])
        for k in range(1, n_lev):
            tv_bar = 0.5 * (tv3d[k - 1] + tv3d[k])
            phi[k] = phi[k - 1] + R_D * tv_bar * np.log(p_pa[k - 1] / p_pa[k])
        geopot[ti] = phi

    lsm = np.ones((n_lat, n_lon), dtype=np.float32)

    ds = xr.Dataset(
        data_vars={
            "temperature": (("time", "level", "latitude", "longitude"), temp.astype(np.float32)),
            "u_component_of_wind": (("time", "level", "latitude", "longitude"), u_wind.astype(np.float32)),
            "v_component_of_wind": (("time", "level", "latitude", "longitude"), v_wind.astype(np.float32)),
            "specific_humidity": (("time", "level", "latitude", "longitude"), q_spec.astype(np.float32)),
            "geopotential": (("time", "level", "latitude", "longitude"), geopot.astype(np.float32)),
            "surface_pressure": (("time", "latitude", "longitude"), p_sfc.astype(np.float32)),
            "skin_temperature": (("time", "latitude", "longitude"), t_sfc.astype(np.float32)),
            "2m_temperature": (("time", "latitude", "longitude"), t_sfc.astype(np.float32)),
            "10m_u_component_of_wind": (("time", "latitude", "longitude"), u10.astype(np.float32)),
            "10m_v_component_of_wind": (("time", "latitude", "longitude"), v10.astype(np.float32)),
            "geopotential_at_surface": (("latitude", "longitude"), z_sfc.astype(np.float32)),
            "land_sea_mask": (("latitude", "longitude"), lsm),
        },
        coords={
            "time": times,
            "level": levels,
            "latitude": lats,
            "longitude": lons,
        },
        attrs={"source": "synthetic_era5", "description": "Hydrostatically balanced offline test atmosphere"},
    )
    return ds


def _format_wrf_time(dt_obj: datetime) -> str:
    return dt_obj.strftime("%Y-%m-%d_%H:%M:%S")


def _to_datetime_list(time_coord: np.ndarray) -> list[datetime]:
    result: list[datetime] = []
    for val in np.asarray(time_coord).reshape(-1):
        # Convert numpy datetime64 to UTC python datetime
        sec = int(np.datetime64(val, "s").astype("int64"))
        result.append(datetime.fromtimestamp(sec, tz=timezone.utc).replace(tzinfo=None))
    return result


def _string_to_char_array(strings: list[str], str_len: int = 19) -> np.ndarray:
    arr = np.zeros((len(strings), str_len), dtype="S1")
    for idx, text in enumerate(strings):
        encoded = text.encode("ascii")[:str_len].ljust(str_len, b" ")
        arr[idx, :] = np.frombuffer(encoded, dtype="S1")
    return arr


def _mercator_grid(
    ny: int,
    nx: int,
    dx: float,
    cen_lat: float,
    cen_lon: float,
    lat_bounds: tuple[float, float],
    lon_bounds: tuple[float, float],
) -> dict[str, np.ndarray]:
    """Compute Mercator tangent-plane coordinates, map factors, and Coriolis terms."""
    cos_tl = np.cos(np.deg2rad(cen_lat))
    y0 = R_EARTH * cos_tl * np.log(np.tan(0.25 * np.pi + 0.5 * np.deg2rad(cen_lat)))

    def _xy_to_latlon(x_1d: np.ndarray, y_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xx, yy = np.meshgrid(x_1d, y_1d)
        lon_deg = cen_lon + np.rad2deg(xx / (R_EARTH * cos_tl))
        lat_deg = np.rad2deg(2.0 * np.arctan(np.exp((y0 + yy) / (R_EARTH * cos_tl))) - 0.5 * np.pi)
        return lat_deg, lon_deg

    # Mass points: nx x ny centered at 0
    xm = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * dx
    ym = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * dx
    # U-staggered: (nx+1) x ny
    xu = (np.arange(nx + 1, dtype=np.float64) - 0.5 * nx) * dx
    # V-staggered: nx x (ny+1)
    yv = (np.arange(ny + 1, dtype=np.float64) - 0.5 * ny) * dx

    xlat, xlong = _xy_to_latlon(xm, ym)
    xlat_u, _ = _xy_to_latlon(xu, ym)
    xlat_v, _ = _xy_to_latlon(xm, yv)

    # Clamp interpolation lookup coords within ERA5 domain so bilinear interpolation never yields NaN
    lat_lookup = np.clip(xlat, lat_bounds[0], lat_bounds[1])
    lon_lookup = np.clip(xlong, lon_bounds[0], lon_bounds[1])

    mapfac_m = cos_tl / np.cos(np.deg2rad(xlat))
    mapfac_u = cos_tl / np.cos(np.deg2rad(xlat_u))
    mapfac_v = cos_tl / np.cos(np.deg2rad(xlat_v))

    f_cor = 2.0 * OMEGA * np.sin(np.deg2rad(xlat))
    e_cor = 2.0 * OMEGA * np.cos(np.deg2rad(xlat))

    return {
        "xlat": xlat,
        "xlong": xlong,
        "lat_lookup": lat_lookup,
        "lon_lookup": lon_lookup,
        "mapfac_mx": mapfac_m,
        "mapfac_my": mapfac_m,
        "mapfac_ux": mapfac_u,
        "mapfac_uy": mapfac_u,
        "mapfac_vx": mapfac_v,
        "mapfac_vy": mapfac_v,
        "f": f_cor,
        "e": e_cor,
        "sinalpha": np.zeros((ny, nx), dtype=np.float64),
        "cosalpha": np.ones((ny, nx), dtype=np.float64),
    }


def _vertical_metrics(nz: int) -> dict[str, np.ndarray | float]:
    """Compute exact WRF pure-eta vertical coordinate arrays and extrapolation weights."""
    s = np.linspace(0.0, 1.0, nz + 1, dtype=np.float64)
    znw = (1.0 - s) ** 1.35
    znw[0] = 1.0
    znw[-1] = 0.0

    znu = 0.5 * (znw[:-1] + znw[1:])
    dnw = znw[1:] - znw[:-1]  # strictly negative
    rdnw = 1.0 / dnw

    dn = np.zeros(nz, dtype=np.float64)
    dn[1:] = 0.5 * (dnw[1:] + dnw[:-1])
    rdn = np.zeros(nz, dtype=np.float64)
    rdn[1:] = 1.0 / dn[1:]

    fnm = np.zeros(nz, dtype=np.float64)
    fnp = np.zeros(nz, dtype=np.float64)
    fnm[1:] = dnw[:-1] / (2.0 * dn[1:])
    fnp[1:] = dnw[1:] / (2.0 * dn[1:])

    # 3-point Lagrange extrapolation from znu[0..2] to znw[0] = 1.0
    d0 = znu[0] - znw[0]
    d1 = znu[1] - znw[0]
    d2 = znu[2] - znw[0]
    cf1 = (d1 * d2) / ((d0 - d1) * (d0 - d2))
    cf2 = (d0 * d2) / ((d1 - d0) * (d1 - d2))
    cf3 = (d0 * d1) / ((d2 - d0) * (d2 - d1))

    # Top-level linear extrapolation from znu[-1], znu[-2] to znw[-1] = 0.0
    cfn = (znw[-1] - znu[-2]) / (znu[-1] - znu[-2])
    cfn1 = 1.0 - cfn

    return {
        "znw": znw,
        "znu": znu,
        "dnw": dnw,
        "rdnw": rdnw,
        "dn": dn,
        "rdn": rdn,
        "fnm": fnm,
        "fnp": fnp,
        "cf1": float(cf1),
        "cf2": float(cf2),
        "cf3": float(cf3),
        "cfn": float(cfn),
        "cfn1": float(cfn1),
        "c1h": np.ones(nz, dtype=np.float64),
        "c2h": np.zeros(nz, dtype=np.float64),
        "c3h": znu.copy(),
        "c4h": np.zeros(nz, dtype=np.float64),
        "c1f": np.ones(nz + 1, dtype=np.float64),
        "c2f": np.zeros(nz + 1, dtype=np.float64),
        "c3f": znw.copy(),
        "c4f": np.zeros(nz + 1, dtype=np.float64),
    }


def _interp_2d_horizontal(
    lats: np.ndarray,
    lons: np.ndarray,
    field_2d: np.ndarray,
    target_pts: np.ndarray,
    out_shape: tuple[int, int],
) -> np.ndarray:
    interp = RegularGridInterpolator(
        (lats, lons),
        np.asarray(field_2d, dtype=np.float64),
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    return interp(target_pts).reshape(out_shape)


def _interp_3d_horizontal(
    lats: np.ndarray,
    lons: np.ndarray,
    field_3d: np.ndarray,
    target_pts: np.ndarray,
    out_shape: tuple[int, int],
) -> np.ndarray:
    n_lev = field_3d.shape[0]
    out = np.empty((n_lev, out_shape[0], out_shape[1]), dtype=np.float64)
    for k in range(n_lev):
        out[k] = _interp_2d_horizontal(lats, lons, field_3d[k], target_pts, out_shape)
    return out


def _interp_logp_vertical(
    log_p_src_asc: np.ndarray,
    field_src_asc: np.ndarray,
    log_p_dst: np.ndarray,
) -> np.ndarray:
    """Vectorized 1D linear interpolation in log(p) across all (y, x) columns.

    ``log_p_src_asc`` has shape ``(n_lev,)`` and MUST be strictly ascending.
    ``field_src_asc`` has shape ``(n_lev, ny, nx)``.
    ``log_p_dst`` has shape ``(nz, ny, nx)``.
    """
    n_lev = log_p_src_asc.shape[0]
    nz, ny, nx = log_p_dst.shape
    flat_dst = np.clip(log_p_dst.reshape(nz, -1), log_p_src_asc[0], log_p_src_asc[-1])
    flat_src = field_src_asc.reshape(n_lev, -1)

    idx_hi = np.searchsorted(log_p_src_asc, flat_dst, side="right")
    idx_hi = np.clip(idx_hi, 1, n_lev - 1)
    idx_lo = idx_hi - 1

    x_lo = log_p_src_asc[idx_lo]
    x_hi = log_p_src_asc[idx_hi]
    weight = (flat_dst - x_lo) / np.maximum(x_hi - x_lo, 1e-12)

    col_idx = np.arange(flat_src.shape[1])[None, :]
    v_lo = flat_src[idx_lo, col_idx]
    v_hi = flat_src[idx_hi, col_idx]
    out = v_lo + weight * (v_hi - v_lo)
    return out.reshape(nz, ny, nx)


def _stagger_u(u_mass: np.ndarray) -> np.ndarray:
    nz, ny, nx = u_mass.shape
    u = np.empty((nz, ny, nx + 1), dtype=np.float64)
    u[:, :, 1:-1] = 0.5 * (u_mass[:, :, :-1] + u_mass[:, :, 1:])
    u[:, :, 0] = u_mass[:, :, 0]
    u[:, :, -1] = u_mass[:, :, -1]
    return u


def _stagger_v(v_mass: np.ndarray) -> np.ndarray:
    nz, ny, nx = v_mass.shape
    v = np.empty((nz, ny + 1, nx), dtype=np.float64)
    v[:, 1:-1, :] = 0.5 * (v_mass[:, :-1, :] + v_mass[:, 1:, :])
    v[:, 0, :] = v_mass[:, 0, :]
    v[:, -1, :] = v_mass[:, -1, :]
    return v


def _stagger_mu_u(mut: np.ndarray) -> np.ndarray:
    ny, nx = mut.shape
    muu = np.empty((ny, nx + 1), dtype=np.float64)
    muu[:, 1:-1] = 0.5 * (mut[:, :-1] + mut[:, 1:])
    muu[:, 0] = mut[:, 0]
    muu[:, -1] = mut[:, -1]
    return muu


def _stagger_mu_v(mut: np.ndarray) -> np.ndarray:
    ny, nx = mut.shape
    muv = np.empty((ny + 1, nx), dtype=np.float64)
    muv[1:-1, :] = 0.5 * (mut[:-1, :] + mut[1:, :])
    muv[0, :] = mut[0, :]
    muv[-1, :] = mut[-1, :]
    return muv


def _extract_bdy_3d(arr_zyx: np.ndarray, bw: int) -> dict[str, np.ndarray]:
    """Extract (bdy_width, z, edge_len) lateral boundary slices with East/North reversal."""
    # West: i = 0..bw-1 -> transpose (z, y, bw) -> (bw, z, y)
    bxs = np.transpose(arr_zyx[:, :, :bw], (2, 0, 1))
    # East: i = nx-1 .. nx-bw (outermost edge first!)
    bxe = np.transpose(arr_zyx[:, :, -bw:][:, :, ::-1], (2, 0, 1))
    # South: j = 0..bw-1 -> transpose (z, bw, x) -> (bw, z, x)
    bys = np.transpose(arr_zyx[:, :bw, :], (1, 0, 2))
    # North: j = ny-1 .. ny-bw (outermost edge first!)
    bye = np.transpose(arr_zyx[:, -bw:, :][:, ::-1, :], (1, 0, 2))
    return {"BXS": bxs, "BXE": bxe, "BYS": bys, "BYE": bye}


def _extract_bdy_2d(arr_yx: np.ndarray, bw: int) -> dict[str, np.ndarray]:
    """Extract (bdy_width, edge_len) lateral boundary slices for 2D MU with East/North reversal."""
    bxs = arr_yx[:, :bw].T
    bxe = arr_yx[:, -bw:][:, ::-1].T
    bys = arr_yx[:bw, :]
    bye = arr_yx[-bw:, :][::-1, :]
    return {"BXS": bxs, "BXE": bxe, "BYS": bys, "BYE": bye}


def _physics_flags(physics_mode: str) -> dict[str, int]:
    if physics_mode == "dynamics_only":
        return {
            "mp_physics": 0,
            "cu_physics": 0,
            "ra_lw_physics": 0,
            "ra_sw_physics": 0,
            "bl_pbl_physics": 0,
            "sf_sfclay_physics": 0,
            "sf_surface_physics": 0,
            "shcu_physics": 0,
            "diff_opt": 0,
            "km_opt": 0,
        }
    if physics_mode == "conus":
        return {
            "mp_physics": 8,
            "cu_physics": 6,
            "ra_lw_physics": 4,
            "ra_sw_physics": 4,
            "bl_pbl_physics": 2,
            "sf_sfclay_physics": 2,
            "sf_surface_physics": 2,
            "shcu_physics": 0,
            "diff_opt": 2,
            "km_opt": 4,
        }
    raise ValueError(f"Unsupported physics_mode={physics_mode!r}; expected 'dynamics_only' or 'conus'")


def _write_namelist(
    path: Path,
    *,
    start_dt: datetime,
    end_dt: datetime,
    interval_seconds: int,
    dt: float,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    p_top: float,
    spec_bdy_width: int,
    phys: dict[str, int],
) -> None:
    total_sec = max(int((end_dt - start_dt).total_seconds()), int(dt))
    run_days = total_sec // 86400
    rem = total_sec % 86400
    run_hours = rem // 3600
    rem = rem % 3600
    run_minutes = rem // 60
    run_seconds = rem % 60

    text = f"""&time_control
 run_days                            = {run_days},
 run_hours                           = {run_hours},
 run_minutes                         = {run_minutes},
 run_seconds                         = {run_seconds},
 start_year                          = {start_dt.year},
 start_month                         = {start_dt.month:02d},
 start_day                           = {start_dt.day:02d},
 start_hour                          = {start_dt.hour:02d},
 start_minute                        = {start_dt.minute:02d},
 start_second                        = {start_dt.second:02d},
 end_year                            = {end_dt.year},
 end_month                           = {end_dt.month:02d},
 end_day                             = {end_dt.day:02d},
 end_hour                            = {end_dt.hour:02d},
 end_minute                          = {end_dt.minute:02d},
 end_second                          = {end_dt.second:02d},
 interval_seconds                    = {int(interval_seconds)},
 input_from_file                     = .true.,
 history_interval                    = 60,
 frames_per_outfile                  = 1,
 restart                             = .false.,
/

&domains
 time_step                           = {int(round(dt))},
 time_step_fract_num                 = 0,
 time_step_fract_den                 = 1,
 max_dom                             = 1,
 e_we                                = {nx + 1},
 e_sn                                = {ny + 1},
 e_vert                              = {nz + 1},
 p_top_requested                     = {float(p_top):.1f},
 dx                                  = {float(dx):.2f},
 dy                                  = {float(dx):.2f},
 grid_id                             = 1,
 parent_id                           = 0,
 i_parent_start                      = 1,
 j_parent_start                      = 1,
 parent_grid_ratio                   = 1,
 parent_time_step_ratio              = 1,
/

&physics
 mp_physics                          = {phys['mp_physics']},
 cu_physics                          = {phys['cu_physics']},
 ra_lw_physics                       = {phys['ra_lw_physics']},
 ra_sw_physics                       = {phys['ra_sw_physics']},
 radt                                = 0,
 sf_sfclay_physics                   = {phys['sf_sfclay_physics']},
 sf_surface_physics                  = {phys['sf_surface_physics']},
 bl_pbl_physics                      = {phys['bl_pbl_physics']},
 bldt                                = 0,
 cudt                                = 0,
 shcu_physics                        = {phys['shcu_physics']},
 num_soil_layers                     = 4,
 use_q_diabatic                      = 0,
/

&fdda
 grid_fdda                           = 0,
 grid_sfdda                          = 0,
/

&dynamics
 non_hydrostatic                     = .true.,
 hypsometric_opt                     = 2,
 diff_opt                            = {phys['diff_opt']},
 km_opt                              = {phys['km_opt']},
 damp_opt                            = 0,
 zdamp                               = 5000.,
 dampcoef                            = 0.2,
 khdif                               = 0.,
 kvdif                               = 0.,
 diff_6th_opt                        = 0,
 diff_6th_factor                     = 0.12,
 w_damping                           = 1,
 smdiv                               = 0.1,
 emdiv                               = 0.01,
 epssm                               = 0.1,
 zadvect_implicit                    = 0,
 use_theta_m                         = 0,
 use_input_w                         = .false.,
 top_lid                             = .false.,
 gwd_opt                             = 0,
 momentum_adv_opt                    = 1,
 moist_adv_opt                       = 1,
 scalar_adv_opt                      = 1,
/

&bdy_control
 spec_bdy_width                      = {int(spec_bdy_width)},
 spec_zone                           = 1,
 relax_zone                          = {int(spec_bdy_width) - 1},
 specified                           = .true.,
 spec_exp                            = 0.0,
 have_bcs_moist                      = .true.,
 have_bcs_scalar                     = .false.,
/
"""
    path.write_text(text, encoding="utf-8")


def build_case_from_era5(
    era5_ds: xr.Dataset,
    out_dir: str | Path,
    nx: int = 32,
    ny: int = 32,
    nz: int = 24,
    dx: float = 15000.0,
    dt: float = 60.0,
    physics_mode: str = "dynamics_only",
    *,
    p_top: float = 5000.0,
    spec_bdy_width: int = 5,
    physics_overrides: dict[str, int] | None = None,
) -> str:
    """Convert an ARCO-ERA5 xarray.Dataset into a zero-WPS WRF-JAX case directory.

    Writes hydrostatically balanced ``wrfinput_d01``, mass-coupled ``wrfbdy_d01``
    (with East/North ``bdy_width`` reversal), and ``namelist.input`` to ``out_dir``
    so ``wrf_jax.runtime.assemble_runtime(out_dir)`` succeeds without Fortran WPS.
    """
    if nx < 2 * spec_bdy_width + 2 or ny < 2 * spec_bdy_width + 2:
        raise ValueError(
            f"nx={nx}, ny={ny} must be >= 2 * spec_bdy_width + 2 ({2 * spec_bdy_width + 2}) "
            "so lateral boundary relaxation zones do not overlap."
        )
    if nz < 4:
        raise ValueError(f"nz={nz} must be >= 4 for vertical extrapolation weights.")
    if float(dt) <= 0.0:
        raise ValueError(f"dt={dt} must be strictly positive.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    phys = _physics_flags(physics_mode)
    if physics_overrides:
        unknown = set(physics_overrides) - set(phys)
        if unknown:
            raise ValueError(f"unknown physics flags {sorted(unknown)}")
        phys = {**phys, **{k: int(v) for k, v in physics_overrides.items()}}

    # 1. Canonicalize orientation of input Dataset
    ds = era5_ds
    if ds.sizes["level"] > 1 and float(ds["level"].values[0]) < float(ds["level"].values[-1]):
        ds = ds.isel(level=slice(None, None, -1))
    if ds.sizes["latitude"] > 1 and float(ds["latitude"].values[0]) > float(ds["latitude"].values[-1]):
        ds = ds.isel(latitude=slice(None, None, -1))

    lats_src = np.asarray(ds["latitude"].values, dtype=np.float64)
    lons_src = np.asarray(ds["longitude"].values, dtype=np.float64) % 360.0
    levs_raw = np.asarray(ds["level"].values, dtype=np.float64)
    p_era5_pa = levs_raw * 100.0 if float(np.max(levs_raw)) <= 1200.0 else levs_raw

    # Ascending log(p) for vectorized np.searchsorted vertical interpolation
    # p_era5_pa is descending (100000 -> 100 Pa), so reverse to ascending (100 -> 100000 Pa)
    log_p_src_asc = np.log(p_era5_pa[::-1])

    times_dt = _to_datetime_list(ds["time"].values)
    n_times = len(times_dt)
    if n_times >= 2:
        dt_bdy = max(1, int(round((times_dt[1] - times_dt[0]).total_seconds())))
        end_dt = times_dt[-1]
    else:
        dt_bdy = 3600
        end_dt = times_dt[0] + timedelta(seconds=3600)

    # 2. Target Mercator grid
    cen_lat = float(0.5 * (lats_src[0] + lats_src[-1]))
    cen_lon = float(0.5 * (lons_src[0] + lons_src[-1]))
    grid = _mercator_grid(
        ny=ny,
        nx=nx,
        dx=dx,
        cen_lat=cen_lat,
        cen_lon=cen_lon,
        lat_bounds=(float(lats_src[0]), float(lats_src[-1])),
        lon_bounds=(float(lons_src[0]), float(lons_src[-1])),
    )
    target_pts = np.stack([grid["lat_lookup"].ravel(), grid["lon_lookup"].ravel()], axis=-1)

    # 3. Static terrain & land mask
    if "geopotential_at_surface" in ds.data_vars:
        z_sfc_var = ds["geopotential_at_surface"]
        if "time" in z_sfc_var.dims:
            z_sfc_var = z_sfc_var.isel(time=0)
        z_sfc_grid = _interp_2d_horizontal(lats_src, lons_src, z_sfc_var.values, target_pts, (ny, nx))
        hgt = np.maximum(0.0, z_sfc_grid / G)
    else:
        hgt = np.zeros((ny, nx), dtype=np.float64)

    if "land_sea_mask" in ds.data_vars:
        lsm_var = ds["land_sea_mask"]
        if "time" in lsm_var.dims:
            lsm_var = lsm_var.isel(time=0)
        lsm_grid = _interp_2d_horizontal(lats_src, lons_src, lsm_var.values, target_pts, (ny, nx))
    else:
        lsm_grid = np.ones((ny, nx), dtype=np.float64)

    # 4. Vertical coordinate metrics & exact WRF base state
    vm = _vertical_metrics(nz)
    znw = vm["znw"]
    znu = vm["znu"]
    dnw = vm["dnw"]
    c1h, c2h = vm["c1h"], vm["c2h"]
    c1f, c2f = vm["c1f"], vm["c2f"]

    # Base-state surface pressure from terrain height (standard WRF log-p profile)
    disc = np.maximum((T00 / TLP) ** 2 - 2.0 * G * hgt / (R_D * TLP), 1e-6)
    psb = P00 * np.exp(-T00 / TLP + np.sqrt(disc))
    mub = np.maximum(psb - p_top, 20000.0)
    pb = znu[:, None, None] * mub[None, :, :] + p_top
    tb = np.maximum(200.0, T00 + TLP * np.log(pb / P00))
    alb = R_D * tb / pb
    phb = np.zeros((nz + 1, ny, nx), dtype=np.float64)
    phb[0] = G * hgt
    for k in range(nz):
        pfd_b = znw[k] * mub + p_top
        pfu_b = znw[k + 1] * mub + p_top
        phb[k + 1] = phb[k] + alb[k] * pb[k] * np.log(pfd_b / pfu_b)

    # 5. Compute exact hydrostatically balanced 3D state for every ERA5 time slice
    states: list[dict[str, np.ndarray]] = []
    for ti in range(n_times):
        t_src = np.asarray(ds["temperature"].isel(time=ti).values, dtype=np.float64)
        u_src = np.asarray(ds["u_component_of_wind"].isel(time=ti).values, dtype=np.float64)
        v_src = np.asarray(ds["v_component_of_wind"].isel(time=ti).values, dtype=np.float64)
        q_src = np.asarray(ds["specific_humidity"].isel(time=ti).values, dtype=np.float64)

        t_h = _interp_3d_horizontal(lats_src, lons_src, t_src, target_pts, (ny, nx))
        u_h = _interp_3d_horizontal(lats_src, lons_src, u_src, target_pts, (ny, nx))
        v_h = _interp_3d_horizontal(lats_src, lons_src, v_src, target_pts, (ny, nx))
        q_h = _interp_3d_horizontal(lats_src, lons_src, q_src, target_pts, (ny, nx))

        if "surface_pressure" in ds.data_vars:
            ps = _interp_2d_horizontal(
                lats_src, lons_src, ds["surface_pressure"].isel(time=ti).values, target_pts, (ny, nx)
            )
        else:
            ps = psb.copy()

        # 2-pass dry air mass refinement so hydrostatic column weight matches ps
        mut = np.maximum(ps - p_top, 20000.0)
        q_h_asc = q_h[::-1]
        for _ in range(2):
            p_half = znu[:, None, None] * mut[None, :, :] + p_top
            q_spec_col = _interp_logp_vertical(log_p_src_asc, q_h_asc, np.log(p_half))
            qv_col = np.clip(q_spec_col / np.maximum(1.0 - q_spec_col, 1e-6), 0.0, 0.04)
            # dnw < 0 so -sum(dnw * qv) > 0
            col_q_factor = 1.0 - np.sum(dnw[:, None, None] * qv_col, axis=0)
            mut = np.maximum((ps - p_top) / np.maximum(col_q_factor, 1.0), 20000.0)

        mu = mut - mub
        p_half = znu[:, None, None] * mut[None, :, :] + p_top
        log_p_half = np.log(p_half)

        t_k = _interp_logp_vertical(log_p_src_asc, t_h[::-1], log_p_half)
        u_mass = _interp_logp_vertical(log_p_src_asc, u_h[::-1], log_p_half)
        v_mass = _interp_logp_vertical(log_p_src_asc, v_h[::-1], log_p_half)
        q_spec = _interp_logp_vertical(log_p_src_asc, q_h_asc, log_p_half)
        qv = np.clip(q_spec / np.maximum(1.0 - q_spec, 1e-6), 0.0, 0.04)

        # Potential temperature perturbation (theta - 300 K)
        theta = t_k * (P00 / p_half) ** (R_D / CP)
        t_pert = theta - T0

        # Exact inverse dry density matching calc_p_rho_phi & _start_em_recompute_pressure_from_alt
        qvf = 1.0 + (R_V / R_D) * qv
        alt = (R_D * (T0 + t_pert) * qvf / P00) * (p_half / P00) ** (-1.0 / CPOVCV)
        al = alt - alb

        # Exact hypsometric_opt=2 upward geopotential integration
        phi_tot = np.zeros((nz + 1, ny, nx), dtype=np.float64)
        phi_tot[0] = G * hgt
        for k in range(nz):
            pfd = znw[k] * mut + p_top
            pfu = znw[k + 1] * mut + p_top
            phi_tot[k + 1] = phi_tot[k] + alt[k] * p_half[k] * np.log(pfd / pfu)
        ph = phi_tot - phb
        p_pert = p_half - pb

        u_stag = _stagger_u(u_mass)
        v_stag = _stagger_v(v_mass)
        w_stag = np.zeros((nz + 1, ny, nx), dtype=np.float64)

        if "skin_temperature" in ds.data_vars:
            tsk = _interp_2d_horizontal(
                lats_src, lons_src, ds["skin_temperature"].isel(time=ti).values, target_pts, (ny, nx)
            )
        elif "2m_temperature" in ds.data_vars:
            tsk = _interp_2d_horizontal(
                lats_src, lons_src, ds["2m_temperature"].isel(time=ti).values, target_pts, (ny, nx)
            )
        else:
            tsk = t_k[0].copy()

        states.append(
            {
                "u": u_stag,
                "v": v_stag,
                "w": w_stag,
                "t": t_pert,
                "qvapor": qv,
                "ph": ph,
                "p": p_pert,
                "al": al,
                "mu": mu,
                "mut": mut,
                "psfc": ps,
                "tsk": tsk,
            }
        )

    # 6. Write wrfinput_d01 (NetCDF4)
    s0 = states[0]
    start_str = _format_wrf_time(times_dt[0])
    wrfinput_path = out_path / "wrfinput_d01"
    with Dataset(wrfinput_path, "w", format="NETCDF4") as nc:
        nc.createDimension("Time", None)
        nc.createDimension("DateStrLen", 19)
        nc.createDimension("west_east", nx)
        nc.createDimension("west_east_stag", nx + 1)
        nc.createDimension("south_north", ny)
        nc.createDimension("south_north_stag", ny + 1)
        nc.createDimension("bottom_top", nz)
        nc.createDimension("bottom_top_stag", nz + 1)
        nc.createDimension("soil_layers_stag", 4)

        # Global attributes (must be consistent with namelist.input since attrs take precedence)
        nc.TITLE = "WRF-JAX ZERO-WPS CASE FROM ERA5"
        nc.START_DATE = start_str
        nc.SIMULATION_START_DATE = start_str
        nc.WEST_EAST_GRID_DIMENSION = np.int32(nx + 1)
        nc.setncattr("WEST-EAST_GRID_DIMENSION", np.int32(nx + 1))
        nc.setncattr("SOUTH-NORTH_GRID_DIMENSION", np.int32(ny + 1))
        nc.setncattr("BOTTOM-TOP_GRID_DIMENSION", np.int32(nz + 1))
        nc.DX = np.float32(dx)
        nc.DY = np.float32(dx)
        nc.MAP_PROJ = np.int32(3)  # Mercator
        nc.CEN_LAT = np.float32(cen_lat)
        nc.CEN_LON = np.float32(cen_lon)
        nc.TRUELAT1 = np.float32(cen_lat)
        nc.TRUELAT2 = np.float32(cen_lat)
        nc.MOAD_CEN_LAT = np.float32(cen_lat)
        nc.STAND_LON = np.float32(cen_lon)
        nc.POLE_LAT = np.float32(90.0)
        nc.POLE_LON = np.float32(0.0)
        nc.JULDAY = np.int32(times_dt[0].timetuple().tm_yday)
        nc.ISWATER = np.int32(17)
        nc.ISICE = np.int32(15)
        nc.ISURBAN = np.int32(13)
        nc.MMINLU = "MODIFIED_IGBP_MODIS_NOAH"
        nc.NUM_SOIL_LAYERS = np.int32(4)
        nc.HYPSOMETRIC_OPT = np.int32(2)
        nc.USE_THETA_M = np.int32(0)
        nc.DIFF_OPT = np.int32(phys["diff_opt"])
        nc.KM_OPT = np.int32(phys["km_opt"])
        nc.DAMP_OPT = np.int32(0)
        nc.W_DAMPING = np.int32(1)
        nc.GWD_OPT = np.int32(0)
        nc.HAVE_BCS_MOIST = np.int32(1)
        nc.MP_PHYSICS = np.int32(phys["mp_physics"])
        nc.CU_PHYSICS = np.int32(phys["cu_physics"])
        nc.RA_LW_PHYSICS = np.int32(phys["ra_lw_physics"])
        nc.RA_SW_PHYSICS = np.int32(phys["ra_sw_physics"])
        nc.BL_PBL_PHYSICS = np.int32(phys["bl_pbl_physics"])
        nc.SF_SFCLAY_PHYSICS = np.int32(phys["sf_sfclay_physics"])
        nc.SF_SURFACE_PHYSICS = np.int32(phys["sf_surface_physics"])
        nc.SHCU_PHYSICS = np.int32(phys["shcu_physics"])

        v_times = nc.createVariable("Times", "S1", ("Time", "DateStrLen"))
        v_times[0, :] = _string_to_char_array([start_str])[0]

        def _put(name: str, dims: tuple[str, ...], data: np.ndarray | float, dtype: str = "f4") -> None:
            var = nc.createVariable(name, dtype, ("Time",) + dims)
            arr = np.asarray(data, dtype=np.float32 if dtype == "f4" else np.int32)
            var[0] = arr

        # Scalar 1D-Time variables
        for s_name, s_val in (
            ("P_TOP", p_top),
            ("P00", P00),
            ("T00", T00),
            ("TLP", TLP),
            ("CF1", vm["cf1"]),
            ("CF2", vm["cf2"]),
            ("CF3", vm["cf3"]),
            ("CFN", vm["cfn"]),
            ("CFN1", vm["cfn1"]),
        ):
            _put(s_name, (), s_val)

        # Vertical 1D half-level variables
        for v_name in ("ZNU", "DN", "DNW", "RDN", "RDNW", "FNM", "FNP", "C1H", "C2H", "C3H", "C4H"):
            _put(v_name, ("bottom_top",), vm[v_name.lower()])
        zeros_z = np.zeros(nz, dtype=np.float32)
        for v_name in ("U_BASE", "V_BASE", "Z_BASE", "T_BASE", "QV_BASE"):
            _put(v_name, ("bottom_top",), zeros_z)

        # Vertical 1D full-level variables
        for v_name in ("ZNW", "C1F", "C2F", "C3F", "C4F"):
            _put(v_name, ("bottom_top_stag",), vm[v_name.lower()])

        # 2D map, grid, and terrain variables
        _put("HGT", ("south_north", "west_east"), hgt)
        _put("XLAT", ("south_north", "west_east"), grid["xlat"])
        _put("CLAT", ("south_north", "west_east"), grid["xlat"])
        _put("XLONG", ("south_north", "west_east"), grid["xlong"])
        _put("F", ("south_north", "west_east"), grid["f"])
        _put("E", ("south_north", "west_east"), grid["e"])
        _put("SINALPHA", ("south_north", "west_east"), grid["sinalpha"])
        _put("COSALPHA", ("south_north", "west_east"), grid["cosalpha"])
        _put("MAPFAC_MX", ("south_north", "west_east"), grid["mapfac_mx"])
        _put("MAPFAC_MY", ("south_north", "west_east"), grid["mapfac_my"])
        _put("MAPFAC_UX", ("south_north", "west_east_stag"), grid["mapfac_ux"])
        _put("MAPFAC_UY", ("south_north", "west_east_stag"), grid["mapfac_uy"])
        _put("MAPFAC_VX", ("south_north_stag", "west_east"), grid["mapfac_vx"])
        _put("MAPFAC_VY", ("south_north_stag", "west_east"), grid["mapfac_vy"])

        # Prognostic 3D and 2D atmospheric fields
        _put("U", ("bottom_top", "south_north", "west_east_stag"), s0["u"])
        _put("V", ("bottom_top", "south_north_stag", "west_east"), s0["v"])
        _put("W", ("bottom_top_stag", "south_north", "west_east"), s0["w"])
        _put("T", ("bottom_top", "south_north", "west_east"), s0["t"])
        _put("QVAPOR", ("bottom_top", "south_north", "west_east"), s0["qvapor"])
        _put("PHB", ("bottom_top_stag", "south_north", "west_east"), phb)
        _put("PH", ("bottom_top_stag", "south_north", "west_east"), s0["ph"])
        _put("PB", ("bottom_top", "south_north", "west_east"), pb)
        _put("P", ("bottom_top", "south_north", "west_east"), s0["p"])
        _put("ALB", ("bottom_top", "south_north", "west_east"), alb)
        _put("AL", ("bottom_top", "south_north", "west_east"), s0["al"])
        _put("MUB", ("south_north", "west_east"), mub)
        _put("MU", ("south_north", "west_east"), s0["mu"])

        # Surface & soil fields
        is_land = lsm_grid >= 0.5
        xland = np.where(is_land, 1.0, 2.0)
        lu_index = np.where(is_land, 12.0, 17.0)
        ivgtyp = np.where(is_land, 12, 17).astype(np.int32)
        isltyp = np.where(is_land, 6, 14).astype(np.int32)
        zeros2 = np.zeros((ny, nx), dtype=np.float32)

        _put("PSFC", ("south_north", "west_east"), s0["psfc"])
        _put("TSK", ("south_north", "west_east"), s0["tsk"])
        _put("SST", ("south_north", "west_east"), s0["tsk"])
        _put("TMN", ("south_north", "west_east"), s0["tsk"])
        _put("XLAND", ("south_north", "west_east"), xland)
        _put("LU_INDEX", ("south_north", "west_east"), lu_index)
        _put("IVGTYP", ("south_north", "west_east"), ivgtyp, dtype="i4")
        _put("ISLTYP", ("south_north", "west_east"), isltyp, dtype="i4")
        _put("VEGFRA", ("south_north", "west_east"), np.where(is_land, 50.0, 0.0))
        _put("SNOW", ("south_north", "west_east"), zeros2)
        _put("SNOWH", ("south_north", "west_east"), zeros2)
        _put("SNOWC", ("south_north", "west_east"), zeros2)
        _put("SNOALB", ("south_north", "west_east"), np.full((ny, nx), 0.5, dtype=np.float32))
        _put("XICE", ("south_north", "west_east"), zeros2)
        _put("SEAICE", ("south_north", "west_east"), zeros2)
        _put("ALBEDO", ("south_north", "west_east"), np.full((ny, nx), 0.2, dtype=np.float32))
        _put("EMISS", ("south_north", "west_east"), np.full((ny, nx), 0.95, dtype=np.float32))
        _put("ZNT", ("south_north", "west_east"), np.full((ny, nx), 0.1, dtype=np.float32))
        _put("Z0", ("south_north", "west_east"), np.full((ny, nx), 0.1, dtype=np.float32))
        _put("MAVAIL", ("south_north", "west_east"), np.full((ny, nx), 0.3, dtype=np.float32))
        _put("THC", ("south_north", "west_east"), np.full((ny, nx), 0.04, dtype=np.float32))

        tslb = np.broadcast_to(s0["tsk"][None, :, :], (4, ny, nx)).copy()
        _put("TSLB", ("soil_layers_stag", "south_north", "west_east"), tslb)
        _put("SMOIS", ("soil_layers_stag", "south_north", "west_east"), np.full((4, ny, nx), 0.25, dtype=np.float32))
        _put("SH2O", ("soil_layers_stag", "south_north", "west_east"), np.full((4, ny, nx), 0.25, dtype=np.float32))
        _put("ZS", ("soil_layers_stag",), np.array([0.05, 0.25, 0.70, 1.50], dtype=np.float32))
        _put("DZS", ("soil_layers_stag",), np.array([0.10, 0.30, 0.60, 1.00], dtype=np.float32))

    # 7. Write wrfbdy_d01 (NetCDF4) with mass-coupling and East/North reversal
    bw = int(spec_bdy_width)
    coupled_slices: list[dict[str, dict[str, np.ndarray]]] = []
    for st in states:
        mut = st["mut"]
        muu = _stagger_mu_u(mut)
        muv = _stagger_mu_v(mut)

        ru = (c1h[:, None, None] * muu[None, :, :] + c2h[:, None, None]) * st["u"] / grid["mapfac_uy"][None, :, :]
        rv = (c1h[:, None, None] * muv[None, :, :] + c2h[:, None, None]) * st["v"] / grid["mapfac_vx"][None, :, :]
        rw = (c1f[:, None, None] * mut[None, :, :] + c2f[:, None, None]) * st["w"] / grid["mapfac_my"][None, :, :]
        rph = (c1f[:, None, None] * mut[None, :, :] + c2f[:, None, None]) * st["ph"]
        rt = (c1h[:, None, None] * mut[None, :, :] + c2h[:, None, None]) * st["t"]
        rqv = (c1h[:, None, None] * mut[None, :, :] + c2h[:, None, None]) * st["qvapor"]

        coupled_slices.append(
            {
                "U": _extract_bdy_3d(ru, bw),
                "V": _extract_bdy_3d(rv, bw),
                "W": _extract_bdy_3d(rw, bw),
                "PH": _extract_bdy_3d(rph, bw),
                "T": _extract_bdy_3d(rt, bw),
                "QVAPOR": _extract_bdy_3d(rqv, bw),
                "MU": _extract_bdy_2d(st["mu"], bw),
            }
        )

    n_bdy = max(1, n_times - 1)
    bdy_times = [_format_wrf_time(times_dt[ti]) for ti in range(n_bdy)]
    wrfbdy_path = out_path / "wrfbdy_d01"
    with Dataset(wrfbdy_path, "w", format="NETCDF4") as nc:
        nc.createDimension("Time", None)
        nc.createDimension("DateStrLen", 19)
        nc.createDimension("bdy_width", bw)
        nc.createDimension("west_east", nx)
        nc.createDimension("west_east_stag", nx + 1)
        nc.createDimension("south_north", ny)
        nc.createDimension("south_north_stag", ny + 1)
        nc.createDimension("bottom_top", nz)
        nc.createDimension("bottom_top_stag", nz + 1)

        v_times = nc.createVariable("Times", "S1", ("Time", "DateStrLen"))
        v_times[:n_bdy, :] = _string_to_char_array(bdy_times)

        bdy_specs = {
            "U": (
                ("Time", "bdy_width", "bottom_top", "south_north"),
                ("Time", "bdy_width", "bottom_top", "west_east_stag"),
            ),
            "V": (
                ("Time", "bdy_width", "bottom_top", "south_north_stag"),
                ("Time", "bdy_width", "bottom_top", "west_east"),
            ),
            "W": (
                ("Time", "bdy_width", "bottom_top_stag", "south_north"),
                ("Time", "bdy_width", "bottom_top_stag", "west_east"),
            ),
            "PH": (
                ("Time", "bdy_width", "bottom_top_stag", "south_north"),
                ("Time", "bdy_width", "bottom_top_stag", "west_east"),
            ),
            "T": (
                ("Time", "bdy_width", "bottom_top", "south_north"),
                ("Time", "bdy_width", "bottom_top", "west_east"),
            ),
            "QVAPOR": (
                ("Time", "bdy_width", "bottom_top", "south_north"),
                ("Time", "bdy_width", "bottom_top", "west_east"),
            ),
            "MU": (
                ("Time", "bdy_width", "south_north"),
                ("Time", "bdy_width", "west_east"),
            ),
        }

        for var_name, (dims_x, dims_y) in bdy_specs.items():
            for side, dims in (("BXS", dims_x), ("BXE", dims_x), ("BYS", dims_y), ("BYE", dims_y)):
                v_val = nc.createVariable(f"{var_name}_{side}", "f4", dims)
                v_tend = nc.createVariable(f"{var_name}_BT{side[1:]}", "f4", dims)
                for ti in range(n_bdy):
                    val_t = coupled_slices[ti][var_name][side]
                    v_val[ti] = val_t.astype(np.float32)
                    if n_times >= 2:
                        val_next = coupled_slices[ti + 1][var_name][side]
                        v_tend[ti] = ((val_next - val_t) / float(dt_bdy)).astype(np.float32)
                    else:
                        v_tend[ti] = np.zeros_like(val_t, dtype=np.float32)

    # 8. Write namelist.input
    _write_namelist(
        out_path / "namelist.input",
        start_dt=times_dt[0],
        end_dt=end_dt,
        interval_seconds=dt_bdy,
        dt=dt,
        nx=nx,
        ny=ny,
        nz=nz,
        dx=dx,
        p_top=p_top,
        spec_bdy_width=bw,
        phys=phys,
    )

    return str(out_path)


__all__ = [
    "build_synthetic_era5_dataset",
    "build_case_from_era5",
]
