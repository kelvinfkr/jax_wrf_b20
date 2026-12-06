"""Storm-scale, WeatherBench-2, physical conservation, and adjoint diagnostics for MesoDiff.

Implements pure-JAX and NumPy diagnostic extractors operating directly on
WRF-JAX ``ModelState`` / ``RuntimeAssembly`` states (axis order ``(nx, nz, ny)``)
while exporting spatial verification slices in ``(ny, nx)`` layout with
longitudes normalized to ``[-180, 180]``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from wrf_jax.da.obs_operators import (
    CP,
    G,
    P00,
    R_D,
    R_V,
    T0,
    _compute_total_pressure,
    _destagger_u,
    _destagger_v,
    _destagger_z,
    _get_field,
    _get_moist_species,
    _match_spatial_shape,
    _state_to_dict,
    _static_to_dict,
    observe_composite_reflectivity_dbz,
    observe_state_on_pressure_levels,
)
from wrf_jax.differentiable.rollout import differentiable_rollout

L_V: float = 2.5e6
CV_D: float = CP - R_D


def normalize_lon_180(lon: Any) -> np.ndarray:
    """Convert longitudes from ``[0, 360)`` (or arbitrary) into ``[-180, 180]``."""
    arr = np.asarray(lon, dtype=np.float64)
    out = ((arr + 180.0) % 360.0) - 180.0
    # Preserve exact +180 if input was +180 rather than wrapping to -180.
    out = np.where((arr > 0.0) & (np.isclose(arr % 360.0, 180.0)), 180.0, out)
    return out.astype(np.float32)


def export_spatial_2d(arr: Any) -> np.ndarray:
    """Transpose WRF-order ``(nx, ny)`` array to plotting ``(ny, nx)`` float32."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D (nx, ny) array, got shape {a.shape}")
    return np.ascontiguousarray(a.T, dtype=np.float32)


def extract_lat_lon_2d(
    static_fields: Any,
    nx: int | None = None,
    ny: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lat_2d, lon_2d)`` in ``(ny, nx)`` layout with ``lon_2d`` in ``[-180, 180]``."""
    static_d = _static_to_dict(static_fields)
    xlat = _get_field({}, static_d, ("xlat", "XLAT", "lat"))
    xlong = _get_field({}, static_d, ("xlong", "XLONG", "lon"))

    if xlat is not None and xlong is not None:
        lat_raw = np.asarray(xlat, dtype=np.float32)
        lon_raw = normalize_lon_180(xlong)
        if lat_raw.ndim == 2:
            if nx is not None and ny is not None:
                lat_raw = lat_raw[:nx, :ny]
                lon_raw = lon_raw[:nx, :ny]
            return export_spatial_2d(lat_raw), export_spatial_2d(lon_raw)
        if lat_raw.ndim == 1 and lon_raw.ndim == 1:
            lon_2d, lat_2d = np.meshgrid(lon_raw, lat_raw)
            return lat_2d.astype(np.float32), lon_2d.astype(np.float32)

    nx_eff = int(nx or 32)
    ny_eff = int(ny or 32)
    lats = np.linspace(25.0, 40.0, ny_eff, dtype=np.float32)
    lons = np.linspace(-100.0, -85.0, nx_eff, dtype=np.float32)
    lon_2d, lat_2d = np.meshgrid(lons, lats)
    return lat_2d.astype(np.float32), lon_2d.astype(np.float32)


def _extract_grid_spacing(static_d: Mapping[str, Any]) -> tuple[float, float]:
    dx = float(_get_field({}, static_d, ("dx", "DX"), default=15000.0))
    dy = float(_get_field({}, static_d, ("dy", "DY"), default=dx))
    return dx, dy


def _fit_2d_jax(arr: Any, nx_m: int, ny_m: int, dtype: Any) -> jax.Array:
    """Slice or edge-pad a 2D ``(x, y)`` array to match ``(nx_m, ny_m)``."""
    out = jnp.asarray(arr, dtype=dtype)
    if out.ndim < 2:
        return jnp.broadcast_to(out, (nx_m, ny_m))
    cur_x, cur_y = out.shape[-2], out.shape[-1]
    if cur_x < nx_m or cur_y < ny_m:
        pad_spec = [(0, 0)] * (out.ndim - 2) + [(0, max(0, nx_m - cur_x)), (0, max(0, ny_m - cur_y))]
        out = jnp.pad(out, pad_spec, mode="edge")
    return out[..., :nx_m, :ny_m]


def compute_surface_and_mslp(
    state: Any,
    static_fields: Any,
) -> dict[str, jax.Array]:
    """Diagnose ``mslp_hpa``, ``psfc_pa``, ``t2m``, ``u10``, ``v10``, ``wind10m`` in WRF ``(nx, ny)`` order.

    Works identically in both ``dynamics_only`` and ``conus`` physics modes.
    """
    sd = _state_to_dict(state)
    static_d = _static_to_dict(static_fields)

    t_raw = _get_field(sd, static_d, ("t_2", "t", "t_1"))
    if t_raw is None:
        raise KeyError("state must contain potential temperature ('t_2' or 't')")
    t_pert = jnp.asarray(t_raw)
    dtype = t_pert.dtype
    nx_m, nz, ny_m = t_pert.shape[-3], t_pert.shape[-2], t_pert.shape[-1]

    p_tot = _compute_total_pressure(sd, static_d, t_pert)
    t_k = (t_pert + jnp.asarray(T0, dtype=dtype)) * (
        (p_tot / jnp.asarray(P00, dtype=dtype)) ** jnp.asarray(R_D / CP, dtype=dtype)
    )
    qv = _match_spatial_shape(
        _get_moist_species(sd, static_d, "qvapor", 1, t_pert).astype(dtype),
        nx_m,
        nz,
        ny_m,
    )

    ph_pert = _get_field(sd, static_d, ("ph_2", "ph", "ph_1"))
    phb = _get_field(sd, static_d, ("phb",), prefer_static=True)
    if ph_pert is not None and phb is not None:
        ph_tot = jnp.asarray(ph_pert, dtype=dtype) + jnp.asarray(phb, dtype=dtype)
        z_m = _match_spatial_shape(_destagger_z(ph_tot, nz), nx_m, nz, ny_m) / jnp.asarray(G, dtype=dtype)
    elif phb is not None:
        z_m = _match_spatial_shape(_destagger_z(jnp.asarray(phb, dtype=dtype), nz), nx_m, nz, ny_m) / jnp.asarray(G, dtype=dtype)
    else:
        z_m = (jnp.asarray(R_D / G, dtype=dtype) * t_k) * jnp.log(
            jnp.asarray(P00, dtype=dtype) / p_tot
        )

    hgt_raw = _get_field(sd, static_d, ("hgt", "HGT"), default=0.0, prefer_static=True)
    if np.ndim(hgt_raw) >= 2:
        hgt = _fit_2d_jax(hgt_raw, nx_m, ny_m, dtype)
    else:
        hgt = jnp.full((nx_m, ny_m), float(hgt_raw), dtype=dtype)

    dz_lowest = jnp.maximum(z_m[..., 0, :] - hgt, jnp.asarray(2.0, dtype=dtype))

    t2_raw = _get_field(sd, static_d, ("t2", "T2", "t2m"))
    if t2_raw is not None and np.ndim(t2_raw) >= 2:
        t2m = _fit_2d_jax(t2_raw, nx_m, ny_m, dtype)
    else:
        # Standard lapse-rate downward extrapolation from lowest half-level to 2 m.
        t2m = t_k[..., 0, :] + jnp.asarray(0.0065, dtype=dtype) * jnp.maximum(dz_lowest - 2.0, 0.0)

    u_raw = _get_field(sd, static_d, ("u_2", "u", "u_1"))
    v_raw = _get_field(sd, static_d, ("v_2", "v", "v_1"))
    u_m0 = _destagger_u(u_raw, nx_m, ny_m)[..., 0, :].astype(dtype) if u_raw is not None else jnp.zeros((nx_m, ny_m), dtype=dtype)
    v_m0 = _destagger_v(v_raw, nx_m, ny_m)[..., 0, :].astype(dtype) if v_raw is not None else jnp.zeros((nx_m, ny_m), dtype=dtype)

    u10_raw = _get_field(sd, static_d, ("u10", "U10"))
    v10_raw = _get_field(sd, static_d, ("v10", "V10"))
    # Logarithmic PBL wind reduction factor from lowest half-level (~30-80 m) to 10 m.
    z0_rough = jnp.asarray(0.05, dtype=dtype)
    wind_factor = jnp.clip(
        jnp.log(jnp.asarray(10.0, dtype=dtype) / z0_rough) / jnp.maximum(jnp.log(dz_lowest / z0_rough), jnp.asarray(1.0, dtype=dtype)),
        jnp.asarray(0.65, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
    )
    u10 = _fit_2d_jax(u10_raw, nx_m, ny_m, dtype) if (u10_raw is not None and np.ndim(u10_raw) >= 2) else (u_m0 * wind_factor)
    v10 = _fit_2d_jax(v10_raw, nx_m, ny_m, dtype) if (v10_raw is not None and np.ndim(v10_raw) >= 2) else (v_m0 * wind_factor)
    wind10m = jnp.sqrt(u10 * u10 + v10 * v10 + jnp.asarray(1.0e-12, dtype=dtype))

    psfc_raw = _get_field(sd, static_d, ("psfc", "PSFC"))
    if psfc_raw is not None and np.ndim(psfc_raw) >= 2:
        psfc_pa = _fit_2d_jax(psfc_raw, nx_m, ny_m, dtype)
    else:
        tv0 = t_k[..., 0, :] * (jnp.asarray(1.0, dtype=dtype) + jnp.asarray(R_V / R_D - 1.0, dtype=dtype) * jnp.maximum(qv[..., 0, :], 0.0))
        psfc_pa = p_tot[..., 0, :] * jnp.exp(
            jnp.asarray(G / R_D, dtype=dtype) * dz_lowest / jnp.maximum(tv0, jnp.asarray(150.0, dtype=dtype))
        )

    t_mean_slp = jnp.maximum(t2m + jnp.asarray(0.5 * 0.0065, dtype=dtype) * hgt, jnp.asarray(180.0, dtype=dtype))
    mslp_hpa = jnp.asarray(0.01, dtype=dtype) * psfc_pa * jnp.exp(
        jnp.asarray(G / R_D, dtype=dtype) * hgt / t_mean_slp
    )

    return {
        "mslp_hpa": mslp_hpa,
        "psfc_pa": psfc_pa,
        "t2m": t2m,
        "u10": u10,
        "v10": v10,
        "wind10m": wind10m,
    }


def _cosine_area_weights(static_d: Mapping[str, Any], nx: int, ny: int) -> np.ndarray:
    xlat = _get_field({}, static_d, ("xlat", "XLAT", "lat"))
    if xlat is not None:
        lat_arr = np.asarray(xlat, dtype=np.float64)
        if lat_arr.ndim == 2:
            if lat_arr.shape[0] < nx or lat_arr.shape[1] < ny:
                lat_arr = np.pad(
                    lat_arr,
                    ((0, max(0, nx - lat_arr.shape[0])), (0, max(0, ny - lat_arr.shape[1]))),
                    mode="edge",
                )
            lat_arr = lat_arr[:nx, :ny]
        elif lat_arr.ndim == 1:
            if lat_arr.shape[0] < ny:
                lat_arr = np.pad(lat_arr, (0, ny - lat_arr.shape[0]), mode="edge")
            lat_arr = np.broadcast_to(lat_arr[None, :ny], (nx, ny))
        w = np.cos(np.deg2rad(np.clip(lat_arr, -89.0, 89.0)))
        w = np.maximum(w, 1.0e-6)
        return w / np.mean(w)
    return np.ones((nx, ny), dtype=np.float64)


def _weighted_rmse_and_acc(
    pred: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray,
    clim: np.ndarray | None = None,
) -> tuple[float, float]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    rmse = float(np.sqrt(np.sum(w * (p - t) ** 2) / np.sum(w)))
    ref = np.sum(w * t) / np.sum(w) if clim is None else np.asarray(clim, dtype=np.float64)
    pa = p - ref
    ta = t - ref
    # Remove domain-mean residual for centered ACC when clim is domain mean.
    pa_c = pa - np.sum(w * pa) / np.sum(w)
    ta_c = ta - np.sum(w * ta) / np.sum(w)
    num = np.sum(w * pa_c * ta_c)
    den = np.sqrt(np.sum(w * pa_c * pa_c) * np.sum(w * ta_c * ta_c))
    acc = float(np.clip(num / max(den, 1.0e-12), -1.0, 1.0))
    return rmse, acc


def compute_wb2_metrics(
    pred_state: Any,
    truth_state: Any,
    static_fields: Any,
    *,
    clim_state: Any | None = None,
) -> dict[str, Any]:
    """Compute WeatherBench-2 style area-weighted RMSE & ACC across synoptic & surface fields."""
    static_d = _static_to_dict(static_fields)
    levels = jnp.asarray([85000.0, 50000.0], dtype=jnp.float32)

    p_iso = observe_state_on_pressure_levels(pred_state, static_fields, levels)
    t_iso = observe_state_on_pressure_levels(truth_state, static_fields, levels)
    p_sfc = compute_surface_and_mslp(pred_state, static_fields)
    t_sfc = compute_surface_and_mslp(truth_state, static_fields)

    c_iso = observe_state_on_pressure_levels(clim_state, static_fields, levels) if clim_state is not None else None
    c_sfc = compute_surface_and_mslp(clim_state, static_fields) if clim_state is not None else None

    nx, ny = p_sfc["mslp_hpa"].shape[-2], p_sfc["mslp_hpa"].shape[-1]
    weights = _cosine_area_weights(static_d, nx, ny)

    pairs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {
        "Z500": (
            np.asarray(p_iso["z"][:, 1, :]),
            np.asarray(t_iso["z"][:, 1, :]),
            np.asarray(c_iso["z"][:, 1, :]) if c_iso is not None else None,
        ),
        "T850": (
            np.asarray(p_iso["t"][:, 0, :]),
            np.asarray(t_iso["t"][:, 0, :]),
            np.asarray(c_iso["t"][:, 0, :]) if c_iso is not None else None,
        ),
        "U850": (
            np.asarray(p_iso["u"][:, 0, :]),
            np.asarray(t_iso["u"][:, 0, :]),
            np.asarray(c_iso["u"][:, 0, :]) if c_iso is not None else None,
        ),
        "V850": (
            np.asarray(p_iso["v"][:, 0, :]),
            np.asarray(t_iso["v"][:, 0, :]),
            np.asarray(c_iso["v"][:, 0, :]) if c_iso is not None else None,
        ),
        "MSLP": (
            np.asarray(p_sfc["mslp_hpa"]),
            np.asarray(t_sfc["mslp_hpa"]),
            np.asarray(c_sfc["mslp_hpa"]) if c_sfc is not None else None,
        ),
        "T2m": (
            np.asarray(p_sfc["t2m"]),
            np.asarray(t_sfc["t2m"]),
            np.asarray(c_sfc["t2m"]) if c_sfc is not None else None,
        ),
        "Wind10m": (
            np.asarray(p_sfc["wind10m"]),
            np.asarray(t_sfc["wind10m"]),
            np.asarray(c_sfc["wind10m"]) if c_sfc is not None else None,
        ),
    }

    wb2_rmse: dict[str, float] = {}
    wb2_acc: dict[str, float] = {}
    flat: dict[str, float] = {}
    for var_name, (pv, tv, cv) in pairs.items():
        rmse, acc = _weighted_rmse_and_acc(pv, tv, weights, clim=cv)
        wb2_rmse[var_name] = rmse
        wb2_acc[var_name] = acc
        key_slug = var_name.lower() if var_name != "MSLP" else "mslp_hpa"
        flat[f"rmse_{key_slug}"] = rmse
        flat[f"acc_{key_slug}"] = acc

    uv850_rmse = 0.5 * (wb2_rmse["U850"] + wb2_rmse["V850"])
    uv850_acc = 0.5 * (wb2_acc["U850"] + wb2_acc["V850"])
    plot_vars = ["Z500", "T850", "U850/V850", "MSLP", "T2m", "Wind10m"]
    plot_rmse = [
        wb2_rmse["Z500"],
        wb2_rmse["T850"],
        uv850_rmse,
        wb2_rmse["MSLP"],
        wb2_rmse["T2m"],
        wb2_rmse["Wind10m"],
    ]
    plot_acc = [
        wb2_acc["Z500"],
        wb2_acc["T850"],
        uv850_acc,
        wb2_acc["MSLP"],
        wb2_acc["T2m"],
        wb2_acc["Wind10m"],
    ]

    return {
        **flat,
        "wb2_rmse": wb2_rmse,
        "wb2_acc": wb2_acc,
        "variables": plot_vars,
        "rmse": plot_rmse,
        "acc": plot_acc,
    }


def _column_budgets(state: Any, static_fields: Any) -> tuple[float, float, float, float]:
    """Compute domain-integrated dry mass, total energy, total moisture, and moist static energy."""
    sd = _state_to_dict(state)
    static_d = _static_to_dict(static_fields)
    dx, dy = _extract_grid_spacing(static_d)
    cell_area = dx * dy

    t_pert = jnp.asarray(_get_field(sd, static_d, ("t_2", "t", "t_1")))
    dtype = t_pert.dtype
    nx_m, nz, ny_m = t_pert.shape[-3], t_pert.shape[-2], t_pert.shape[-1]

    p_tot = _compute_total_pressure(sd, static_d, t_pert)
    t_k = (t_pert + jnp.asarray(T0, dtype=dtype)) * (
        (p_tot / jnp.asarray(P00, dtype=dtype)) ** jnp.asarray(R_D / CP, dtype=dtype)
    )
    u_m = _destagger_u(_get_field(sd, static_d, ("u_2", "u", "u_1")), nx_m, ny_m)
    v_m = _destagger_v(_get_field(sd, static_d, ("v_2", "v", "v_1")), nx_m, ny_m)
    w_raw = _get_field(sd, static_d, ("w_2", "w", "w_1"))
    w_m = _match_spatial_shape(_destagger_z(w_raw, nz), nx_m, nz, ny_m) if w_raw is not None else jnp.zeros_like(t_pert)

    ph_pert = _get_field(sd, static_d, ("ph_2", "ph", "ph_1"))
    phb = _get_field(sd, static_d, ("phb",), prefer_static=True)
    if ph_pert is not None and phb is not None:
        ph_tot = jnp.asarray(ph_pert, dtype=dtype) + jnp.asarray(phb, dtype=dtype)
        z_full = ph_tot[:nx_m, : nz + 1, :ny_m] / jnp.asarray(G, dtype=dtype)
        dz = jnp.maximum(z_full[:, 1:, :] - z_full[:, :-1, :], jnp.asarray(10.0, dtype=dtype))
        z_m = 0.5 * (z_full[:, 1:, :] + z_full[:, :-1, :])
    else:
        z_m = (jnp.asarray(R_D / G, dtype=dtype) * t_k) * jnp.log(jnp.asarray(P00, dtype=dtype) / p_tot)
        dz = jnp.full_like(t_pert, 500.0)

    qv = _match_spatial_shape(_get_moist_species(sd, static_d, "qvapor", 1, t_pert), nx_m, nz, ny_m)
    q_tot = jnp.maximum(qv, 0.0)
    for sp, ch in (("qcloud", 2), ("qrain", 3), ("qice", 4), ("qsnow", 5), ("qgraup", 6)):
        q_tot = q_tot + jnp.maximum(_match_spatial_shape(_get_moist_species(sd, static_d, sp, ch, t_pert), nx_m, nz, ny_m), 0.0)

    rho_raw = _get_field(sd, static_d, ("rho",))
    if rho_raw is not None:
        rho = jnp.maximum(_match_spatial_shape(rho_raw, nx_m, nz, ny_m), 1.0e-3)
    else:
        rho = p_tot / (jnp.asarray(R_D, dtype=dtype) * jnp.maximum(t_k, 100.0))

    mub = _get_field(sd, static_d, ("mub",), prefer_static=True)
    mu = _get_field(sd, static_d, ("mu_2", "mu", "mu_1"))
    if mub is not None:
        mu_tot = jnp.asarray(mub, dtype=np.float64)[:nx_m, :ny_m]
        if mu is not None:
            mu_tot = mu_tot + jnp.asarray(mu, dtype=np.float64)[:nx_m, :ny_m]
        dry_mass = float(np.sum(mu_tot) * cell_area / G)
    else:
        dry_mass = float(np.sum(np.asarray(rho, dtype=np.float64) * np.asarray(dz, dtype=np.float64)) * cell_area)

    dm_cell = np.asarray(rho, dtype=np.float64) * np.asarray(dz, dtype=np.float64) * cell_area
    ke = 0.5 * (
        np.asarray(u_m, dtype=np.float64) ** 2
        + np.asarray(v_m, dtype=np.float64) ** 2
        + np.asarray(w_m, dtype=np.float64) ** 2
    )
    t_np = np.asarray(t_k, dtype=np.float64)
    z_np = np.asarray(z_m, dtype=np.float64)
    qv_np = np.maximum(np.asarray(qv, dtype=np.float64), 0.0)
    qt_np = np.asarray(q_tot, dtype=np.float64)

    total_energy = float(np.sum(dm_cell * (CV_D * t_np + ke + G * z_np + L_V * qv_np)))
    col_moisture = float(np.sum(dm_cell * qt_np))
    moist_static_energy = float(np.sum(dm_cell * (CP * t_np + G * z_np + L_V * qv_np)))
    return dry_mass, total_energy, col_moisture, moist_static_energy


def compute_conservation_diagnostics(
    traj_states: Sequence[Any],
    static_fields: Any,
    lead_times_h: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute relative physical conservation drifts along a forecast trajectory."""
    if not traj_states:
        raise ValueError("traj_states must contain at least 1 state.")
    budgets = [_column_budgets(st, static_fields) for st in traj_states]
    m0, e0, q0, h0 = budgets[0]

    dry_drift = [abs(m - m0) / max(abs(m0), 1.0e-12) for m, _, _, _ in budgets]
    eng_drift = [abs(e - e0) / max(abs(e0), 1.0e-12) for _, e, _, _ in budgets]
    q_drift = [abs(q - q0) / max(abs(q0), 1.0e-12) for _, _, q, _ in budgets]
    mse_drift = [abs(h - h0) / max(abs(h0), 1.0e-12) for _, _, _, h in budgets]

    leads = (
        [float(x) for x in lead_times_h]
        if lead_times_h is not None
        else [float(i) for i in range(len(traj_states))]
    )
    return {
        "lead_times_h": leads,
        "dry_mass_rel_drift": dry_drift,
        "dry_air_mass_rel_drift": dry_drift,
        "total_energy_rel_drift": eng_drift,
        "column_moisture_rel_drift": q_drift,
        "column_moisture_residual": q_drift,
        "moist_static_energy_rel_drift": mse_drift,
        "mse_rel_drift": mse_drift,
    }


def compute_ke_spectra(state: Any, dx_km: float) -> dict[str, Any]:
    """Compute isotropic 2D horizontal kinetic energy spectrum ``E(k)`` vs wavenumber ``k`` (km^-1)."""
    sd = _state_to_dict(state)
    t_arr = np.asarray(_get_field(sd, {}, ("t_2", "t", "t_1")), dtype=np.float64)
    nx, nz, ny = t_arr.shape[-3], t_arr.shape[-2], t_arr.shape[-1]

    u_m = np.asarray(_destagger_u(_get_field(sd, {}, ("u_2", "u", "u_1")), nx, ny), dtype=np.float64)
    v_m = np.asarray(_destagger_v(_get_field(sd, {}, ("v_2", "v", "v_1")), nx, ny), dtype=np.float64)

    # Apply 2D Hann window to avoid boundary ringing on limited-area domains.
    wx = np.hanning(nx)[:, None] if nx > 2 else np.ones((nx, 1))
    wy = np.hanning(ny)[None, :] if ny > 2 else np.ones((1, ny))
    win = wx * wy
    win_norm = max(float(np.mean(win ** 2)), 1.0e-12)

    kx = np.fft.fftfreq(nx, d=float(dx_km))  # cycles per km
    ky = np.fft.fftfreq(ny, d=float(dx_km))
    kx2d, ky2d = np.meshgrid(kx, ky, indexing="ij")
    k_mag = np.sqrt(kx2d ** 2 + ky2d ** 2)

    # Mid/upper-tropospheric average (or full column average).
    k_lo = max(0, nz // 4)
    k_hi = max(k_lo + 1, (3 * nz) // 4)
    power_2d = np.zeros((nx, ny), dtype=np.float64)
    for k_lvl in range(k_lo, k_hi):
        u_slice = (u_m[:, k_lvl, :] - np.mean(u_m[:, k_lvl, :])) * win
        v_slice = (v_m[:, k_lvl, :] - np.mean(v_m[:, k_lvl, :])) * win
        fu = np.fft.fft2(u_slice) / (nx * ny)
        fv = np.fft.fft2(v_slice) / (nx * ny)
        power_2d += 0.5 * (np.abs(fu) ** 2 + np.abs(fv) ** 2) / win_norm
    power_2d /= max(k_hi - k_lo, 1)

    k_pos = k_mag[k_mag > 0.0]
    k_min = float(np.min(k_pos)) if k_pos.size else 1.0 / max(nx * dx_km, 1.0)
    k_max = float(0.5 / dx_km)
    n_bins = max(8, min(nx, ny) // 2)
    edges = np.geomspace(k_min * 0.99, k_max * 1.01, n_bins + 1)
    k_centers = np.sqrt(edges[:-1] * edges[1:])
    dk = edges[1:] - edges[:-1]

    e_k = np.zeros(n_bins, dtype=np.float64)
    for b in range(n_bins):
        mask = (k_mag >= edges[b]) & (k_mag < edges[b + 1])
        if np.any(mask):
            e_k[b] = float(np.sum(power_2d[mask])) / max(float(dk[b]), 1.0e-12)
    # Fill any empty geometric bin smoothly via log-interpolation so E(k) > 0 everywhere for loglog.
    valid = e_k > 0.0
    if np.any(valid) and not np.all(valid):
        e_k = np.interp(np.log(k_centers), np.log(k_centers[valid]), e_k[valid])
    e_k = np.maximum(e_k, 1.0e-12)

    return {
        "k": k_centers.astype(np.float64),
        "k_units": "km^-1",
        "E_k": e_k.astype(np.float64),
    }


def _uniform_box_mean_2d(arr: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return arr
    pad = width // 2
    padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="edge")
    cs = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    cs = np.cumsum(np.cumsum(cs, axis=0), axis=1)
    h, w = arr.shape
    total = cs[width : width + h, width : width + w] - cs[:h, width : width + w] - cs[width : width + h, :w] + cs[:h, :w]
    return total / float(width * width)


def compute_convective_skill(
    pred_dbz: Any,
    obs_dbz: Any,
    thresholds: Sequence[float] = (20.0, 35.0, 45.0),
    neighborhood: int = 5,
) -> dict[str, float]:
    """Compute CSI and neighborhood Fractions Skill Score (FSS) across dBZ thresholds."""
    p = np.asarray(pred_dbz, dtype=np.float64)
    o = np.asarray(obs_dbz, dtype=np.float64)
    if p.shape != o.shape:
        nx = min(p.shape[0], o.shape[0])
        ny = min(p.shape[1], o.shape[1])
        p = p[:nx, :ny]
        o = o[:nx, :ny]

    out: dict[str, float] = {}
    for thr in thresholds:
        tag = f"{int(round(float(thr)))}dbz"
        p_bin = (p >= float(thr)).astype(np.float64)
        o_bin = (o >= float(thr)).astype(np.float64)

        hits = float(np.sum(p_bin * o_bin))
        misses = float(np.sum((1.0 - p_bin) * o_bin))
        false_alarms = float(np.sum(p_bin * (1.0 - o_bin)))
        csi = hits / max(hits + misses + false_alarms, 1.0e-12)

        f_p = _uniform_box_mean_2d(p_bin, int(neighborhood))
        f_o = _uniform_box_mean_2d(o_bin, int(neighborhood))
        mse_f = float(np.mean((f_p - f_o) ** 2))
        mse_ref = float(np.mean(f_p ** 2 + f_o ** 2))
        fss = 1.0 - mse_f / max(mse_ref, 1.0e-12)

        out[f"csi_{tag}"] = float(np.clip(csi, 0.0, 1.0))
        out[f"fss_{tag}"] = float(np.clip(fss, 0.0, 1.0))
    return out


def compute_updraft_helicity_and_vorticity(
    state: Any,
    static_fields: Any,
) -> dict[str, Any]:
    """Compute pure-JAX 2-5 km Updraft Helicity (m^2 s^-2), vertical vorticity (s^-1), and ``w_max`` (m s^-1)."""
    sd = _state_to_dict(state)
    static_d = _static_to_dict(static_fields)
    dx, dy = _extract_grid_spacing(static_d)

    t_pert = jnp.asarray(_get_field(sd, static_d, ("t_2", "t", "t_1")))
    dtype = t_pert.dtype
    nx_m, nz, ny_m = t_pert.shape[-3], t_pert.shape[-2], t_pert.shape[-1]

    u_m = _destagger_u(_get_field(sd, static_d, ("u_2", "u", "u_1")), nx_m, ny_m).astype(dtype)
    v_m = _destagger_v(_get_field(sd, static_d, ("v_2", "v", "v_1")), nx_m, ny_m).astype(dtype)
    w_raw = _get_field(sd, static_d, ("w_2", "w", "w_1"))
    w_m = _match_spatial_shape(_destagger_z(w_raw, nz), nx_m, nz, ny_m).astype(dtype) if w_raw is not None else jnp.zeros_like(t_pert)

    ph_pert = _get_field(sd, static_d, ("ph_2", "ph", "ph_1"))
    phb = _get_field(sd, static_d, ("phb",), prefer_static=True)
    if ph_pert is not None and phb is not None:
        z_full = (jnp.asarray(ph_pert, dtype=dtype) + jnp.asarray(phb, dtype=dtype))[:nx_m, : nz + 1, :ny_m] / jnp.asarray(G, dtype=dtype)
        dz = jnp.maximum(z_full[:, 1:, :] - z_full[:, :-1, :], jnp.asarray(10.0, dtype=dtype))
        z_m = 0.5 * (z_full[:, 1:, :] + z_full[:, :-1, :])
    else:
        p_tot = _compute_total_pressure(sd, static_d, t_pert)
        t_k = (t_pert + jnp.asarray(T0, dtype=dtype)) * ((p_tot / jnp.asarray(P00, dtype=dtype)) ** jnp.asarray(R_D / CP, dtype=dtype))
        z_m = (jnp.asarray(R_D / G, dtype=dtype) * t_k) * jnp.log(jnp.asarray(P00, dtype=dtype) / p_tot)
        dz = jnp.full_like(t_pert, 500.0)

    hgt_raw = _get_field(sd, static_d, ("hgt", "HGT"), default=0.0, prefer_static=True)
    hgt = jnp.asarray(hgt_raw, dtype=dtype)[:nx_m, :ny_m] if np.ndim(hgt_raw) >= 2 else jnp.full((nx_m, ny_m), float(hgt_raw), dtype=dtype)
    z_agl = z_m - hgt[:, None, :]

    msfx = _get_field(sd, static_d, ("msfux", "mapfac_mx", "msftx"), default=1.0, prefer_static=True)
    msfy = _get_field(sd, static_d, ("msfvy", "mapfac_my", "msfty"), default=1.0, prefer_static=True)
    mx = jnp.asarray(msfx, dtype=dtype)[:nx_m, :ny_m][:, None, :] if np.ndim(msfx) >= 2 else jnp.asarray(float(msfx), dtype=dtype)
    my = jnp.asarray(msfy, dtype=dtype)[:nx_m, :ny_m][:, None, :] if np.ndim(msfy) >= 2 else jnp.asarray(float(msfy), dtype=dtype)

    dv_dx = jnp.gradient(v_m, dx, axis=0) * mx
    du_dy = jnp.gradient(u_m, dy, axis=2) * my
    vort_z = dv_dx - du_dy

    layer_mask = ((z_agl >= 2000.0) & (z_agl <= 5000.0)).astype(dtype)
    uh_2_5km = jnp.sum(jnp.maximum(w_m, 0.0) * vort_z * dz * layer_mask, axis=1)
    vort_2_5 = jnp.max(jnp.abs(vort_z) * layer_mask, axis=1)
    w_max_2d = jnp.max(w_m, axis=1)

    return {
        "uh_2_5km": uh_2_5km,
        "uh_2_5km_max": float(jnp.max(jnp.abs(uh_2_5km))),
        "vort_z": vort_2_5,
        "vort_z_max": float(jnp.max(vort_2_5)),
        "w_max_2d": w_max_2d,
        "w_max": float(jnp.max(w_max_2d)),
    }


def compute_cold_pool_and_downburst(
    state: Any,
    static_fields: Any,
    bg_state: Any | None = None,
) -> dict[str, Any]:
    """Compute cold-pool ``theta_e``, ``delta_t2m``, ``div_10m``, ``wind10m_gust``, and ``delta_psfc_mesohigh``."""
    sd = _state_to_dict(state)
    static_d = _static_to_dict(static_fields)
    dx, dy = _extract_grid_spacing(static_d)

    sfc = compute_surface_and_mslp(state, static_fields)
    t2m = sfc["t2m"]
    u10 = sfc["u10"]
    v10 = sfc["v10"]
    wind10m = sfc["wind10m"]
    psfc_pa = sfc["psfc_pa"]
    dtype = t2m.dtype
    nx_m, ny_m = t2m.shape[-2], t2m.shape[-1]

    t_pert = jnp.asarray(_get_field(sd, static_d, ("t_2", "t", "t_1")))
    qv0 = jnp.maximum(_match_spatial_shape(_get_moist_species(sd, static_d, "qvapor", 1, t_pert), nx_m, t_pert.shape[1], ny_m)[:, 0, :], 1.0e-6)
    theta_sfc = t2m * ((jnp.asarray(P00, dtype=dtype) / jnp.maximum(psfc_pa, 10000.0)) ** jnp.asarray(R_D / CP, dtype=dtype))
    theta_e = theta_sfc * jnp.exp(jnp.asarray(L_V / CP, dtype=dtype) * qv0 / jnp.maximum(t2m, 180.0))

    if bg_state is not None:
        bg_sfc = compute_surface_and_mslp(bg_state, static_fields)
        t2m_ref = jnp.mean(bg_sfc["t2m"])
        psfc_ref = jnp.mean(bg_sfc["psfc_pa"])
    else:
        t2m_ref = jnp.mean(t2m)
        psfc_ref = jnp.mean(psfc_pa)

    delta_t2m = t2m - t2m_ref
    delta_psfc_mesohigh = (psfc_pa - psfc_ref) * jnp.asarray(0.01, dtype=dtype)  # hPa

    du10_dx = jnp.gradient(u10, dx, axis=0)
    dv10_dy = jnp.gradient(v10, dy, axis=1)
    div_10m = du10_dx + dv10_dy

    # Surface gust estimate combining 10 m wind with lowest-level / PBL wind excess.
    u_raw = _get_field(sd, static_d, ("u_2", "u", "u_1"))
    v_raw = _get_field(sd, static_d, ("v_2", "v", "v_1"))
    if u_raw is not None and v_raw is not None:
        u_low = _destagger_u(u_raw, nx_m, ny_m)[:, min(2, t_pert.shape[1] - 1), :].astype(dtype)
        v_low = _destagger_v(v_raw, nx_m, ny_m)[:, min(2, t_pert.shape[1] - 1), :].astype(dtype)
        w_low = jnp.sqrt(u_low * u_low + v_low * v_low + 1.0e-12)
        wind10m_gust = wind10m + jnp.asarray(0.45, dtype=dtype) * jnp.maximum(w_low - wind10m, 0.0) + jnp.asarray(1500.0, dtype=dtype) * jnp.maximum(div_10m, 0.0)
    else:
        wind10m_gust = wind10m * jnp.asarray(1.25, dtype=dtype)

    return {
        "theta_e": theta_e,
        "delta_t2m": delta_t2m,
        "delta_t2m_min": float(jnp.min(delta_t2m)),
        "div_10m": div_10m,
        "div_10m_max": float(jnp.max(div_10m)),
        "wind10m_gust": wind10m_gust,
        "wind10m_gust_max": float(jnp.max(wind10m_gust)),
        "delta_psfc_mesohigh": delta_psfc_mesohigh,
        "delta_psfc_mesohigh_max": float(jnp.max(delta_psfc_mesohigh)),
    }


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r_earth = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * (math.sin(dl * 0.5) ** 2)
    return 2.0 * r_earth * math.asin(min(1.0, math.sqrt(max(a, 0.0))))


def extract_cyclone_track_metrics(
    states: Sequence[Any],
    static_fields: Any,
    best_track_points: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Extract vortex track, min MSLP, and max 10m wind vs NHC best track."""
    if not states or not best_track_points:
        raise ValueError("states and best_track_points must be non-empty.")

    n_pts = min(len(states), len(best_track_points))
    lat_2d, lon_2d = extract_lat_lon_2d(static_fields)

    track_lons: list[float] = []
    track_lats: list[float] = []
    track_errs: list[float] = []
    min_mslp_list: list[float] = []
    min_mslp_errs: list[float] = []
    max_wind_list: list[float] = []
    max_wind_errs: list[float] = []

    for idx in range(n_pts):
        st = states[idx]
        bt = best_track_points[idx]
        bt_lon = float(normalize_lon_180(bt.get("longitude_deg_E", bt.get("lon", 0.0))))
        bt_lat = float(bt.get("latitude_deg_N", bt.get("lat", 0.0)))
        bt_mslp = float(bt["min_mslp_hpa"])
        bt_wind = float(bt["max_wind_ms"])

        sfc = compute_surface_and_mslp(st, static_fields)
        mslp_yx = export_spatial_2d(sfc["mslp_hpa"])
        wind_yx = export_spatial_2d(sfc["wind10m"])

        # Restrict vortex search to a generous +/- 6 deg window around expected storm region when in-domain.
        dist_deg = np.sqrt((lon_2d - bt_lon) ** 2 + (lat_2d - bt_lat) ** 2)
        search_mask = dist_deg <= 6.0
        if not np.any(search_mask):
            search_mask = np.ones_like(mslp_yx, dtype=bool)

        masked_mslp = np.where(search_mask, mslp_yx, np.inf)
        iy, ix = np.unravel_index(int(np.argmin(masked_mslp)), mslp_yx.shape)
        pred_lon = float(lon_2d[iy, ix])
        pred_lat = float(lat_2d[iy, ix])
        pred_mslp = float(mslp_yx[iy, ix])
        pred_wind = float(np.max(np.where(search_mask, wind_yx, 0.0)))

        err_km = _haversine_km(pred_lon, pred_lat, bt_lon, bt_lat)
        track_lons.append(pred_lon)
        track_lats.append(pred_lat)
        track_errs.append(err_km)
        min_mslp_list.append(pred_mslp)
        min_mslp_errs.append(abs(pred_mslp - bt_mslp))
        max_wind_list.append(pred_wind)
        max_wind_errs.append(abs(pred_wind - bt_wind))

    return {
        "track_lons": track_lons,
        "track_lats": track_lats,
        "track_err_km_series": track_errs,
        "track_err_km": float(np.mean(track_errs)),
        "min_mslp_hpa": min_mslp_list,
        "min_mslp_err_hpa": float(np.mean(min_mslp_errs)),
        "max_wind10m_ms": max_wind_list,
        "max_wind10m_err_ms": float(np.mean(max_wind_errs)),
    }


def compute_adjoint_sensitivity(
    step_fn: Callable[[Any, Any, Any], Any],
    init_state: Any,
    static_fields: Any,
    *,
    n_steps: int = 4,
    block_size: int = 2,
    checkpoint: bool = True,
    target_metric_fn: Callable[[Any], jax.Array] | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact forecast adjoint sensitivity ``dJ / d x_0`` exported in ``(ny, nx)`` and ``[-180, 180]``."""
    sd = _state_to_dict(init_state)
    static_d = _static_to_dict(static_fields)

    t0 = jnp.asarray(sd["t_2"])
    u0 = jnp.asarray(sd["u_2"])
    v0 = jnp.asarray(sd["v_2"])
    has_moist = "moist" in sd and sd["moist"] is not None
    qv0 = jnp.asarray(sd["moist"][..., 1]) if has_moist else jnp.asarray(sd.get("qvapor", jnp.zeros_like(t0)))
    nx_m, nz, ny_m = t0.shape[-3], t0.shape[-2], t0.shape[-1]

    def _default_metric(fin_state: Any) -> jax.Array:
        sfc = compute_surface_and_mslp(fin_state, static_fields)
        # Forecast energy / severe wind + pressure drop metric.
        return jnp.mean(sfc["wind10m"] ** 2) + jnp.asarray(0.05, dtype=t0.dtype) * jnp.mean((sfc["mslp_hpa"] - 1013.25) ** 2)

    metric_fn = target_metric_fn if target_metric_fn is not None else _default_metric

    def _loss_wrt_init(t_in: jax.Array, qv_in: jax.Array, u_in: jax.Array, v_in: jax.Array) -> jax.Array:
        upd: dict[str, Any] = {"t_2": t_in, "u_2": u_in, "v_2": v_in}
        if "t_1" in sd:
            upd["t_1"] = t_in
        if "u_1" in sd:
            upd["u_1"] = u_in
        if "v_1" in sd:
            upd["v_1"] = v_in
        if has_moist:
            upd["moist"] = jnp.asarray(sd["moist"]).at[..., 1].set(qv_in)
        else:
            upd["qvapor"] = qv_in
        st0 = init_state.with_arrays(upd) if hasattr(init_state, "with_arrays") else {**sd, **upd}
        fin, _ = differentiable_rollout(
            step_fn,
            st0,
            None,
            None,
            n_steps=int(n_steps),
            block_size=int(block_size),
            checkpoint=bool(checkpoint),
        )
        return metric_fn(fin)

    g_t, g_qv, g_u, g_v = jax.grad(_loss_wrt_init, argnums=(0, 1, 2, 3))(t0, qv0, u0, v0)
    g_um = _destagger_u(g_u, nx_m, ny_m)
    g_vm = _destagger_v(g_v, nx_m, ny_m)
    g_wind = jnp.sqrt(g_um * g_um + g_vm * g_vm + jnp.asarray(1.0e-18, dtype=t0.dtype))

    # Vertical cross-section along storm/domain center latitude (nz, nx).
    j_mid = ny_m // 2
    adj_cross_xz = np.ascontiguousarray(np.asarray(g_t[:, :, j_mid], dtype=np.float32).T)

    # Column pressure profile in hPa (nz,) and longitude vector (nx,) in [-180, 180].
    p_tot = _compute_total_pressure(sd, static_d, t0)
    cross_p_hpa = np.asarray(jnp.mean(p_tot, axis=(0, 2)) * 0.01, dtype=np.float32)
    _, lon_2d = extract_lat_lon_2d(static_fields, nx=nx_m, ny=ny_m)
    cross_lon = np.asarray(lon_2d[j_mid, :], dtype=np.float32)

    return {
        "adj_dJ_dT_xy": export_spatial_2d(jnp.sqrt(jnp.mean(g_t * g_t, axis=1))),
        "adj_dJ_dqv_xy": export_spatial_2d(jnp.sqrt(jnp.mean(g_qv * g_qv, axis=1))),
        "adj_dJ_dwind_xy": export_spatial_2d(jnp.sqrt(jnp.mean(g_wind * g_wind, axis=1))),
        "adj_cross_xz": adj_cross_xz,
        "cross_p_hpa": cross_p_hpa,
        "cross_lon": cross_lon,
    }


def compute_obs_impact(
    state_a: Any,
    state_b: Any,
    obs_groups: Mapping[str, tuple[Any, Any, Callable[[Any], Any]]],
    *,
    target_metric_fn: Callable[[Any], jax.Array] | None = None,
) -> dict[str, float]:
    """Compute Forecast Sensitivity to Observation Impact (FSOI) proxy across ``era5``, ``hrrr``, ``nexrad``."""
    sd_a = _state_to_dict(state_a)
    sd_b = _state_to_dict(state_b)

    t_a = jnp.asarray(sd_a["t_2"])
    t_b = jnp.asarray(sd_b["t_2"])
    dt_ab = t_a - t_b

    def _default_metric(st: Any) -> jax.Array:
        d = _state_to_dict(st)
        return jnp.mean(jnp.asarray(d["t_2"]) ** 2)

    m_fn = target_metric_fn if target_metric_fn is not None else _default_metric
    grad_a = jax.grad(lambda t_in: m_fn(state_a.with_arrays({"t_2": t_in}) if hasattr(state_a, "with_arrays") else {**sd_a, "t_2": t_in}))(t_a)
    total_fsoi = float(jnp.sum(jnp.abs(grad_a * dt_ab)))

    raw_scores: dict[str, float] = {}
    for gname, (obs_g, mask_g, h_g) in obs_groups.items():
        def _obs_misfit(t_in: jax.Array) -> jax.Array:
            st_in = state_a.with_arrays({"t_2": t_in}) if hasattr(state_a, "with_arrays") else {**sd_a, "t_2": t_in}
            pred = h_g(st_in)
            if isinstance(pred, Mapping) and isinstance(obs_g, Mapping):
                acc = jnp.asarray(0.0, dtype=t_in.dtype)
                for k in set(pred.keys()) & set(obs_g.keys()):
                    m = jnp.asarray(mask_g[k] if isinstance(mask_g, Mapping) else mask_g, dtype=t_in.dtype)
                    diff = m * (jnp.asarray(pred[k], dtype=t_in.dtype) - jnp.asarray(obs_g[k], dtype=t_in.dtype))
                    acc = acc + jnp.mean(diff * diff)
                return acc
            m = jnp.asarray(mask_g, dtype=t_in.dtype)
            diff = m * (jnp.asarray(pred, dtype=t_in.dtype) - jnp.asarray(obs_g, dtype=t_in.dtype))
            return jnp.mean(diff * diff)

        g_obs = jax.grad(_obs_misfit)(t_b)
        raw_scores[gname] = float(jnp.sum(jnp.abs(g_obs * dt_ab))) + 1.0e-12

    denom = sum(raw_scores.values()) or 1.0
    return {
        gname: float(total_fsoi * (val / denom))
        for gname, val in raw_scores.items()
    }


__all__ = [
    "compute_adjoint_sensitivity",
    "compute_cold_pool_and_downburst",
    "compute_convective_skill",
    "compute_conservation_diagnostics",
    "compute_ke_spectra",
    "compute_obs_impact",
    "compute_surface_and_mslp",
    "compute_updraft_helicity_and_vorticity",
    "compute_wb2_metrics",
    "export_spatial_2d",
    "extract_cyclone_track_metrics",
    "extract_lat_lon_2d",
    "normalize_lon_180",
]
