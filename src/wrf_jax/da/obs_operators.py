"""Differentiable pure-JAX observation operators for WRF-JAX data assimilation (F10).

Implements:
- ``observe_state_on_pressure_levels``: Differentiable horizontal/vertical
  destaggering and vectorized log-pressure vertical interpolation to ERA5/HRRR
  isobaric levels, returning ``{"u", "v", "t", "qv", "z"}``.
- ``observe_radar_reflectivity_dbz``: Smooth 10 cm S-band Thompson Rayleigh
  radar reflectivity operator (dBZ) with ``softplus`` clear-air & hydrometeor
  floors and a smooth ``sigmoid`` melting-layer dielectric transition.
- ``observe_composite_reflectivity_dbz``: Smooth column-maximum (``logsumexp``)
  composite reflectivity operator for HRRR ``REFC`` assimilation.

All operators are pure-JAX and compatible with ``jax.jit``, ``jax.grad``,
``jax.value_and_grad``, ``jax.vmap``, and ``jax.checkpoint``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields as dataclass_fields, is_dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp

# Physical constants matching WRF-JAX / WRF 4.5 (module_model_constants).
R_D: float = 287.0
R_V: float = 461.6
CP: float = 1004.5  # R_D / CP = 2 / 7
G: float = 9.81
P00: float = 100000.0
T0: float = 300.0

# 10 cm S-band Thompson microphysics Rayleigh reflectivity constants.
_RHO_W: float = 1000.0  # Liquid water density (kg m^-3)
_RHO_I: float = 900.0   # Pure ice density (kg m^-3)
_RHO_S: float = 100.0   # Dry snow bulk density (kg m^-3)
_RHO_G: float = 400.0   # Graupel bulk density (kg m^-3)

_N0_R: float = 8.0e6    # Rain intercept parameter (m^-4)
_N0_S: float = 3.0e6    # Snow intercept parameter (m^-4)
_N0_G: float = 4.0e6    # Graupel intercept parameter (m^-4)

_K_WATER_SQ: float = 0.93
_K_ICE_SQ: float = 0.176
_K_ICE_TO_WATER: float = _K_ICE_SQ / _K_WATER_SQ  # ~0.1892473

_T_MELT: float = 273.15
_MELT_WIDTH_K: float = 1.5
_Q_SOFTPLUS_SCALE: float = 1.0e-7


def _rayleigh_coeff(rho_x: float, n0_x: float) -> float:
    """Analytical exponential-PSD Rayleigh prefactor C_x in mm^6 m^-3 / (kg m^-3)^1.75."""
    return (720.0 * 1.0e18) / (
        (math.pi ** 1.75) * (rho_x ** 1.75) * (n0_x ** 0.75)
    )


_C_RAIN: float = _rayleigh_coeff(_RHO_W, _N0_R)
_C_SNOW_BASE: float = _rayleigh_coeff(_RHO_S, _N0_S) * ((_RHO_S / _RHO_I) ** 2)
_C_GRAUP_BASE: float = _rayleigh_coeff(_RHO_G, _N0_G) * ((_RHO_G / _RHO_I) ** 2)


def _state_to_dict(state: Any) -> dict[str, Any]:
    """Extract a plain mapping of array fields from ModelState, dict, or dataclass."""
    if hasattr(state, "as_dict") and callable(state.as_dict):
        return dict(state.as_dict())
    if isinstance(state, Mapping):
        return dict(state)
    if is_dataclass(state):
        return {f.name: getattr(state, f.name) for f in dataclass_fields(state)}
    if hasattr(state, "_asdict") and callable(state._asdict):
        return dict(state._asdict())
    raise TypeError(f"Unsupported state container type for observation operator: {type(state)!r}")


def _static_to_dict(static_fields: Any) -> dict[str, Any]:
    """Normalize static_fields into a plain dict."""
    if static_fields is None:
        return {}
    if isinstance(static_fields, Mapping):
        return dict(static_fields)
    if hasattr(static_fields, "fields") and isinstance(static_fields.fields, Mapping):
        return dict(static_fields.fields)
    return _state_to_dict(static_fields)


def _get_field(
    state_dict: Mapping[str, Any],
    static_dict: Mapping[str, Any],
    aliases: tuple[str, ...],
    *,
    default: Any = None,
    prefer_static: bool = False,
) -> Any:
    """Resolve the first matching field name from state_dict / static_dict."""
    primary, secondary = (static_dict, state_dict) if prefer_static else (state_dict, static_dict)
    for name in aliases:
        if name in primary and primary[name] is not None:
            return primary[name]
    for name in aliases:
        if name in secondary and secondary[name] is not None:
            return secondary[name]
    return default


def _get_moist_species(
    state_dict: Mapping[str, Any],
    static_dict: Mapping[str, Any],
    name: str,
    channel_idx: int,
    ref_like: jax.Array,
) -> jax.Array:
    """Extract a moisture species from 4D ``moist[..., channel_idx]`` or standalone key."""
    moist = state_dict.get("moist")
    if moist is not None:
        moist_arr = jnp.asarray(moist)
        if moist_arr.ndim >= 4 and moist_arr.shape[-1] > channel_idx:
            return moist_arr[..., channel_idx]
    if name in state_dict and state_dict[name] is not None:
        return jnp.asarray(state_dict[name])
    moist_static = static_dict.get("moist")
    if moist_static is not None:
        moist_arr = jnp.asarray(moist_static)
        if moist_arr.ndim >= 4 and moist_arr.shape[-1] > channel_idx:
            return moist_arr[..., channel_idx]
    if name in static_dict and static_dict[name] is not None:
        return jnp.asarray(static_dict[name])
    return jnp.zeros_like(ref_like)


def _destagger_u(u: jax.Array, nx_m: int, ny_m: int) -> jax.Array:
    """Destagger X-wind onto mass points ``(..., nx_m, nz, ny_m)``."""
    u_arr = jnp.asarray(u)
    if u_arr.shape[-1] > ny_m:
        u_arr = u_arr[..., :ny_m]
    if u_arr.shape[-3] == nx_m + 1:
        return 0.5 * (u_arr[..., :-1, :, :] + u_arr[..., 1:, :, :])
    if u_arr.shape[-3] == nx_m:
        if nx_m > 1:
            inner = 0.5 * (u_arr[..., :-1, :, :] + u_arr[..., 1:, :, :])
            return jnp.concatenate([inner, u_arr[..., -1:, :, :]], axis=-3)
        return u_arr
    return u_arr[..., :nx_m, :, :]


def _destagger_v(v: jax.Array, nx_m: int, ny_m: int) -> jax.Array:
    """Destagger Y-wind onto mass points ``(..., nx_m, nz, ny_m)``."""
    v_arr = jnp.asarray(v)
    if v_arr.shape[-3] > nx_m:
        v_arr = v_arr[..., :nx_m, :, :]
    if v_arr.shape[-1] == ny_m + 1:
        return 0.5 * (v_arr[..., :, :, :-1] + v_arr[..., :, :, 1:])
    if v_arr.shape[-1] == ny_m:
        if ny_m > 1:
            inner = 0.5 * (v_arr[..., :, :, :-1] + v_arr[..., :, :, 1:])
            return jnp.concatenate([inner, v_arr[..., :, :, -1:]], axis=-1)
        return v_arr
    return v_arr[..., :, :, :ny_m]


def _destagger_z(phi: jax.Array, nz: int) -> jax.Array:
    """Destagger full-level (W-face) field onto half-levels ``(..., nx, nz, ny)``."""
    phi_arr = jnp.asarray(phi)
    if phi_arr.shape[-2] == nz + 1:
        return 0.5 * (phi_arr[..., :-1, :] + phi_arr[..., 1:, :])
    if phi_arr.shape[-2] > nz:
        return phi_arr[..., :nz, :]
    return phi_arr


def _match_spatial_shape(arr: jax.Array, nx_m: int, nz: int, ny_m: int) -> jax.Array:
    """Slice trailing spatial dimensions to ``(nx_m, nz, ny_m)`` if slightly padded."""
    out = jnp.asarray(arr)
    if out.ndim >= 3:
        out = out[..., :nx_m, :nz, :ny_m]
    return out


def _compute_total_pressure(
    state_dict: Mapping[str, Any],
    static_dict: Mapping[str, Any],
    t_pert: jax.Array,
) -> jax.Array:
    """Compute total pressure ``p_tot`` (Pa) on mass half-levels ``(..., nx, nz, ny)``."""
    nx_m, nz, ny_m = t_pert.shape[-3], t_pert.shape[-2], t_pert.shape[-1]
    dtype = t_pert.dtype

    p_pert = _get_field(state_dict, static_dict, ("p", "p_hyd"))
    pb = _get_field(state_dict, static_dict, ("pb",), prefer_static=True)

    if p_pert is not None and pb is not None:
        p_tot = _match_spatial_shape(jnp.asarray(p_pert, dtype=dtype), nx_m, nz, ny_m) + (
            _match_spatial_shape(jnp.asarray(pb, dtype=dtype), nx_m, nz, ny_m)
        )
        return jnp.maximum(p_tot, jnp.asarray(1.0, dtype=dtype))

    if pb is not None:
        return jnp.maximum(
            _match_spatial_shape(jnp.asarray(pb, dtype=dtype), nx_m, nz, ny_m),
            jnp.asarray(1.0, dtype=dtype),
        )

    if p_pert is not None:
        return jnp.maximum(
            _match_spatial_shape(jnp.asarray(p_pert, dtype=dtype), nx_m, nz, ny_m),
            jnp.asarray(1.0, dtype=dtype),
        )

    # Hydrostatic fallback from eta coordinates: p(k) = znu(k) * (mub + mu) + p_top.
    znu = _get_field(state_dict, static_dict, ("znu",), prefer_static=True)
    mub = _get_field(state_dict, static_dict, ("mub",), prefer_static=True)
    mu = _get_field(state_dict, static_dict, ("mu_2", "mu", "mu_1"))
    p_top = _get_field(state_dict, static_dict, ("p_top",), default=5000.0, prefer_static=True)

    if znu is not None and mub is not None:
        znu_arr = jnp.asarray(znu, dtype=dtype)[:nz]
        mu_tot = jnp.asarray(mub, dtype=dtype)[..., :nx_m, :ny_m]
        if mu is not None:
            mu_tot = mu_tot + jnp.asarray(mu, dtype=dtype)[..., :nx_m, :ny_m]
        p_tot = znu_arr[:, None] * mu_tot[..., :, None, :] + jnp.asarray(p_top, dtype=dtype)
        return jnp.maximum(p_tot, jnp.asarray(1.0, dtype=dtype))

    # Last-resort standard-atmosphere pressure profile (surface 1000 hPa -> top 50 hPa).
    eta = jnp.linspace(1.0, 0.05, nz, dtype=dtype)
    p_1d = 5000.0 + 95000.0 * eta
    return jnp.broadcast_to(p_1d[None, :, None], t_pert.shape)


def _log_pressure_interp(
    p_tot: jax.Array,
    fields: Mapping[str, jax.Array],
    target_levels_pa: jax.Array,
) -> dict[str, jax.Array]:
    """Pure-JAX vectorized log-pressure vertical interpolation along axis ``-2``.

    Assumes ``p_tot`` has shape ``(..., nx, nz, ny)`` ordered bottom-to-top
    (decreasing pressure with index ``k``). Supports arbitrary leading batch
    dimensions for ``jax.vmap``.
    """
    dtype = p_tot.dtype
    nz = p_tot.shape[-2]
    target_p = jnp.maximum(jnp.asarray(target_levels_pa, dtype=dtype).reshape(-1), jnp.asarray(1.0, dtype=dtype))
    target_log_p = jnp.log(target_p)  # (n_lev,)

    # Reverse vertical axis so log(p) is strictly ascending (top -> bottom).
    log_p_asc = jnp.log(jnp.maximum(p_tot, jnp.asarray(1.0, dtype=dtype)))[..., ::-1, :]

    # Bracket indices without Python loops:
    # log_p_asc[..., :, None, :] has shape (..., nx, nz, 1, ny)
    # target_log_p[:, None]      has shape (n_lev, 1)
    cmp = log_p_asc[..., :, None, :] < target_log_p[:, None]  # (..., nx, nz, n_lev, ny)
    idx_hi = jnp.clip(jnp.sum(cmp, axis=-3), 1, max(nz - 1, 1))  # (..., nx, n_lev, ny)
    idx_lo = jnp.maximum(idx_hi - 1, 0)

    x_lo = jnp.take_along_axis(log_p_asc, idx_lo, axis=-2)
    x_hi = jnp.take_along_axis(log_p_asc, idx_hi, axis=-2)
    denom = jnp.maximum(x_hi - x_lo, jnp.asarray(1.0e-6, dtype=dtype))
    weight = jnp.clip((target_log_p[:, None] - x_lo) / denom, 0.0, 1.0)

    out: dict[str, jax.Array] = {}
    for key, val in fields.items():
        val_asc = jnp.asarray(val, dtype=dtype)[..., ::-1, :]
        y_lo = jnp.take_along_axis(val_asc, idx_lo, axis=-2)
        y_hi = jnp.take_along_axis(val_asc, idx_hi, axis=-2)
        out[key] = y_lo + weight * (y_hi - y_lo)
    return out


def observe_state_on_pressure_levels(
    state: Any,
    static_fields: Any,
    target_levels_pa: jax.Array,
) -> dict[str, jax.Array]:
    """Differentiable observation operator mapping WRF-JAX state to isobaric levels.

    Performs exact horizontal/vertical destaggering, converts WRF perturbation
    potential temperature ``t_2`` to physical temperature ``T`` (K) and total
    geopotential ``ph_2 + phb`` to geopotential height ``Z`` (m), and applies
    pure-JAX vectorized log-pressure vertical interpolation.

    Args:
        state: ``ModelState``, dict, or dataclass containing WRF prognostic fields.
        static_fields: Dict or ``RuntimeAssembly`` containing base-state fields
            (``pb``, ``phb``, ``mub``, ``znu``, ``p_top``).
        target_levels_pa: 1D array of target pressure levels in Pascals
            (e.g., ``jnp.array([85000.0, 50000.0, 30000.0])``).

    Returns:
        Dictionary ``{"u", "v", "t", "qv", "z"}`` where each array has shape
        ``(..., nx, len(target_levels_pa), ny)``.
    """
    state_dict = _state_to_dict(state)
    static_dict = _static_to_dict(static_fields)

    t_raw = _get_field(state_dict, static_dict, ("t_2", "t", "t_1"))
    if t_raw is None:
        raise KeyError("state must provide potential temperature perturbation ('t_2' or 't')")
    t_pert = jnp.asarray(t_raw)
    dtype = t_pert.dtype
    nx_m, nz, ny_m = t_pert.shape[-3], t_pert.shape[-2], t_pert.shape[-1]

    u_raw = _get_field(state_dict, static_dict, ("u_2", "u", "u_1"))
    v_raw = _get_field(state_dict, static_dict, ("v_2", "v", "v_1"))
    u_m = _destagger_u(u_raw, nx_m, ny_m).astype(dtype) if u_raw is not None else jnp.zeros_like(t_pert)
    v_m = _destagger_v(v_raw, nx_m, ny_m).astype(dtype) if v_raw is not None else jnp.zeros_like(t_pert)

    qv = _match_spatial_shape(
        _get_moist_species(state_dict, static_dict, "qvapor", 1, t_pert).astype(dtype),
        nx_m,
        nz,
        ny_m,
    )

    p_tot = _compute_total_pressure(state_dict, static_dict, t_pert)
    t_k = (t_pert + jnp.asarray(T0, dtype=dtype)) * (
        (p_tot / jnp.asarray(P00, dtype=dtype)) ** jnp.asarray(R_D / CP, dtype=dtype)
    )

    ph_pert = _get_field(state_dict, static_dict, ("ph_2", "ph", "ph_1"))
    phb = _get_field(state_dict, static_dict, ("phb",), prefer_static=True)
    if ph_pert is not None and phb is not None:
        ph_tot = jnp.asarray(ph_pert, dtype=dtype) + jnp.asarray(phb, dtype=dtype)
        z_m = _match_spatial_shape(_destagger_z(ph_tot, nz), nx_m, nz, ny_m) / jnp.asarray(G, dtype=dtype)
    elif phb is not None:
        z_m = _match_spatial_shape(_destagger_z(jnp.asarray(phb, dtype=dtype), nz), nx_m, nz, ny_m) / jnp.asarray(G, dtype=dtype)
    elif ph_pert is not None:
        z_m = _match_spatial_shape(_destagger_z(jnp.asarray(ph_pert, dtype=dtype), nz), nx_m, nz, ny_m) / jnp.asarray(G, dtype=dtype)
    else:
        # Hypsometric fallback: Z ~ (R_d * T / g) * ln(p0 / p)
        z_m = (jnp.asarray(R_D / G, dtype=dtype) * t_k) * jnp.log(
            jnp.asarray(P00, dtype=dtype) / p_tot
        )

    mass_fields = {
        "u": u_m,
        "v": v_m,
        "t": t_k,
        "qv": qv,
        "z": z_m,
    }
    return _log_pressure_interp(p_tot, mass_fields, target_levels_pa)


def observe_radar_reflectivity_dbz(
    state: Any,
    static_fields: Any,
    eps: float = 1.0e-3,
) -> jax.Array:
    """Differentiable 10 cm S-band Thompson Rayleigh radar reflectivity (dBZ).

    Computes equivalent reflectivity factor ``Z_e = Z_rain + Z_snow + Z_graupel``
    (in ``mm^6 m^-3``) using Thompson microphysics bulk densities and exponential
    PSD parameters, with:
    - ``softplus`` smooth non-negative hydrometeor floor (``q_scale = 1e-7``)
      preventing NaN gradients at ``q <= 0`` (including ``q = 0`` and ``q = -1e-9``),
    - smooth ``sigmoid`` melting-layer dielectric transition around ``273.15 K``,
    - ``softplus`` lower floor ``eps`` (default ``1e-3`` -> clear air ``< 0 dBZ``).

    Args:
        state: ``ModelState``, dict, or dataclass containing WRF prognostic fields.
        static_fields: Dict or ``RuntimeAssembly`` containing base-state fields.
        eps: Smooth lower floor on linear reflectivity factor ``Z_e`` (``mm^6 m^-3``).

    Returns:
        3D (or batched) reflectivity array in dBZ of shape ``(..., nx, nz, ny)``.
    """
    state_dict = _state_to_dict(state)
    static_dict = _static_to_dict(static_fields)

    t_raw = _get_field(state_dict, static_dict, ("t_2", "t", "t_1"))
    if t_raw is None:
        raise KeyError("state must provide potential temperature perturbation ('t_2' or 't')")
    t_pert = jnp.asarray(t_raw)
    dtype = t_pert.dtype
    nx_m, nz, ny_m = t_pert.shape[-3], t_pert.shape[-2], t_pert.shape[-1]

    p_tot = _compute_total_pressure(state_dict, static_dict, t_pert)
    t_k = (t_pert + jnp.asarray(T0, dtype=dtype)) * (
        (p_tot / jnp.asarray(P00, dtype=dtype)) ** jnp.asarray(R_D / CP, dtype=dtype)
    )

    qv = _match_spatial_shape(
        _get_moist_species(state_dict, static_dict, "qvapor", 1, t_pert).astype(dtype),
        nx_m,
        nz,
        ny_m,
    )
    qrain = _match_spatial_shape(
        _get_moist_species(state_dict, static_dict, "qrain", 3, t_pert).astype(dtype),
        nx_m,
        nz,
        ny_m,
    )
    qsnow = _match_spatial_shape(
        _get_moist_species(state_dict, static_dict, "qsnow", 5, t_pert).astype(dtype),
        nx_m,
        nz,
        ny_m,
    )
    qgraup = _match_spatial_shape(
        _get_moist_species(state_dict, static_dict, "qgraup", 6, t_pert).astype(dtype),
        nx_m,
        nz,
        ny_m,
    )

    # Air density rho (kg m^-3): prefer state["rho"], else 1/(al+alb), else ideal gas.
    rho_raw = _get_field(state_dict, static_dict, ("rho",))
    if rho_raw is not None:
        rho = jnp.maximum(
            _match_spatial_shape(jnp.asarray(rho_raw, dtype=dtype), nx_m, nz, ny_m),
            jnp.asarray(1.0e-3, dtype=dtype),
        )
    else:
        al = _get_field(state_dict, static_dict, ("al",))
        alb = _get_field(state_dict, static_dict, ("alb",), prefer_static=True)
        if al is not None and alb is not None:
            alpha_tot = _match_spatial_shape(
                jnp.asarray(al, dtype=dtype) + jnp.asarray(alb, dtype=dtype),
                nx_m,
                nz,
                ny_m,
            )
            rho = 1.0 / jnp.maximum(alpha_tot, jnp.asarray(1.0e-3, dtype=dtype))
        else:
            qv_pos = jax.nn.softplus(qv / jnp.asarray(1.0e-5, dtype=dtype)) * jnp.asarray(1.0e-5, dtype=dtype)
            t_v = jnp.maximum(t_k, jnp.asarray(100.0, dtype=dtype)) * (
                1.0 + jnp.asarray(R_V / R_D - 1.0, dtype=dtype) * qv_pos
            )
            rho = p_tot / (jnp.asarray(R_D, dtype=dtype) * t_v)

    # Smooth non-negative hydrometeor mixing ratios (strictly > 0 with finite C^inf grads).
    q_scale = jnp.asarray(_Q_SOFTPLUS_SCALE, dtype=dtype)
    qr_pos = jax.nn.softplus(qrain / q_scale) * q_scale
    qs_pos = jax.nn.softplus(qsnow / q_scale) * q_scale
    qg_pos = jax.nn.softplus(qgraup / q_scale) * q_scale

    # Smooth melting-layer dielectric factor transition around 273.15 K.
    w_melt = jax.nn.sigmoid(
        (t_k - jnp.asarray(_T_MELT, dtype=dtype)) / jnp.asarray(_MELT_WIDTH_K, dtype=dtype)
    )
    k_ratio = jnp.asarray(_K_ICE_TO_WATER, dtype=dtype)
    k_eff = k_ratio + (jnp.asarray(1.0, dtype=dtype) - k_ratio) * w_melt

    exp_175 = jnp.asarray(1.75, dtype=dtype)
    z_rain = jnp.asarray(_C_RAIN, dtype=dtype) * ((rho * qr_pos) ** exp_175)
    z_snow = k_eff * jnp.asarray(_C_SNOW_BASE, dtype=dtype) * ((rho * qs_pos) ** exp_175)
    z_graup = k_eff * jnp.asarray(_C_GRAUP_BASE, dtype=dtype) * ((rho * qg_pos) ** exp_175)

    z_e = z_rain + z_snow + z_graup
    eps_arr = jnp.asarray(max(float(eps), 1.0e-12), dtype=dtype)
    z_e_safe = jax.nn.softplus(z_e / eps_arr) * eps_arr
    dbz = jnp.asarray(10.0, dtype=dtype) * jnp.log10(z_e_safe)
    return dbz


def observe_composite_reflectivity_dbz(
    state: Any,
    static_fields: Any,
    eps: float = 1.0e-3,
    beta: float = 2.0,
) -> jax.Array:
    """Smooth column-maximum composite reflectivity (dBZ) via ``logsumexp``.

    Matches HRRR ``REFC:entire atmosphere`` with smooth differentiability over
    the vertical axis ``-2``.

    Returns:
        2D (or batched) composite reflectivity array of shape ``(..., nx, ny)``.
    """
    dbz_3d = observe_radar_reflectivity_dbz(state, static_fields, eps=eps)
    beta_arr = jnp.asarray(beta, dtype=dbz_3d.dtype)
    return jax.scipy.special.logsumexp(beta_arr * dbz_3d, axis=-2) / beta_arr


__all__ = [
    "CP",
    "G",
    "P00",
    "R_D",
    "R_V",
    "T0",
    "observe_composite_reflectivity_dbz",
    "observe_radar_reflectivity_dbz",
    "observe_state_on_pressure_levels",
]
