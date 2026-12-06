"""Differentiable 3D radar observation operators on height levels above the radar.

Both operators return arrays of shape ``(nx, ny, n_heights)`` on the model's mass
columns, matching observations gridded by ``scripts/stage_m2c_radar3d.py``:

* ``observe_reflectivity_on_heights``: Thompson Rayleigh reflectivity (dBZ, the same
  operator as the composite) linearly interpolated in height,
* ``observe_radial_velocity``: ``(u dx + v dy + (w - v_t) dz) / r`` toward the radar,
  with rain terminal velocity ``v_t = 5.40 (p0/p)^0.4 (rho q_r)^0.125`` (Sun and
  Crook 1997, as in WRFDA). The case builder's Mercator grid makes model winds
  earth-relative.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from wrf_jax.da.obs_operators import (
    G,
    P00,
    _compute_total_pressure,
    _get_field,
    _static_to_dict,
    _state_to_dict,
    observe_radar_reflectivity_dbz,
)

EARTH_RADIUS_M = 6.370e6


def _mass_height_msl(state_dict, static_dict, dtype) -> jax.Array:
    ph = jnp.asarray(_get_field(state_dict, static_dict, ("ph_2", "ph")), dtype=dtype)
    phb = jnp.asarray(_get_field(state_dict, static_dict, ("phb",), prefer_static=True), dtype=dtype)
    z_w = (ph + phb) / jnp.asarray(G, dtype=dtype)
    return 0.5 * (z_w[:, 1:, :] + z_w[:, :-1, :])


def _interp_columns(field: jax.Array, z: jax.Array, heights: jax.Array) -> jax.Array:
    """Linearly interpolate ``(nx, nz, ny)`` columns to ``heights``; returns ``(nx, ny, H)``."""
    cols_f = jnp.moveaxis(field, 1, -1)
    cols_z = jnp.moveaxis(z, 1, -1)
    interp = jax.vmap(jax.vmap(lambda zp, fp: jnp.interp(heights, zp, fp)))
    return interp(cols_z, cols_f)


def observe_reflectivity_on_heights(state: Any, static_fields: Any, heights_above_radar: jax.Array,
                                    radar_altitude_m: float, eps: float = 1.0e-3) -> jax.Array:
    state_dict = _state_to_dict(state)
    static_dict = _static_to_dict(static_fields)
    dbz = observe_radar_reflectivity_dbz(state, static_fields, eps=eps)
    z = _mass_height_msl(state_dict, static_dict, dbz.dtype) - jnp.asarray(radar_altitude_m, dtype=dbz.dtype)
    return _interp_columns(dbz, z, jnp.asarray(heights_above_radar, dtype=dbz.dtype))


def observe_radial_velocity(state: Any, static_fields: Any, heights_above_radar: jax.Array,
                            radar_lat: float, radar_lon: float, radar_altitude_m: float,
                            lat2d: jax.Array, lon2d: jax.Array) -> jax.Array:
    """Radial velocity toward/away from the radar (positive away), ``(nx, ny, H)``.

    ``lat2d``/``lon2d`` are in the fields' ``(nx, ny)`` layout (the transpose of
    ``extract_lat_lon_2d``'s ``(ny, nx)`` output).
    """
    state_dict = _state_to_dict(state)
    static_dict = _static_to_dict(static_fields)
    u = jnp.asarray(_get_field(state_dict, static_dict, ("u_2", "u")))
    dtype = u.dtype
    v = jnp.asarray(_get_field(state_dict, static_dict, ("v_2", "v")), dtype=dtype)
    w = jnp.asarray(_get_field(state_dict, static_dict, ("w_2", "w")), dtype=dtype)
    # Arrays share the padded staggered memory shape; the last mass row/column is padding.
    u_m = 0.5 * (u + jnp.roll(u, -1, axis=0))
    v_m = 0.5 * (v + jnp.roll(v, -1, axis=2))
    w_m = 0.5 * (w[:, :-1] + w[:, 1:])

    t_pert = jnp.asarray(_get_field(state_dict, static_dict, ("t_2", "t", "t_1")), dtype=dtype)
    p = _compute_total_pressure(state_dict, static_dict, t_pert)
    moist = state_dict.get("moist")
    qr = jnp.maximum(jnp.asarray(moist[..., 3] if moist is not None else state_dict["qrain"], dtype=dtype), 0.0)
    al = _get_field(state_dict, static_dict, ("al",))
    alb = _get_field(state_dict, static_dict, ("alb",), prefer_static=True)
    rho = 1.0 / jnp.maximum(jnp.asarray(al, dtype=dtype) + jnp.asarray(alb, dtype=dtype), 1.0e-3)
    # Smooth (rho qr)^0.125, finite derivative at qr = 0.
    rq = jax.nn.softplus(rho * qr / 1.0e-7) * 1.0e-7
    vt = 5.40 * (jnp.asarray(P00, dtype=dtype) / p) ** 0.4 * rq ** 0.125

    z = _mass_height_msl(state_dict, static_dict, dtype) - jnp.asarray(radar_altitude_m, dtype=dtype)
    h = jnp.asarray(heights_above_radar, dtype=dtype)
    u_h = _interp_columns(u_m, z, h)
    v_h = _interp_columns(v_m, z, h)
    w_h = _interp_columns(w_m - vt, z, h)

    lat0 = jnp.deg2rad(jnp.asarray(radar_lat, dtype=dtype))
    dx = EARTH_RADIUS_M * jnp.cos(lat0) * jnp.deg2rad(jnp.asarray(lon2d, dtype=dtype) - radar_lon)
    dy = EARTH_RADIUS_M * jnp.deg2rad(jnp.asarray(lat2d, dtype=dtype) - radar_lat)
    dx, dy = dx[..., None], dy[..., None]
    dz = h[None, None, :]
    r = jnp.sqrt(dx * dx + dy * dy + dz * dz)
    return (u_h * dx + v_h * dy + w_h * dz) / jnp.maximum(r, 1.0)


__all__ = ["observe_radial_velocity", "observe_reflectivity_on_heights"]
