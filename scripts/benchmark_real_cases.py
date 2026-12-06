#!/usr/bin/env python3
"""Run paired, radar-assimilating WRF-ARW hindcasts with a held-out NEXRAD scan.

All four methods receive the same ERA5-derived background and boundary conditions.
The analysis methods adjust rainwater in the same vertical control basis. MesoDiff
minimizes the two-time observation cost through the nonlinear WRF rollout and its
discrete adjoint. The forecast uses the same dynamics with no further nudging.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.ndimage import uniform_filter
import xarray as xr

from wrf_jax.core.state import ModelState
from wrf_jax.differentiable.scaled_linear import rescale_adjoint, rescale_tangent
from wrf_jax.da.diagnostics import (
    compute_cold_pool_and_downburst,
    compute_conservation_diagnostics,
    compute_ke_spectra,
    compute_surface_and_mslp,
    compute_updraft_helicity_and_vorticity,
    export_spatial_2d,
    extract_lat_lon_2d,
    normalize_lon_180,
)
from wrf_jax.da.obs_operators import observe_composite_reflectivity_dbz
from wrf_jax.da.oi import _gaussian_blur_1d_symmetric
from wrf_jax.da.radar3d import observe_radial_velocity, observe_reflectivity_on_heights
from wrf_jax.da.train_da import extract_static_fields
from wrf_jax.data.wrf_case_builder import build_case_from_era5, build_synthetic_era5_dataset
from wrf_jax.differentiable.rollout import init_state_from_assembly, make_differentiable_step
from wrf_jax.runtime import assemble_runtime


@dataclass(frozen=True)
class Case:
    name: str
    subdir: str
    center: tuple[float, float]
    first_scan: str
    sites: tuple[str, ...]


CASES = {
    "great_plains": Case("Great Plains tornado outbreak", "great_plains", (36.55, -96.16),
                        "2024-05-07T02:05:00", ("KINX", "KVNX", "KTLX")),
    "milton": Case("Hurricane Milton landfall", "milton", (27.40, -82.60),
                   "2024-10-10T00:15:00", ("KTBW", "KMLB")),
    "case3": Case("Houston derecho", "houston_derecho", (29.75, -95.37),
                  "2024-05-16T23:30:00", ("KHGX",)),
}
METHODS = ("unassimilated", "static_nudging", "oi", "unrolled_var", "mesodiff_inc4dvar")
METHOD_TAGS = dict(zip(METHODS, ("noda", "nudging", "oi", "mesodiff", "mesodiff_inc"), strict=True))
RAIN_SCALE = 1.0e-4
RADAR_ERROR_DBZ = 8.0
# Fixed a priori for the 3D radar observations (shared by every method that uses them).
RADAR3D_ERROR_DBZ = 8.0
RADIAL_VELOCITY_ERROR = 3.0
# Radial velocities departing from the unassimilated background by more than this many
# errors are rejected (WRFDA check_max_iv with max_error_rv = 5 in the baseline).
VR_BACKGROUND_CHECK = 5.0
ICE_OFFSET = 1.0e-4  # kg/kg, offset of the snow/graupel log transform


@dataclass(frozen=True)
class Radar:
    """Observation vector ``dbz`` (composite dBZ, or a flattened 3D vector) with its mask and error."""
    dbz: jax.Array
    mask: jax.Array
    provenance: list[dict[str, str]]
    err: float | jax.Array = RADAR_ERROR_DBZ


@dataclass(frozen=True)
class Radar3D:
    """Primary-site volume superobbed to model columns, ``(nx, ny, H)`` per field."""
    dbz: jax.Array
    dbz_mask: jax.Array
    vr: jax.Array
    vr_mask: jax.Array
    heights: np.ndarray
    site: tuple[float, float, float]  # radar latitude, longitude, altitude (m)
    provenance: list[dict[str, str]]

    def as_vector(self) -> Radar:
        values = jnp.concatenate([self.dbz.ravel(), self.vr.ravel()])
        mask = jnp.concatenate([self.dbz_mask.ravel(), self.vr_mask.ravel()])
        err = jnp.concatenate([jnp.full(self.dbz.size, RADAR3D_ERROR_DBZ, jnp.float32),
                               jnp.full(self.vr.size, RADIAL_VELOCITY_ERROR, jnp.float32)])
        return Radar(jnp.where(mask, values, 0.0), mask, self.provenance, err)


def _iso(time: datetime) -> str:
    return time.isoformat() + "Z"


def _time(s: str) -> datetime:
    time = datetime.fromisoformat(s.removesuffix("Z"))
    return time.astimezone(timezone.utc).replace(tzinfo=None) if time.tzinfo else time


def _background_ds(
    case: Case, data_dir: Path, start: datetime, offline: bool
) -> tuple[xr.Dataset, dict]:
    lat, lon = case.center
    lat_bounds = (lat - 1.5, lat + 1.5)
    lon = lon % 360
    lon_bounds = (lon - 1.5, lon + 1.5)
    if offline:
        source = build_synthetic_era5_dataset(
            start_time=start.isoformat(), end_time=(start + timedelta(hours=6)).isoformat(),
            lat_bounds=lat_bounds, lon_bounds=lon_bounds,
        )
        provenance = {"source": "synthetic (smoke test)"}
    else:
        candidates = sorted(data_dir.glob("era5_37lvl*.nc"))
        if not candidates:
            raise FileNotFoundError(f"No staged 37-level ERA5 in {data_dir}")
        eligible = []
        for path in candidates:
            with xr.open_dataset(path) as candidate:
                if candidate.sizes["level"] != 37:
                    continue
                times = np.asarray(candidate["time"].values, dtype="datetime64[s]")
                before = np.flatnonzero(times <= np.datetime64(start, "s"))
                if before.size:
                    eligible.append((times[before[-1]], path, int(before[-1])))
        if not eligible:
            raise ValueError(f"No 37-level ERA5 state at or before {_iso(start)} in {data_dir}")
        base_time, path, index = max(eligible)
        with xr.open_dataset(path) as original:
            source = original.isel(time=[index]).load()
        provenance = {"source": path.name, "sha256": sha256(path.read_bytes()).hexdigest(),
                      "valid_time_utc": str(base_time) + "Z"}
    lat_coord = np.asarray(source["latitude"])
    lon_coord = np.asarray(source["longitude"]) % 360
    source = source.assign_coords(longitude=lon_coord)
    source = source.isel(latitude=np.flatnonzero((lat_coord >= lat_bounds[0]) & (lat_coord <= lat_bounds[1])),
                         longitude=np.flatnonzero((lon_coord >= lon_bounds[0]) & (lon_coord <= lon_bounds[1])))
    if min(source.sizes["latitude"], source.sizes["longitude"]) < 3:
        raise ValueError(f"ERA5 does not cover the case center {case.center}")
    source = source.isel(time=[0, 0]).assign_coords(time=[
        np.datetime64(start, "s"), np.datetime64(start + timedelta(hours=1), "s"),
    ])
    return source, provenance


def _radar_path(data_dir: Path, site: str, nominal_time: datetime) -> Path:
    return data_dir / f"nexrad_{site}_{nominal_time:%Y%m%dT%H%MZ}.nc"


def _observed_times(case: Case, data_dir: Path, nominal: list[datetime], dt: int):
    ends = []
    previous = None
    for stamp in nominal:
        path = _radar_path(data_dir, case.sites[0], stamp)
        with xr.open_dataset(path) as scan:
            start = _time(scan.attrs["scan_start_utc"])
            end = _time(scan.attrs["scan_time_utc"])
        if start > end or (previous is not None and start <= previous):
            raise ValueError(f"Radar volume overlaps a preceding scan in {path}")
        if abs((end - stamp).total_seconds()) > 480:
            raise ValueError(f"Radar volume is too far from the requested nominal time in {path}")
        ends.append(end)
        previous = end
    n_assim = ceil((ends[1] - ends[0]).total_seconds() / dt)
    n_total = ceil((ends[2] - ends[0]).total_seconds() / dt)
    return ends[0], n_assim, n_total - n_assim


def _radar_scan(
    case: Case,
    data_dir: Path,
    stamp: datetime,
    lat: np.ndarray,
    lon: np.ndarray,
    interior: np.ndarray,
    *, offline: bool,
) -> Radar:
    """Select distinct, admissible volumes and sample only covered grid cells."""
    from scipy.interpolate import RegularGridInterpolator

    if offline:
        y, x = np.indices(lat.shape)
        shift = (stamp.minute % 10) / 10
        dbz = 49 * np.exp(-(((x - lat.shape[1] * (0.42 + 0.08 * shift)) / 5) ** 2
                            + ((y - lat.shape[0] / 2) / 5) ** 2))
        return Radar(jnp.asarray(dbz.T, dtype=jnp.float32), jnp.asarray(interior),
                     [{"source": "synthetic (smoke test)", "scan_time_utc": _iso(stamp)}])

    site = case.sites[0]
    path = _radar_path(data_dir, site, stamp)
    with xr.open_dataset(path) as radar:
        source = radar.attrs["source"]
        if not any(bucket in source for bucket in ("unidata-nexrad-level2", "gcp-public-data-nexrad-l2")):
            raise ValueError(f"Missing NEXRAD archive provenance in {path}")
        provenance = {key: radar.attrs[key] for key in ("scan_start_utc", "scan_time_utc")}
        radar = radar.assign_coords(longitude=normalize_lon_180(radar["longitude"].values))
        radar = radar.sortby(["latitude", "longitude"])
        field = radar["dbz"].transpose("latitude", "longitude")
        values = np.asarray(field, dtype=np.float32)
        if "valid" in radar:
            values = np.where(radar["valid"].transpose("latitude", "longitude"), values, np.nan)
        elif not np.isnan(values).any():
            raise ValueError(f"Radar has no explicit coverage mask in {path}")
        sampler = RegularGridInterpolator(
            (radar["latitude"].values, radar["longitude"].values), values,
            method="nearest", bounds_error=False, fill_value=np.nan,
        )
        sampled = sampler((lat, lon)).T
    provenance.update(site=site, source=source, cache_file=path.name,
                      sha256=sha256(path.read_bytes()).hexdigest())
    mask = np.isfinite(sampled) & interior
    if mask.sum() < max(10, int(0.05 * interior.sum())):
        raise ValueError(f"{case.name} has insufficient observed grid cells at {_iso(stamp)}")
    return Radar(jnp.asarray(np.nan_to_num(sampled, nan=0.0)), jnp.asarray(mask), [provenance])


def _radar3d_scan(case: Case, data_dir: Path, stamp: datetime, lat: np.ndarray, lon: np.ndarray,
                  interior: np.ndarray, dx: float, *, offline: bool) -> Radar3D:
    """Superob the gridded 3D volume (``stage_m2c_radar3d.py``) onto model mass columns.

    Each observation bin goes to the nearest model column within ``0.75 dx``;
    reflectivity is averaged in linear Z and radial velocity arithmetically,
    both weighted by the gate counts. ``lat``/``lon`` are in ``(ny, nx)`` layout.
    """
    lat_m, lon_m = np.asarray(lat).T, normalize_lon_180(np.asarray(lon)).T  # (nx, ny)
    nx, ny = lat_m.shape
    if offline:
        heights = np.arange(1000.0, 10001.0, 1000.0)
        x, y = np.indices((nx, ny))
        shift = (stamp.minute % 10) / 10
        core = np.exp(-(((x - nx * (0.42 + 0.08 * shift)) / 5) ** 2 + ((y - ny / 2) / 5) ** 2))
        dbz = 49 * core[..., None] * np.exp(-heights / 6000.0)[None, None, :] - 5.0
        site = (float(lat_m.mean()), float(lon_m.mean()), 300.0)
        ex = np.cos(np.deg2rad(site[0])) * (lon_m - site[1])
        ey = lat_m - site[0]
        r = np.hypot(ex, ey) + 1e-6
        vr = np.broadcast_to((8.0 * ex / r)[..., None], dbz.shape)
        mask = np.broadcast_to(interior[..., None], dbz.shape)
        return Radar3D(jnp.asarray(dbz, jnp.float32), jnp.asarray(mask), jnp.asarray(vr, jnp.float32),
                       jnp.asarray(mask & (dbz > 5)), heights, site,
                       [{"source": "synthetic (smoke test)", "scan_time_utc": _iso(stamp)}])
    from scipy.spatial import cKDTree

    path = _radar_path(data_dir, case.sites[0], stamp)
    with xr.open_dataset(path) as ds:
        if "dbz3d" not in ds:
            raise ValueError(f"No 3D radar fields in {path}; run scripts/stage_m2c_radar3d.py")
        heights = np.asarray(ds["height"].values, dtype=np.float64)
        site = (float(ds.attrs["radar_latitude"]), float(ds.attrs["radar_longitude"]),
                float(ds.attrs["radar_altitude_m"]))
        olat = np.asarray(ds["latitude"].values)
        olon = normalize_lon_180(np.asarray(ds["longitude"].values))
        fields = {k: np.asarray(ds[k].transpose("latitude", "longitude", "height").values, dtype=np.float64)
                  for k in ("dbz3d", "vr3d", "dbz3d_count", "vr3d_count")}
        provenance = {key: ds.attrs[key] for key in ("scan_start_utc", "scan_time_utc")}
        provenance.update(site=case.sites[0], source=ds.attrs["source"], cache_file=path.name,
                          sha256=sha256(path.read_bytes()).hexdigest())
    coslat = np.cos(np.deg2rad(site[0]))
    km = 111.195
    tree = cKDTree(np.column_stack([lat_m.ravel() * km, lon_m.ravel() * km * coslat]))
    glat, glon = np.meshgrid(olat, olon, indexing="ij")
    dist, cell = tree.query(np.column_stack([glat.ravel() * km, glon.ravel() * km * coslat]))
    keep = dist <= 0.75 * dx / 1000.0
    cell = cell[keep]
    H = heights.size

    def accumulate(values, counts):
        v = values.reshape(-1, H)[keep]
        n = np.where(np.isfinite(v), counts.reshape(-1, H)[keep], 0.0)
        total = np.zeros((nx * ny, H)); weight = np.zeros((nx * ny, H))
        np.add.at(total, cell, np.nan_to_num(v) * n)
        np.add.at(weight, cell, n)
        return total.reshape(nx, ny, H), weight.reshape(nx, ny, H)

    zlin, zw = accumulate(10.0 ** (fields["dbz3d"] / 10.0), fields["dbz3d_count"])
    vsum, vw = accumulate(fields["vr3d"], fields["vr3d_count"])
    dbz_mask = (zw > 0) & interior[..., None]
    vr_mask = (vw > 0) & interior[..., None]
    dbz = np.where(dbz_mask, 10.0 * np.log10(np.maximum(zlin / np.maximum(zw, 1), 1e-30)), 0.0)
    dbz = np.maximum(dbz, -32.0)
    vr = np.where(vr_mask, vsum / np.maximum(vw, 1), 0.0)
    return Radar3D(jnp.asarray(dbz, jnp.float32), jnp.asarray(dbz_mask), jnp.asarray(vr, jnp.float32),
                   jnp.asarray(vr_mask), heights, site, [provenance])


def _radar3d_operator(static: dict, obs: Radar3D, lat: np.ndarray, lon: np.ndarray):
    """``(dbz (nx, ny, H), vr (nx, ny, H))`` model equivalents of ``obs``."""
    lat_m = jnp.asarray(np.asarray(lat).T)
    lon_m = jnp.asarray(normalize_lon_180(np.asarray(lon)).T)
    heights = jnp.asarray(obs.heights, jnp.float32)
    rlat, rlon, alt = obs.site

    def observe(s):
        return (observe_reflectivity_on_heights(s, static, heights, alt),
                observe_radial_velocity(s, static, heights, rlat, rlon, alt, lat_m, lon_m))

    return observe


def _radar3d_scores(observe, state, obs: Radar3D) -> dict[str, float | None]:
    dbz, vr = (np.asarray(x) for x in observe(state))
    scores = {}
    for key, pred, o, m in (("dbz3d", dbz, obs.dbz, obs.dbz_mask), ("vr3d", vr, obs.vr, obs.vr_mask)):
        o, m = np.asarray(o), np.asarray(m)
        scores[f"{key}_rmse"] = float(np.sqrt(np.mean((pred[m] - o[m]) ** 2))) if m.any() else None
        scores[f"{key}_n"] = int(m.sum())
    m = np.asarray(obs.dbz_mask)
    for threshold in (20, 35):
        pe, oe = (dbz >= threshold) & m, (np.asarray(obs.dbz) >= threshold) & m
        union = int(np.sum(pe | oe))
        scores[f"dbz3d_csi_{threshold}dbz"] = float(np.sum(pe & oe) / union) if union else None
    return scores


def _replace_rain(state: ModelState, rain: jax.Array) -> ModelState:
    fields = state.as_dict()
    rain = jnp.asarray(rain, dtype=fields["moist"].dtype)
    updates = {"moist": fields["moist"].at[..., 3].set(rain)}
    if "qrain" in fields:
        updates["qrain"] = rain
    return state.with_arrays(updates)


def _hrrr_context(data_dir: Path, lat: np.ndarray, lon: np.ndarray) -> tuple[dict, dict]:
    from scipy.spatial import cKDTree

    paths = sorted(data_dir.glob("hrrr_*_f00_*.nc"))
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one staged HRRR surface analysis in {data_dir}")
    path = paths[0]
    with xr.open_dataset(path, decode_timedelta=False) as ds:
        source = ds.attrs["source"]
        if not any(bucket in source for bucket in ("noaa-hrrr-bdp-pds", "high-resolution-rapid-refresh")):
            raise ValueError(f"Missing NOAA HRRR archive provenance in {path}")
        src_lat, src_lon = xr.broadcast(ds["latitude"], ds["longitude"])
        coords = np.column_stack((src_lat.values.ravel(), normalize_lon_180(src_lon.values).ravel()))
        valid = np.all(np.isfinite(coords), axis=1)
        dist, idx = cKDTree(coords[valid]).query(np.column_stack((lat.ravel(), lon.ravel())))
        masks = dist.reshape(lat.shape) <= 0.065
        fields = {}
        for name in ("refc", "t2m", "u10", "v10", "sp"):
            val = np.asarray(ds[name].squeeze().transpose(*src_lat.dims)).ravel()[valid][idx]
            fields[f"hrrr_{name}"] = np.where(masks, val.reshape(lat.shape), np.nan).astype(np.float32)
        stamp = np.asarray(ds["valid_time"].values, dtype="datetime64[s]").item()
    return fields, {"source": source, "valid_time_utc": _iso(stamp),
                    "cache_file": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}


def _rain_basis(state: ModelState, static: dict, interior: np.ndarray) -> jax.Array:
    full_height = (state.as_dict()["ph_2"] + static["phb"]) / 9.81
    agl = 0.5 * (full_height[:, 1:, :] + full_height[:, :-1, :]) - full_height[:, :1, :]
    return jnp.exp(-0.5 * ((agl - 1500.0) / 1000.0) ** 2) * jnp.asarray(interior[:, None, :])


def _control_state(state: ModelState, control: jax.Array, basis: jax.Array) -> ModelState:
    prior = state.as_dict()["moist"][..., 3]
    return _replace_rain(state, prior * jnp.exp(jnp.clip(control, -6, 6)[:, None, :] * basis))


@dataclass(frozen=True)
class ControlSpace:
    """Analysis control shared by 3D-OI and incremental 4D-Var.

    ``z`` has shape ``(variables, nx, ny, layers)``. Each variable's increment is a
    sum of fixed vertical Gaussian layers above ground, inside the scored interior:

    * ``rain``: log multiplier of rainwater (``qr * exp(z)``, layer coefficients clipped to +-6),
    * ``qv``: bounded log multiplier of water vapour (``qv * exp(0.15 tanh z)``),
    * ``theta``: bounded potential-temperature increment (``1.5 K * tanh z``),
    * ``u``, ``v``: wind increments in m/s, averaged from mass columns to the staggered faces,
    * ``snow``, ``graupel``: offset-log multipliers ``q -> max((q + q0) exp(z) - q0, 0)`` with
      ``q0 = 1e-4 kg/kg``, so the increment can create ice where the background has none
      without changing the background itself (coefficients clipped to +-6).

    The background error covariance is ``B = diag(std^2) S S`` with ``S`` the same
    symmetric Gaussian horizontal filter as the original 3D-OI; ``rain`` keeps its
    original standard deviation of 2.
    """

    names: tuple[str, ...]
    basis: jax.Array  # (nx, nz, ny, layers)
    stds: tuple[float, ...]

    def zeros(self) -> jax.Array:
        nx, _, ny, layers = self.basis.shape
        return jnp.zeros((len(self.names), nx, ny, layers), dtype=self.basis.dtype)

    def apply(self, state: ModelState, z: jax.Array) -> ModelState:
        fields = state.as_dict()
        moist = fields["moist"]
        updates = {}
        for i, name in enumerate(self.names):
            coeff = jnp.clip(z[i], -6, 6) if name in ("rain", "snow", "graupel") else z[i]
            profile = jnp.einsum("xyl,xzyl->xzy", coeff, self.basis).astype(moist.dtype)
            if name == "rain":
                moist = moist.at[..., 3].set(moist[..., 3] * jnp.exp(profile))
            elif name == "qv":
                moist = moist.at[..., 1].set(moist[..., 1] * jnp.exp(0.15 * jnp.tanh(profile)))
            elif name == "theta":
                theta = updates.get("t_2", fields["t_2"])
                updates["t_2"] = theta + (1.5 * jnp.tanh(profile)).astype(theta.dtype)
            elif name in ("snow", "graupel"):
                k = 5 if name == "snow" else 6
                q0 = jnp.asarray(ICE_OFFSET, moist.dtype)
                moist = moist.at[..., k].set(jnp.maximum((moist[..., k] + q0) * jnp.exp(profile) - q0, 0.0))
            elif name in ("u", "v"):
                key, axis = ("u_2", 0) if name == "u" else ("v_2", 2)
                wind = fields[key]
                # Face i lies between mass columns i-1 and i; the basis vanishes near the edges.
                updates[key] = wind + (0.5 * (profile + jnp.roll(profile, 1, axis=axis))).astype(wind.dtype)
            else:
                raise ValueError(f"unknown control variable {name!r}")
        updates["moist"] = moist
        if "qrain" in fields:
            updates["qrain"] = moist[..., 3]
        for alias, k in (("qvapor", 1), ("qsnow", 5), ("qgraup", 6)):
            if alias in fields:
                updates[alias] = moist[..., k]
        return state.with_arrays(updates)

    def sqrt_b(self, v: jax.Array) -> jax.Array:
        smooth = _gaussian_blur_1d_symmetric(_gaussian_blur_1d_symmetric(v, 1.0, 1), 1.0, 2)
        return smooth * jnp.asarray(self.stds, dtype=v.dtype)[:, None, None, None]

    def covariance(self, v: jax.Array) -> jax.Array:
        return self.sqrt_b(self.sqrt_b(v))


def _control_space(kind: str, state: ModelState, static: dict, interior: np.ndarray) -> ControlSpace:
    full_height = (state.as_dict()["ph_2"] + static["phb"]) / 9.81
    agl = 0.5 * (full_height[:, 1:, :] + full_height[:, :-1, :]) - full_height[:, :1, :]
    mask = jnp.asarray(interior[:, None, :])
    if kind == "rain":
        centers, names, stds = (1500.0,), ("rain",), (2.0,)
    elif kind == "multi":
        centers, names, stds = (1000.0, 3000.0, 5000.0, 7000.0), ("rain", "qv", "theta"), (2.0, 1.0, 1.0)
    elif kind == "full":
        centers = (1000.0, 3000.0, 5000.0, 7000.0, 9000.0)
        names = ("rain", "qv", "theta", "u", "v", "snow", "graupel")
        stds = (2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0)
    else:
        raise ValueError(kind)
    basis = jnp.stack([jnp.exp(-0.5 * ((agl - c) / 1000.0) ** 2) * mask for c in centers], axis=-1)
    return ControlSpace(names, basis, stds)


def _radar_loss(prediction: jax.Array, radar: Radar, *, normalize: bool = True) -> jax.Array:
    residual = (prediction - radar.dbz) / RADAR_ERROR_DBZ
    denom = jnp.maximum(radar.mask.sum(), 1) if normalize else 1
    return 0.5 * jnp.sum(jnp.where(radar.mask, residual ** 2, 0.0)) / denom


def _rollout(step, state: ModelState, nsteps: int, *, tape: bool = False) -> tuple[ModelState, list[ModelState]]:
    trajectory = []
    for i in range(nsteps):
        if tape:
            trajectory.append(state)
        state = step(state)
        if (i + 1) % 4 == 0:
            jax.block_until_ready(state)
    return jax.block_until_ready(state), trajectory


def _adjoint(step, tape: list[ModelState], gradient: tuple, *, ops=None) -> tuple:
    """Backpropagate exactly while recomputing a single step's intermediates at a time."""
    for state in reversed(tape):
        if ops is not None:
            gradient = ops[1](state, gradient)
        else:
            def step_arrays(arrays):
                return step(ModelState(state.array_names, arrays, state.time)).arrays
            _, pullback = jax.vjp(step_arrays, state.arrays)
            (gradient,) = pullback(gradient)
        jax.block_until_ready(gradient)
    return gradient


def _derivative_ops(step, *, compiled: bool, stages: bool = False):
    """Single-step tangent-linear and adjoint maps ``(state, dx) -> dx'`` and ``(state, g) -> g'``.

    With ``compiled`` the linearized step is traced once and reused as one fused XLA
    program per direction, instead of dispatching every WRF kernel's derivative.
    With ``stages`` (and not ``compiled``) the step runs outside jit but each model stage is
    its own compiled program (``direct_step.stage_jit``): one dispatch per stage rather than
    per primitive, without compiling the whole linearized step.
    """
    from contextlib import nullcontext
    from wrf_jax.core.column_scan import operator_kernels
    from wrf_jax.core.direct_step import stage_jit
    per_stage = (lambda mode: stage_jit(mode)) if stages and not compiled else (lambda mode: nullcontext())
    # Column-scan derivatives as column kernels on CUDA (one kernel per scan instead of one launch
    # sequence per level), if enabled (column_scan.column_derivative_kernels_enabled). Only
    # consulted while these operators are traced.

    def tangent(state, dx):
        with operator_kernels("tangent"), per_stage("tangent"):
            return jax.jvp(lambda a: step(ModelState(state.array_names, a, state.time)).arrays,
                           (state.arrays,), (dx,))[1]

    def adjoint(state, g):
        with operator_kernels("adjoint"), per_stage("adjoint"):
            _, pullback = jax.vjp(lambda a: step(ModelState(state.array_names, a, state.time)).arrays,
                                  state.arrays)
            return pullback(g)[0]

    # Exact power-of-two rescaling of each step's direction: removes float32 overflow of
    # large-but-finite intermediate derivatives (conus physics), bit-identical otherwise.
    tangent, adjoint = rescale_tangent(tangent), rescale_adjoint(adjoint)
    if compiled:
        # One compilation per step function, shared by every method that uses it.
        if step not in _COMPILED_OPS:
            _COMPILED_OPS[step] = (jax.jit(tangent), jax.jit(adjoint))
        return _COMPILED_OPS[step]
    return tangent, adjoint


_COMPILED_OPS: dict = {}


def _loss_gradient(h_op, radar: Radar, state: ModelState) -> tuple[jax.Array, tuple]:
    return jax.value_and_grad(
        lambda arrays: _radar_loss(h_op(ModelState(state.array_names, arrays, state.time)), radar)
    )(state.arrays)



def _fit_4dvar(step, h_op, bg, basis, radars, nsteps, iters, lr, *, derivative_step=None,
               compiled_derivative=False):
    derivative_step = step if derivative_step is None else derivative_step
    ops = _derivative_ops(derivative_step, compiled=True) if compiled_derivative else None
    control = jnp.zeros_like(radars[0].dbz)
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(control)
    best_value, best_control = np.inf, control
    best_iteration = 0
    stop_reason = "iteration_budget"
    history = []
    for i in range(iters + 1):
        initial, initial_vjp = jax.vjp(lambda z: _control_state(bg, z, basis).arrays, control)
        t0 = ModelState(bg.array_names, initial, bg.time)
        t1, tape = _rollout(step, t0, nsteps, tape=i < iters)
        loss0, grad0 = _loss_gradient(h_op, radars[0], t0)
        loss1, grad1 = _loss_gradient(h_op, radars[1], t1)
        reg, reg_grad = jax.value_and_grad(lambda z: 0.025 * jnp.mean(z * z))(control)
        loss = float(0.5 * (loss0 + loss1) + reg)
        if not np.isfinite(loss):
            if best_iteration == 0:
                raise FloatingPointError("non-finite 4D-Var objective")
            stop_reason = "nonfinite_objective"
            break
        history.append(loss)
        print(f"  [4dvar] iteration {i}/{iters}: J={loss:.6g}", flush=True)
        if loss < best_value:
            best_value, best_control = loss, control
            best_iteration = i
        if i < iters:
            backwards = _adjoint(derivative_step, tape, grad1, ops=ops)
            sum_grad = jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), grad0, backwards)
            (grad,) = initial_vjp(sum_grad)
            grad = grad + reg_grad
            if not bool(jnp.all(jnp.isfinite(grad))):
                if best_iteration == 0:
                    raise FloatingPointError("non-finite WRF adjoint")
                stop_reason = "nonfinite_gradient"
                break
            updates, opt_state = optimizer.update(grad, opt_state)
            control = jnp.clip(optax.apply_updates(control, updates), -6, 6)
    if stop_reason != "iteration_budget":
        print(f"  [4dvar] {stop_reason}; retaining evaluated iteration {best_iteration}", flush=True)
    return best_control, history, {"best_iteration": best_iteration, "stop_reason": stop_reason}



_FUSED_SOLVERS: dict = {}


def _fused_gn_solver(step, h_op, cs, weak, inner, harvest=0, preconditioned=False):
    """One XLA program per Gauss-Newton inner solve (see ``wrf_jax.da.fused_4dvar``).

    ``harvest = k`` also returns the k leading Ritz pairs of ``I + J^T J``;
    ``preconditioned`` takes them back as a limited-memory preconditioner.
    """
    from wrf_jax.da.fused_4dvar import gn_operators, gn_solve_lmp

    key = (step, h_op, id(cs), weak, inner, harvest, preconditioned)
    if key not in _FUSED_SOLVERS:
        def solve(bg, z0, end, z1, stacked, weights, departures, v, precond=None):
            jac, jac_t = gn_operators(step, h_op, cs.apply, cs.sqrt_b, bg, z0, end, z1, stacked, weights, weak=weak)
            return gn_solve_lmp(jac, jac_t, v, departures, inner, rtol=1.0e-3, precond=precond, harvest=harvest,
                                reorth=True)

        _FUSED_SOLVERS[key] = jax.jit(solve)
    return _FUSED_SOLVERS[key]


def _fit_incremental_4dvar(step, h_op, bg, cs, radars, nsteps, outer, inner, *, derivative_step=None,
                           compiled_derivative=False, weak=True, init=None, fused=False, lmp=0,
                           stage_derivative=False):
    """Weak-constraint incremental 4D-Var in the shared rainwater control basis.

    The control is ``v = (v0, v1)`` with ``z_k = B^{1/2} v_k`` and the same B and
    radar error as the 3D-OI baseline. ``z0`` perturbs the initial rainwater and is
    carried to the second scan by the nonlinear WRF trajectory; ``z1`` is a model
    error correction at the end of the window. Each outer loop linearizes the
    trajectory and solves the Gauss-Newton normal equations with conjugate
    gradients, using per-step tangent-linear and adjoint sweeps. Only the two
    assimilated scans enter the cost; the held-out scan is never used. With
    ``weak=False`` (strong constraint) ``z1`` is fixed at zero, so the analysis is
    the model trajectory from the corrected initial state.

    ``init`` optionally gives the starting control ``(v0, v1)``. Passing the 3D-OI
    cycle's controls starts the Gauss-Newton iteration from the OI analysis: OI at
    the window start, the model forecast, OI again at the analysis time is exactly
    ``x1 = M(x_b + B^{1/2} v0) + B^{1/2} v1``. Only steps that lower the
    nonlinear 4D-Var cost are accepted, so the result never fits the two
    assimilated scans (plus background) worse than that starting point.

    With ``fused`` the whole inner CG solve (tangent-linear and adjoint windows,
    observation operators, change of variables) is one compiled program; the
    result is the same linear algebra as the per-step loop below. ``lmp = k``
    (fused only) harvests k Ritz pairs of the Gauss-Newton matrix from the first
    outer loop's CG coefficients and preconditions later outer loops with them.
    """
    derivative_step = step if derivative_step is None else derivative_step
    ops = _derivative_ops(derivative_step, compiled=compiled_derivative, stages=stage_derivative)
    names, ys = bg.array_names, radars[:2]
    masks = [jnp.asarray(r.mask, dtype=r.dbz.dtype) / jnp.asarray(r.err, dtype=r.dbz.dtype) for r in ys]
    zero = cs.zeros()

    def dot(a, b):
        return sum(float(jnp.vdot(x, y)) for x, y in zip(a, b))

    def axpy(alpha, a, b):
        return tuple(alpha * x + y for x, y in zip(a, b))

    def nonlinear(v):
        z0, z1 = cs.sqrt_b(v[0]), cs.sqrt_b(v[1])
        x0 = cs.apply(bg, z0)
        end, tape = _rollout(step, x0, nsteps, tape=True)
        x1 = cs.apply(end, z1)
        departures = [m * (h_op(x) - r.dbz) for x, r, m in zip((x0, x1), ys, masks)]
        cost = 0.5 * dot(v, v) + 0.5 * sum(float(jnp.sum(d * d)) for d in departures)
        return cost, (z0, z1, x0, end, x1, tape, departures)

    v = (zero, zero) if init is None else (init[0], init[1] if weak else zero)
    cost, lin = nonlinear(v)
    if not np.isfinite(cost):
        raise FloatingPointError("non-finite incremental 4D-Var background cost")
    history, best = [cost], (cost, v, lin)
    print(f"  [inc4dvar] outer 0: J={cost:.6g}", flush=True)
    stop_reason = "iteration_budget"
    precond, ritz_info = None, None
    for k in range(outer):
        z0, z1, x0, end, x1, tape, departures = lin
        if fused:
            from wrf_jax.da.fused_4dvar import stack_states

            harvest = lmp if (lmp and precond is None) else 0
            solver = _fused_gn_solver(derivative_step, h_op, cs, weak, inner, harvest=harvest,
                                      preconditioned=precond is not None)
            dv, rel, its, gnorm, ritz = solver(bg, z0, end, z1, stack_states(tape), tuple(masks),
                                               tuple(departures), v, precond)
            if not bool(jnp.isfinite(gnorm)):
                stop_reason = "nonfinite_gradient"
                break
            print(f"  [inc4dvar] outer {k + 1} fused cg {int(its)}"
                  f"{' (LMP)' if precond is not None else ''}: |r|/|r0|={float(rel):.3e}", flush=True)
            if ritz is not None:
                good = np.asarray(ritz[1]) > 1.0
                precond = (jax.tree_util.tree_map(lambda y: y[good], ritz[0]), ritz[1][good])
                ritz_info = {"values": [float(x) for x in ritz[1]], "residual_bounds": [float(x) for x in ritz[2]]}
                print(f"  [inc4dvar] Ritz values {np.round(np.asarray(ritz[1]), 2).tolist()}", flush=True)
            dv = tuple(dv)
        else:
            _, init_lin = jax.linearize(lambda z: cs.apply(bg, z).arrays, z0)
            init_t = jax.linear_transpose(init_lin, z0)
            _, end_lin = jax.linearize(lambda a, z: cs.apply(ModelState(names, a, end.time), z).arrays,
                                       end.arrays, z1)
            end_t = jax.linear_transpose(end_lin, end.arrays, z1)
            h_lins = [jax.linearize(lambda a, x=x: h_op(ModelState(names, a, x.time)), x.arrays)[1] for x in (x0, x1)]
            h_ts = [jax.linear_transpose(h, x.arrays) for h, x in zip(h_lins, (x0, x1))]

            def jac(dv):
                dx = init_lin(cs.sqrt_b(dv[0]))
                obs0 = h_lins[0](dx)
                for state in tape:
                    dx = ops[0](state, dx)
                obs1 = h_lins[1](end_lin(dx, cs.sqrt_b(dv[1])))
                return tuple(m * o for m, o in zip(masks, (obs0, obs1)))

            def jac_t(w):
                w0, w1 = (m * x for m, x in zip(masks, w))
                (g_x1,) = h_ts[1](w1)
                g_end, g_z1 = end_t(g_x1)
                g_x0 = _adjoint(derivative_step, tape, g_end, ops=ops)
                (g_h0,) = h_ts[0](w0)
                g_x0 = jax.tree_util.tree_map(jnp.add, g_x0, g_h0)
                (g_z0,) = init_t(g_x0)
                return (cs.sqrt_b(g_z0), cs.sqrt_b(g_z1) if weak else jnp.zeros_like(g_z1))

            # Gauss-Newton normal equations: (I + J^T J) dv = -(v + J^T d).
            rhs = tuple(-(a + b) for a, b in zip(v, jac_t(departures)))
            if not all(bool(jnp.all(jnp.isfinite(x))) for x in rhs):
                stop_reason = "nonfinite_gradient"
                break
            dv, r = (zero, zero), rhs
            p, rr = r, dot(r, r)
            rr0 = rr
            # Full reorthogonalization of the residuals (fused_4dvar.gn_solve_lmp(reorth=True)):
            # float32 CG on the radar problem otherwise loses orthogonality and stalls.
            basis = [jax.tree_util.tree_map(lambda x: x / float(np.sqrt(rr)), r)]
            for it in range(inner):
                jp = jac(p)
                ap = axpy(1.0, p, jac_t(jp))
                pap = dot(p, ap)
                if not np.isfinite(pap) or pap <= 0:
                    break
                alpha = rr / pap
                dv, r = axpy(alpha, p, dv), axpy(-alpha, ap, r)
                for _ in range(2):
                    for q in basis:
                        r = axpy(-dot(q, r), q, r)
                rr_new = dot(r, r)
                if rr_new > 0:
                    basis.append(jax.tree_util.tree_map(lambda x: x / float(np.sqrt(rr_new)), r))
                print(f"  [inc4dvar] outer {k + 1} cg {it + 1}: |r|/|r0|={np.sqrt(rr_new / rr0):.3e}", flush=True)
                if rr_new < 1e-6 * rr0:
                    break
                p, rr = axpy(rr_new / rr, p, r), rr_new
        # Backtrack on the nonlinear cost; keep the best evaluated control.
        accepted = False
        for scale in (1.0, 0.5, 0.25):
            trial = axpy(scale, dv, v)
            trial_cost, trial_lin = nonlinear(trial)
            print(f"  [inc4dvar] outer {k + 1} step {scale}: J={trial_cost:.6g}", flush=True)
            if np.isfinite(trial_cost) and trial_cost < best[0]:
                v, cost, lin, accepted = trial, trial_cost, trial_lin, True
                best = (cost, v, lin)
                break
        history.append(cost)
        if not accepted:
            stop_reason = "no_descent"
            break
    cost, v, lin = best
    analysis = lin[4]
    return analysis, (lin[0], lin[1]), history, {"stop_reason": stop_reason, "outer_loops": len(history) - 1,
                                                 "lmp_ritz": ritz_info,
                                                 "control": "weak-constraint (z0 at window start, z1 at analysis)"
                                                 if weak else "strong-constraint (z0 at window start)",
                                                 "control_variables": list(cs.names),
                                                 "layers": int(cs.basis.shape[-1]),
                                                 "B": "same as 3D-OI",
                                                 "observations": int(sum(float(r.mask.sum()) for r in ys))}


def _oi_control(h_op, bg, cs, radar):
    """Localized 3D-OI (one Gauss-Newton step of 3D-Var) in the shared control space.

    Solved in observation space, ``(H B H^T + R) w = d``; returns the whitened
    control ``v = B^{1/2} H^T w`` so that the increment is ``z = B^{1/2} v``.
    """
    from jax.scipy.sparse.linalg import cg

    init = cs.zeros()

    def observe(z):
        return h_op(cs.apply(bg, z))

    pred, transpose = jax.vjp(observe, init)

    def matvec(v):
        (back,) = transpose(jnp.where(radar.mask, v, 0.0))
        _, projected = jax.jvp(observe, (init,), (cs.covariance(back),))
        return projected * radar.mask + jnp.square(radar.err) * v

    weights, _ = cg(matvec, jnp.where(radar.mask, radar.dbz - pred, 0.0), maxiter=12, tol=1.0e-4)
    (back,) = transpose(weights * radar.mask)
    return cs.sqrt_b(back)


def _oi_analysis(h_op, bg, cs, radar):
    """Localized 3D-OI analysis state (see ``_oi_control``)."""
    return cs.apply(bg, cs.sqrt_b(_oi_control(h_op, bg, cs, radar)))


def _nudge(h_op, state, basis, radar, relaxation):
    # Z scales approximately as rainwater to the 1.75 power in the rain-dominated regime.
    innovation = (radar.dbz - h_op(state)) * jnp.asarray(radar.mask)
    return _control_state(state, relaxation * jnp.clip(innovation / (17.5 / np.log(10)), -4.0, 4.0), basis)


def _observation_impact(step, h_op, bg, control, basis, radars, assimilation_steps, forecast_steps,
                        lr, *, derivative_step=None):
    """First-order held-out loss sensitivity to each assimilated reflectivity field.

    Differentiate one local gradient update from the fitted control. This measures
    observation influence through the forecast and distinguishes the two scan times.
    """
    derivative_step = step if derivative_step is None else derivative_step
    initial, control_vjp = jax.vjp(lambda z: _control_state(bg, z, basis).arrays, control)
    initial_state = ModelState(bg.array_names, initial, bg.time)
    final, tape = _rollout(step, initial_state, assimilation_steps + forecast_steps, tape=True)
    _, forecast_grad = _loss_gradient(h_op, radars[2], final)
    (direction,) = control_vjp(_adjoint(derivative_step, tape, forecast_grad))
    _, tangent = jax.jvp(lambda z: _control_state(bg, z, basis).arrays, (control,), (direction,))
    impacts = []
    for i in range(assimilation_steps + 1):
        state = tape[i]
        if i in (0, assimilation_steps):
            _, obs_tangent = jax.jvp(
                lambda arrays: h_op(ModelState(bg.array_names, arrays, state.time)),
                (state.arrays,), (tangent,),
            )
            radar = radars[len(impacts)]
            scale = 0.5 * lr / (RADAR_ERROR_DBZ ** 2 * max(int(radar.mask.sum()), 1))
            impacts.append(jnp.where(radar.mask, scale * obs_tangent, jnp.nan))
            if i == assimilation_steps:
                break
        _, tangent = jax.jvp(
            lambda arrays: derivative_step(ModelState(bg.array_names, arrays, state.time)).arrays,
            (state.arrays,), (tangent,),
        )
        jax.block_until_ready(tangent)
    return direction, impacts


def _radar_scores(prediction, radar, dx):
    p, o, valid = map(np.asarray, (prediction, radar.dbz, radar.mask))
    if p.shape != o.shape or not np.all(np.isfinite(p[valid])):
        raise FloatingPointError("non-finite or misaligned forecast reflectivity")
    size = 5
    coverage = uniform_filter(valid.astype(float), size, mode="constant")
    valid_centers = valid & (coverage >= 0.5)
    scores = {
        "radar_rmse_dbz": float(np.sqrt(np.mean((p[valid] - o[valid]) ** 2))),
        "n_valid_cells": int(valid.sum()),
        "observed_max_dbz": float(np.max(o[valid])),
        "predicted_max_dbz": float(np.max(p[valid])),
        "fss_neighborhood_km": float(size * dx / 1000),
    }
    for threshold in (20, 35, 45):
        pred_event = (p >= threshold) & valid
        obs_event = (o >= threshold) & valid
        union = int(np.sum(pred_event | obs_event))
        fp = uniform_filter(pred_event.astype(float), size, mode="constant") / np.maximum(coverage, 1e-6)
        fo = uniform_filter(obs_event.astype(float), size, mode="constant") / np.maximum(coverage, 1e-6)
        fss_denom = np.sum((fp[valid_centers] ** 2 + fo[valid_centers] ** 2))
        scores[f"csi_{threshold}dbz"] = float(np.sum(pred_event & obs_event) / union) if union else None
        scores[f"fss_{threshold}dbz"] = float(
            1 - np.sum((fp[valid_centers] - fo[valid_centers]) ** 2) / fss_denom
        ) if fss_denom > 0 else None
    return scores


def _summary(state, analysis, bg, static, h_op, radar, dx):
    radar_pred = h_op(state)
    scores = _radar_scores(radar_pred, radar, dx)
    uh = compute_updraft_helicity_and_vorticity(state, static)
    cold_pool = compute_cold_pool_and_downburst(state, static, bg_state=bg)
    maps = {
        "dbz": radar_pred,
        "uh_2_5km": uh["uh_2_5km"],
        "vorticity_2_5km": uh["vort_z"],
        "cold_pool_delta_t2m": cold_pool["delta_t2m"],
        "divergence_10m": cold_pool["div_10m"],
        "gust_proxy_10m": cold_pool["wind10m_gust"],
        **{key: value for key, value in compute_surface_and_mslp(state, static).items()
           if key in ("wind10m", "u10", "v10", "t2m", "mslp_hpa")},
    }
    for source in (uh, cold_pool):
        scores.update({key: value for key, value in source.items() if isinstance(value, float)})
    minutes = float(state.time.elapsed_seconds - analysis.time.elapsed_seconds) / 60
    scores["conservation"] = compute_conservation_diagnostics(
        [analysis, state], static, lead_times_h=[0.0, minutes / 60],
    )
    return scores, {key: export_spatial_2d(value) for key, value in maps.items()}


def _aggregate(cycles):
    methods = {}
    for method, runs in cycles.items():
        mean = {}
        for key, value in runs[0].items():
            if (value is None or isinstance(value, (float, int))) and key not in {"seed", "n_valid_cells"}:
                measured = [run[key] for run in runs if run[key] is not None]
                mean[key] = float(np.mean(measured)) if measured else None
                mean[f"{key}_std"] = float(np.std(measured)) if measured else None
        methods[method] = {**mean, "cycles": runs}
    return methods


def _write_case(out_dir: Path, report: dict, maps: dict, spectra: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    case = report["case"]
    stem = f"real_case_da_{case}"
    for name, values in ((stem, maps), (f"ke_spectra_{case}", spectra)):
        pending = out_dir / f"{name}.tmp.npz"
        np.savez_compressed(pending, **values)
        pending.replace(out_dir / f"{name}.npz")
    pending = out_dir / f"{stem}.json.tmp"
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(out_dir / f"{stem}.json")


def run_case(case_key, args):
    case = CASES[case_key]
    data_dir = args.data_root / case.subdir
    nominal_start = _time(case.first_scan)
    nominal = [nominal_start + timedelta(minutes=m) for m in (0, 5, 15)]
    if args.offline:
        start, n_assim, n_forecast = nominal_start, args.assim_steps, args.forecast_steps
    else:
        start, n_assim, n_forecast = _observed_times(case, data_dir, nominal, args.dt)
    cut = start + timedelta(seconds=n_assim * args.dt)
    verify = cut + timedelta(seconds=n_forecast * args.dt)
    ds, era5 = _background_ds(case, data_dir, start, args.offline)
    case_dir = build_case_from_era5(
        ds, args.cases_dir / case_key,
        nx=args.nx, ny=args.ny, nz=args.nz, dx=args.dx, dt=args.dt,
        physics_mode=args.physics_mode,
    )
    assembly = assemble_runtime(case_dir)
    raw_state = init_state_from_assembly(assembly)
    static = extract_static_fields(assembly)
    nx, _, ny, _ = raw_state.as_dict()["moist"].shape
    lat, lon = extract_lat_lon_2d(static, nx=nx, ny=ny)
    interior = np.zeros((nx, ny), dtype=bool)
    interior[5: args.nx - 5, 5: args.ny - 5] = True
    basis = _rain_basis(raw_state, static, interior)
    cs = _control_space(args.control, raw_state, static, interior)
    radars = [_radar_scan(case, data_dir, stamp, lat, lon, interior, offline=args.offline)
              for stamp in nominal]
    try:
        volumes = [_radar3d_scan(case, data_dir, stamp, lat, lon, interior, args.dx, offline=args.offline)
                   for stamp in nominal]
    except ValueError as exc:
        if args.obs != "composite":
            raise
        print(f"  no 3D radar scores: {exc}", flush=True)
        volumes = None
    hrrr_fields, hrrr = ({}, None) if args.offline else _hrrr_context(data_dir, lat, lon)
    if not args.offline and float(jnp.max(jnp.where(radars[2].mask, radars[2].dbz, -100))) < 35:
        raise ValueError("held-out radar has no 35 dBZ echo in the modeled interior")
    print(f"  ERA5 {era5} | radar cell counts: {[int(r.mask.sum()) for r in radars]}", flush=True)
    print(f"  radar clock {_iso(start)} to {_iso(cut)} ({n_assim} steps), then {_iso(verify)} "
          f"({n_forecast} steps)", flush=True)
    if args.check_inputs:
        return None

    per_kernel_step = make_differentiable_step(assembly, smooth_physics=True)
    step = jax.jit(per_kernel_step) if args.jit_step or args.jit_forward else per_kernel_step
    derivative_step = per_kernel_step if args.jit_forward else step
    fitting_step = per_kernel_step if args.per_kernel_fit else step
    execution_mode = "compiled_forward" if args.jit_forward else "compiled_step" if args.jit_step else "per_kernel"
    surface_names = {"t2", "T2", "t2m", "u10", "U10", "v10", "V10"}
    diagnostic_fields = {key: value for key, value in static.items() if key not in surface_names}

    def h_op(s):
        return observe_composite_reflectivity_dbz(s, static)

    # Observations for the analysis methods that take a general observation vector
    # (3D-OI and incremental 4D-Var). Nudging and the Adam path use the composite.
    h3d = _radar3d_operator(static, volumes[0], lat, lon) if volumes else None
    if args.obs == "composite":
        h_assim, assim_obs = h_op, radars[:2]
    else:
        def h_assim(s):
            dbz, vr = h3d(s)
            parts = [dbz.ravel(), vr.ravel()]
            if args.obs == "both":
                parts.insert(0, h_op(s).ravel())
            return jnp.concatenate(parts)

    def assimilated_obs(backgrounds):
        """Observation vectors at t0 and t1; radial velocities failing the background check are dropped."""
        if args.obs == "composite":
            return radars[:2]
        out = []
        for composite, volume, background in zip(radars[:2], volumes[:2], backgrounds):
            _, vr_bg = h3d(background)
            keep = volume.vr_mask & (jnp.abs(volume.vr - vr_bg) <= VR_BACKGROUND_CHECK * RADIAL_VELOCITY_ERROR)
            vec = Radar3D(volume.dbz, volume.dbz_mask, volume.vr, keep, volume.heights, volume.site,
                          volume.provenance).as_vector()
            if args.obs == "both":
                vec = Radar(jnp.concatenate([composite.dbz.ravel(), vec.dbz]),
                            jnp.concatenate([composite.mask.ravel(), vec.mask]), vec.provenance,
                            jnp.concatenate([jnp.full(composite.dbz.size, RADAR_ERROR_DBZ, jnp.float32), vec.err]))
            out.append(vec)
        return out

    # The common weak, smooth rainwater seed makes the radar Jacobian useful at
    # initially dry points. Every method uses the same seed for each paired run.
    cycles = {m: [] for m in METHODS if not (args.skip_unrolled and m == "unrolled_var")}
    maps = {"lat_2d": lat, "lon_2d": lon, **hrrr_fields}
    for i, radar in enumerate(radars):
        maps[f"obs_dbz_{i}"] = export_spatial_2d(jnp.where(radar.mask, radar.dbz, jnp.nan))
    maps["obs_dbz"] = maps["obs_dbz_2"]
    metadata = {
        "case": case_key, "name": case.name, "run_class": "smoke" if args.offline else "observed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": os.environ.get("MESODIFF_SOURCE_SHA"),
        "jax_version": jax.__version__, "hardware": [d.device_kind for d in jax.devices()],
        "stepper": "wrf_arw", "physics_mode": args.physics_mode,
        "integrator_execution": execution_mode,
        "assimilation_integrator_execution": "per_kernel" if args.per_kernel_fit else execution_mode,
        "derivative_dispatch": ("fused_window" if args.fused_window else "compiled" if args.jit_derivative
                                else "per_stage" if args.stage_derivative else "per_kernel"),
        "grid_shape": [args.nx, args.ny, args.nz], "dx_km": args.dx / 1000, "dt_s": args.dt,
        "forecast_start_utc": _iso(cut), "forecast_valid_utc": _iso(verify),
        "lead_times_h": [0, n_forecast * args.dt / 3600],
        "assimilation_valid_times_utc": [_iso(start), _iso(cut)],
        "assimilation_steps": n_assim, "forecast_steps": n_forecast,
        "optimizer_iterations": args.num_train_iters, "optimizer_lr": args.lr,
        "initial_conditions": era5, "boundary_conditions": "persisted initial ERA5",
        "hrrr_surface_context": hrrr,
        "radar_assimilated": [r.provenance for r in radars[:2]],
        "radar_held_out": radars[2].provenance,
        "radar_timing": "volume completion rounded up to the model step after the first scan",
        "secondary_radar_sites": list(case.sites[1:]),
        "control": "initial log rainwater with fixed vertical basis",
        "analysis_control": {"kind": args.control, "variables": list(cs.names),
                             "layers": int(cs.basis.shape[-1]), "stds": list(cs.stds),
                             "used_by": ["oi", "mesodiff_inc4dvar"]},
        "analysis_observations": {"kind": args.obs, "radar3d_error_dbz": RADAR3D_ERROR_DBZ,
                                  "radial_velocity_error_ms": RADIAL_VELOCITY_ERROR,
                                  "composite_error_dbz": RADAR_ERROR_DBZ,
                                  "vr_background_check_sigma": VR_BACKGROUND_CHECK},
        "surface_diagnostics": "lowest-model-level downward extrapolation and gust proxy",
        "impact_definition": "one local gradient update, held-out radar loss per observed dBZ"
                             if not args.skip_impact else None,
    }
    spectra = {}
    for seed in range(args.n_seeds):
        rng = np.random.default_rng(args.seed + seed)
        perturbation = rng.uniform(0.75, 1.25)
        rain = raw_state.as_dict()["moist"][..., 3]
        bg = _replace_rain(raw_state, rain + RAIN_SCALE * perturbation * basis)
        no_da, _ = _rollout(step, bg, n_assim)
        assim_obs = assimilated_obs((bg, no_da))
        print(f"  assimilated observations ({args.obs}): {[int(r.mask.sum()) for r in assim_obs]}", flush=True)
        print(f"  [seed {args.seed + seed}] no-DA analysis time reached", flush=True)
        # Wall time of each analysis (window start to analysis time, forecast excluded).
        # The first evaluation includes compilation; with --warm-timing OI and
        # incremental 4D-Var run a second time and that time is recorded as well.
        analysis_s = {}

        def timed(key, fn):
            t0 = perf_counter()
            out = jax.block_until_ready(fn())
            analysis_s[key] = perf_counter() - t0
            return out

        def run_nudging():
            nudged = bg
            relaxation = 1.0 - np.exp(-args.dt / 90.0)
            for _ in range(n_assim):
                nudged = _nudge(h_op, step(nudged), basis, radars[0], relaxation)
                jax.block_until_ready(nudged)
            return _nudge(h_op, nudged, basis, radars[1], relaxation)

        def oi_cycle(model_step):
            v0 = _oi_control(h_assim, bg, cs, assim_obs[0])
            oi, _ = _rollout(model_step, cs.apply(bg, cs.sqrt_b(v0)), n_assim)
            v1 = _oi_control(h_assim, oi, cs, assim_obs[1])
            return cs.apply(oi, cs.sqrt_b(v1)), (v0, v1)

        def run_oi():
            return oi_cycle(step)[0]

        def run_inc():
            # --inc-init oi: start from the OI cycle (its cost is included in this wall time).
            init = oi_cycle(fitting_step)[1] if args.inc_init == "oi" else None
            return _fit_incremental_4dvar(
                fitting_step, h_assim, bg, cs, assim_obs, n_assim, args.inc_outer, args.inc_inner,
                derivative_step=derivative_step, compiled_derivative=args.jit_derivative,
                weak=not args.strong_constraint, init=init, fused=args.fused_window, lmp=args.lmp,
                stage_derivative=args.stage_derivative,
            )

        nudged = timed("static_nudging", run_nudging)
        oi = timed("oi", run_oi)
        print("  nudging and 3D-OI analyses ready", flush=True)
        analysis = control = history = optimization = None
        if not args.skip_unrolled:
            t0 = perf_counter()
            control, history, optimization = _fit_4dvar(
                fitting_step, h_op, bg, basis, radars, n_assim, args.num_train_iters, args.lr,
                derivative_step=derivative_step, compiled_derivative=args.jit_derivative,
            )
            analysis, _ = _rollout(fitting_step, _control_state(bg, control, basis), n_assim)
            analysis_s["unrolled_var"] = perf_counter() - t0
        inc_analysis, inc_controls, inc_history, inc_info = timed("mesodiff_inc4dvar", run_inc)
        if args.warm_timing:
            timed("oi_warm", run_oi)
            timed("mesodiff_inc4dvar_warm", run_inc)
        print(f"  analysis wall times (s): {json.dumps(analysis_s)}", flush=True)
        for method, initial in zip(METHODS, (no_da, nudged, oi, analysis, inc_analysis), strict=True):
            if method not in cycles:
                continue
            if float(initial.time.elapsed_seconds) != n_assim * args.dt:
                raise ValueError(f"Incorrect analysis clock for {method}")
            t0 = perf_counter()
            forecast, _ = _rollout(step, initial, n_forecast)
            if float(forecast.time.elapsed_seconds) != (n_assim + n_forecast) * args.dt:
                raise ValueError(f"Incorrect forecast clock for {method}")
            forecast_s = perf_counter() - t0
            scores, fields = _summary(forecast, initial, bg, diagnostic_fields, h_op, radars[2], args.dx)
            scores.update(seed=args.seed + seed, forecast_wall_s=forecast_s,
                          analysis_wall_s=analysis_s.get(method), analysis_wall_warm_s=analysis_s.get(f"{method}_warm"))
            if volumes:
                scores.update(_radar3d_scores(h3d, forecast, volumes[2]))
            if method == "unrolled_var":
                scores["analysis_objective"] = history
                scores["optimization"] = optimization
            if method == "mesodiff_inc4dvar":
                scores["analysis_objective"] = inc_history
                scores["optimization"] = {**inc_info, "first_guess": args.inc_init,
                                          "fused_window": bool(args.fused_window), "lmp": args.lmp}
            cycles[method].append(scores)
            print(f"  [{method}] radar RMSE={scores['radar_rmse_dbz']:.3f} dBZ, "
                  f"forecast={forecast_s:.2f} s", flush=True)
            if seed == 0:
                prefix = METHOD_TAGS[method]
                maps.update({f"{prefix}_{key}": value for key, value in fields.items()})
                maps[f"{prefix}_analysis_dbz"] = export_spatial_2d(h_op(initial))
                spectrum = compute_ke_spectra(forecast, args.dx / 1000)
                spectra["k"] = spectrum["k"]
                spectra[f"E_k_{method}"] = spectrum["E_k"]
        if seed == 0 and not (args.skip_impact or args.skip_unrolled):
            checkpoint = {**metadata, "methods": _aggregate(cycles), "completed_seeds": 1,
                          "planned_seeds": args.n_seeds, "impact_status": "pending"}
            checkpoint_maps = {**maps, "analysis_rain_control": export_spatial_2d(control)}
            _write_case(args.out_dir / "completed_forecasts", checkpoint, checkpoint_maps, spectra)
            print("  first paired forecasts and fitted control checkpointed", flush=True)
            direction, impacts = _observation_impact(
                fitting_step, h_op, bg, control, basis, radars, n_assim, n_forecast, args.lr,
                derivative_step=derivative_step,
            )
            if not bool(jnp.all(jnp.isfinite(direction))):
                raise FloatingPointError("non-finite held-out adjoint")
            maps["adjoint_initial_rain_control"] = export_spatial_2d(direction)
            for i, impact in enumerate(impacts):
                maps[f"obs_impact_dbz_{i}"] = export_spatial_2d(impact)
        print(f"  [seed {args.seed + seed}] all four forecasts complete", flush=True)
        if seed + 1 < args.n_seeds:
            partial = {**metadata, "methods": _aggregate(cycles), "completed_seeds": seed + 1,
                       "planned_seeds": args.n_seeds}
            _write_case(args.out_dir / "completed_cycles", partial, maps, spectra)

    return {**metadata, "methods": _aggregate(cycles)}, maps, spectra


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="great_plains,milton,case3")
    parser.add_argument("--physics-mode", choices=("conus", "dynamics_only"), default="conus")
    parser.add_argument("--nx", type=int, default=44)
    parser.add_argument("--ny", type=int, default=44)
    parser.add_argument("--nz", type=int, default=20)
    parser.add_argument("--dx", type=float, default=4000.0)
    parser.add_argument("--dt", type=int, default=20)
    parser.add_argument("--assim-steps", type=int, default=15, help="Synthetic smoke-test assimilation steps")
    parser.add_argument("--forecast-steps", type=int, default=30, help="Synthetic smoke-test forecast steps")
    parser.add_argument("--num-train-iters", type=int, default=4)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inc-outer", type=int, default=2, help="Incremental 4D-Var Gauss-Newton outer loops")
    parser.add_argument("--inc-inner", type=int, default=10, help="Incremental 4D-Var CG iterations per outer loop")
    parser.add_argument("--fused-window", action="store_true",
                        help="incremental 4D-Var: one compiled program per Gauss-Newton inner solve")
    parser.add_argument("--lmp", type=int, default=0,
                        help="With --fused-window: precondition outer loops >= 2 with this many Ritz pairs "
                             "harvested from the first outer loop's CG (spectral limited-memory preconditioner)")
    parser.add_argument("--inc-init", choices=("zero", "oi"), default="zero",
                        help="incremental 4D-Var first guess: background (zero) or the 3D-OI cycle (oi)")
    parser.add_argument("--control", choices=("rain", "multi", "full"), default="rain",
                        help="3D-OI and incremental 4D-Var control: rainwater only, rain+qv+theta in 4 layers, "
                             "or those plus u, v, snow and graupel in 5 layers")
    parser.add_argument("--obs", choices=("composite", "3d", "both"), default="composite",
                        help="Observations for 3D-OI and incremental 4D-Var: composite dBZ, 3D dBZ + "
                             "radial velocity, or both")
    parser.add_argument("--strong-constraint", action="store_true",
                        help="Incremental 4D-Var without the analysis-time model-error control")
    parser.add_argument("--warm-timing", action="store_true",
                        help="Run 3D-OI and incremental 4D-Var twice and also record the compiled (warm) wall time")
    parser.add_argument("--jit-derivative", action="store_true",
                        help="Compile each step's tangent-linear and adjoint for incremental 4D-Var")
    parser.add_argument("--stage-derivative", action="store_true",
                        help="Without --jit-derivative: run each step's tangent-linear and adjoint outside jit "
                             "with every model stage compiled separately (direct_step.stage_jit)")
    parser.add_argument("--offline", action="store_true", help="Synthetic inputs for smoke tests only")
    parser.add_argument("--skip-impact", action="store_true")
    parser.add_argument("--skip-unrolled", action="store_true",
                        help="Skip the unrolled (full-window reverse-mode) 4D-Var baseline; implies --skip-impact")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--jit-step", action="store_true",
                           help="Compile the full WRF time step and its derivatives")
    execution.add_argument("--jit-forward", action="store_true",
                           help="Compile forward WRF steps and differentiate per kernel")
    parser.add_argument("--per-kernel-fit", action="store_true",
                        help="Use per-kernel trajectories for fitting and impact with --jit-forward")
    parser.add_argument("--check-inputs", action="store_true", help="Validate model-domain coverage and clocks")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.assim_steps, args.forecast_steps, args.n_seeds, args.num_train_iters, args.dt) < 1:
        parser.error("Step counts, iterations, seeds and the time step must be positive")
    if args.per_kernel_fit and not args.jit_forward:
        parser.error("--per-kernel-fit requires --jit-forward")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for case in map(str.strip, args.cases.split(",")):
        print(f"[{case}] {jax.devices()} | {args.physics_mode}", flush=True)
        result = run_case(case, args)
        if result is None:
            continue
        report, maps, spectra = result
        _write_case(args.out_dir, report, maps, spectra)
        print(f"[{case}] results written to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
