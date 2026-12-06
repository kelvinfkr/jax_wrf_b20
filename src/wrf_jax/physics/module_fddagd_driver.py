"""Outer-shell translation of WRF ``phys/module_fddagd_driver`` with differentiable nudging hooks (F12).

Preserves 100% backward compatibility with the disabled WRF FDDA path
(``grid_fdda == 0`` and ``grid_sfdda == 0`` when no neural/custom nudging hook
is supplied) while adding clean pure-JAX support for differentiable nudging
tendencies ``{"rundgdten", "rvndgdten", "rthndgdten", "rqvndgdten"}`` produced
by ``NeuralObserverPDE`` or ``StaticNudgingBaseline``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import is_dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp

FDDA_TENDENCY_KEYS: tuple[str, str, str, str] = (
    "rundgdten",
    "rvndgdten",
    "rthndgdten",
    "rqvndgdten",
)


def _read(config: Any, name: str, default: Any = 0) -> Any:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def normalize_nudging_tendencies(tendencies: Any) -> dict[str, jax.Array]:
    """Normalize nudging tendencies into a dict with the 4 canonical WRF FDDA keys.

    Accepts either:
    - a ``Mapping`` containing ``rundgdten``, ``rvndgdten``, ``rthndgdten``, ``rqvndgdten``
      (missing keys default to ``None`` and are omitted if not provided, or zero-filled
      when all 4 are expected), or
    - a 4-tuple/list ``(rundgdten, rvndgdten, rthndgdten, rqvndgdten)``.
    """
    if isinstance(tendencies, Mapping):
        out: dict[str, jax.Array] = {}
        for key in FDDA_TENDENCY_KEYS:
            if key in tendencies and tendencies[key] is not None:
                out[key] = jnp.asarray(tendencies[key])
        if not out:
            raise KeyError(
                f"Expected at least one FDDA tendency key from {FDDA_TENDENCY_KEYS}, "
                f"got keys {tuple(tendencies.keys())}"
            )
        return out

    if isinstance(tendencies, (tuple, list)) and len(tendencies) == 4:
        return {
            key: jnp.asarray(val)
            for key, val in zip(FDDA_TENDENCY_KEYS, tendencies, strict=True)
        }

    raise TypeError(
        "nudging tendencies must be a mapping with FDDA keys or a 4-tuple "
        f"(rundgdten, rvndgdten, rthndgdten, rqvndgdten); got {type(tendencies)!r}"
    )


def _match_stagger_u(tend: jax.Array, target_shape: tuple[int, ...], dtype: Any) -> jax.Array:
    """Align a tendency array to match the U-wind array shape ``(..., nx_u, nz, ny_u)``."""
    arr = jnp.asarray(tend, dtype=dtype)
    if arr.shape == target_shape:
        return arr

    # Match X dimension (axis -3): stagger mass (nx) -> U-face (nx + 1) or crop.
    tx = target_shape[-3]
    ax = arr.shape[-3]
    if tx == ax + 1:
        mid = 0.5 * (arr[..., :-1, :, :] + arr[..., 1:, :, :]) if ax > 1 else arr[..., :0, :, :]
        arr = jnp.concatenate([arr[..., :1, :, :], mid, arr[..., -1:, :, :]], axis=-3)
    elif tx < ax:
        arr = arr[..., :tx, :, :]
    elif tx > ax:
        pad = jnp.repeat(arr[..., -1:, :, :], tx - ax, axis=-3)
        arr = jnp.concatenate([arr, pad], axis=-3)

    # Match Z dimension (axis -2).
    tz = target_shape[-2]
    az = arr.shape[-2]
    if tz < az:
        arr = arr[..., :tz, :]
    elif tz > az:
        pad = jnp.repeat(arr[..., -1:, :], tz - az, axis=-2)
        arr = jnp.concatenate([arr, pad], axis=-2)

    # Match Y dimension (axis -1).
    ty = target_shape[-1]
    ay = arr.shape[-1]
    if ty < ay:
        arr = arr[..., :ty]
    elif ty > ay:
        pad = jnp.repeat(arr[..., -1:], ty - ay, axis=-1)
        arr = jnp.concatenate([arr, pad], axis=-1)

    return arr


def _match_stagger_v(tend: jax.Array, target_shape: tuple[int, ...], dtype: Any) -> jax.Array:
    """Align a tendency array to match the V-wind array shape ``(..., nx_v, nz, ny_v)``."""
    arr = jnp.asarray(tend, dtype=dtype)
    if arr.shape == target_shape:
        return arr

    # Match X dimension (axis -3).
    tx = target_shape[-3]
    ax = arr.shape[-3]
    if tx < ax:
        arr = arr[..., :tx, :, :]
    elif tx > ax:
        pad = jnp.repeat(arr[..., -1:, :, :], tx - ax, axis=-3)
        arr = jnp.concatenate([arr, pad], axis=-3)

    # Match Z dimension (axis -2).
    tz = target_shape[-2]
    az = arr.shape[-2]
    if tz < az:
        arr = arr[..., :tz, :]
    elif tz > az:
        pad = jnp.repeat(arr[..., -1:, :], tz - az, axis=-2)
        arr = jnp.concatenate([arr, pad], axis=-2)

    # Match Y dimension (axis -1): stagger mass (ny) -> V-face (ny + 1) or crop.
    ty = target_shape[-1]
    ay = arr.shape[-1]
    if ty == ay + 1:
        mid = 0.5 * (arr[..., :, :, :-1] + arr[..., :, :, 1:]) if ay > 1 else arr[..., :, :, :0]
        arr = jnp.concatenate([arr[..., :, :, :1], mid, arr[..., :, :, -1:]], axis=-1)
    elif ty < ay:
        arr = arr[..., :ty]
    elif ty > ay:
        pad = jnp.repeat(arr[..., :, :, -1:], ty - ay, axis=-1)
        arr = jnp.concatenate([arr, pad], axis=-1)

    return arr


def _match_mass(tend: jax.Array, target_shape: tuple[int, ...], dtype: Any) -> jax.Array:
    """Align a tendency array to a mass-grid target shape ``(..., nx, nz, ny)``."""
    arr = jnp.asarray(tend, dtype=dtype)
    if arr.shape == target_shape:
        return arr
    return _match_stagger_u(arr, target_shape, dtype)


def apply_nudging_tendencies_to_state(
    state: Any,
    tendencies: Any,
    dt: float | jax.Array,
) -> Any:
    """Apply uncoupled FDDA nudging tendencies ``dt * R_ndg`` to a WRF-JAX state.

    Pure-JAX, PyTree-preserving helper supporting ``ModelState``, plain ``dict``,
    and dataclass state containers. Updates ``u_2``/``u``, ``v_2``/``v``,
    ``t_2``/``t``, and water vapor in ``moist[..., 1]`` (and/or standalone ``qvapor``).
    """
    tend_dict = normalize_nudging_tendencies(tendencies)

    if hasattr(state, "as_dict") and hasattr(state, "with_arrays"):
        state_dict = state.as_dict()
        kind = "model_state"
    elif isinstance(state, Mapping):
        state_dict = dict(state)
        kind = "dict"
    elif is_dataclass(state):
        state_dict = {f.name: getattr(state, f.name) for f in state.__dataclass_fields__.values()}
        kind = "dataclass"
    else:
        raise TypeError(f"Unsupported state type for apply_nudging_tendencies_to_state: {type(state)!r}")

    updates: dict[str, Any] = {}

    if "rundgdten" in tend_dict:
        for key in ("u_2", "u"):
            if key in state_dict and state_dict[key] is not None:
                u_arr = jnp.asarray(state_dict[key])
                dt_cast = jnp.asarray(dt, dtype=u_arr.dtype)
                du = dt_cast * _match_stagger_u(tend_dict["rundgdten"], u_arr.shape, u_arr.dtype)
                updates[key] = u_arr + du
                break

    if "rvndgdten" in tend_dict:
        for key in ("v_2", "v"):
            if key in state_dict and state_dict[key] is not None:
                v_arr = jnp.asarray(state_dict[key])
                dt_cast = jnp.asarray(dt, dtype=v_arr.dtype)
                dv = dt_cast * _match_stagger_v(tend_dict["rvndgdten"], v_arr.shape, v_arr.dtype)
                updates[key] = v_arr + dv
                break

    if "rthndgdten" in tend_dict:
        for key in ("t_2", "t"):
            if key in state_dict and state_dict[key] is not None:
                t_arr = jnp.asarray(state_dict[key])
                dt_cast = jnp.asarray(dt, dtype=t_arr.dtype)
                dth = dt_cast * _match_mass(tend_dict["rthndgdten"], t_arr.shape, t_arr.dtype)
                updates[key] = t_arr + dth
                break

    if "rqvndgdten" in tend_dict:
        if "moist" in state_dict and state_dict["moist"] is not None:
            moist = jnp.asarray(state_dict["moist"])
            if moist.ndim >= 4 and moist.shape[-1] > 1:
                dt_cast = jnp.asarray(dt, dtype=moist.dtype)
                dqv = dt_cast * _match_mass(tend_dict["rqvndgdten"], moist.shape[:-1], moist.dtype)
                updates["moist"] = moist.at[..., 1].add(dqv)
        if "qvapor" in state_dict and state_dict["qvapor"] is not None:
            qv_arr = jnp.asarray(state_dict["qvapor"])
            dt_cast = jnp.asarray(dt, dtype=qv_arr.dtype)
            dqv = dt_cast * _match_mass(tend_dict["rqvndgdten"], qv_arr.shape, qv_arr.dtype)
            updates["qvapor"] = qv_arr + dqv

    if not updates:
        return state

    if kind == "model_state":
        return state.with_arrays(updates)
    if kind == "dict":
        out = dict(state)
        out.update(updates)
        return out
    return replace(state, **updates)


def fddagd_driver(
    config_flags: Any,
    *,
    nudging_fn: Callable[[Any, Any, Any], Any] | None = None,
    nudging_tendencies: Any | None = None,
    params: Any = None,
    forcing: Any = None,
    **fields: Any,
) -> dict[str, Any]:
    """WRF FDDA grid-nudging driver with differentiable neural nudging injection.

    Behavior:
    1. If ``nudging_fn`` is provided, evaluates ``nudging_fn(fields, params, forcing)``,
       normalizes the returned tendencies into ``rundgdten/rvndgdten/rthndgdten/rqvndgdten``,
       and merges them into the returned field dictionary (100% pure-JAX differentiable).
    2. Else if ``nudging_tendencies`` is provided, normalizes and merges them directly.
    3. Else if ``grid_fdda == 0`` and ``grid_sfdda == 0``, returns ``dict(fields)``
       unchanged (exact legacy behavior).
    4. Else raises ``NotImplementedError`` for unimplemented Fortran namelist FDDA modes.
    """
    if nudging_fn is not None:
        raw_tend = nudging_fn(fields, params, forcing)
        norm_tend = normalize_nudging_tendencies(raw_tend)
        out = dict(fields)
        out.update(norm_tend)
        return out

    if nudging_tendencies is not None:
        norm_tend = normalize_nudging_tendencies(nudging_tendencies)
        out = dict(fields)
        out.update(norm_tend)
        return out

    if int(_read(config_flags, "grid_fdda", 0)) == 0 and int(_read(config_flags, "grid_sfdda", 0)) == 0:
        return dict(fields)

    raise NotImplementedError(
        "fddagd_driver currently implements the configured disabled FDDA path and "
        "differentiable nudging_fn / nudging_tendencies hooks only"
    )


__all__ = [
    "FDDA_TENDENCY_KEYS",
    "apply_nudging_tendencies_to_state",
    "fddagd_driver",
    "normalize_nudging_tendencies",
]
