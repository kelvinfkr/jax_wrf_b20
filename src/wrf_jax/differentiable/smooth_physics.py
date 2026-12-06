"""Smooth-AD primitives, context toggles, and Hybrid Neural Physics Residual module."""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import contextvars
import functools
import math
from typing import Any, Iterator

import jax
import jax.numpy as jnp

try:
    import jax.extend.core as _jax_extend_core

    if not hasattr(jax.core, "get_opaque_trace_state") and hasattr(
        _jax_extend_core, "get_opaque_trace_state"
    ):
        jax.core.get_opaque_trace_state = _jax_extend_core.get_opaque_trace_state
except Exception:
    pass

import flax.linen as nn


_SMOOTH_PHYSICS_ENABLED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "wrf_jax_smooth_physics_enabled",
    default=False,
)
_SMOOTH_PHYSICS_TEMP: contextvars.ContextVar[float] = contextvars.ContextVar(
    "wrf_jax_smooth_physics_temp",
    default=1.0,
)


def is_smooth_physics_enabled() -> bool:
    """Return whether smooth-AD physics replacements are active in this context."""
    return bool(_SMOOTH_PHYSICS_ENABLED.get())


def get_smooth_temperature(default: float = 1.0) -> float:
    """Return the active smooth-AD annealing temperature."""
    val = _SMOOTH_PHYSICS_TEMP.get()
    return float(default if val is None else val)


@contextlib.contextmanager
def smooth_physics_enabled(
    enabled: bool = True,
    temperature: float = 1.0,
) -> Iterator[None]:
    """Context manager enabling or disabling smooth-AD physics branches."""
    tok_enabled = _SMOOTH_PHYSICS_ENABLED.set(bool(enabled))
    tok_temp = _SMOOTH_PHYSICS_TEMP.set(float(temperature))
    try:
        yield
    finally:
        _SMOOTH_PHYSICS_ENABLED.reset(tok_enabled)
        _SMOOTH_PHYSICS_TEMP.reset(tok_temp)


smooth_physics_context = smooth_physics_enabled


def smooth_context_jit(
    fn: Callable[..., Any],
    **jit_kwargs: Any,
) -> Callable[..., Any]:
    """Wrap ``jax.jit(fn, **jit_kwargs)`` with context-aware smooth-physics caching.

    Module-level ``@jax.jit`` functions trace ``is_smooth_physics_enabled()`` and
    ``get_smooth_temperature()`` as Python constants during JAX tracing. Keying the
    compiled executable cache on ``(is_smooth_physics_enabled(), get_smooth_temperature())``
    prevents stale XLA executables when toggling ``smooth_physics_context`` within a
    single Python process.
    """
    cache: dict[tuple[bool, float], Callable[..., Any]] = {}

    def _get_compiled() -> Callable[..., Any]:
        enabled = is_smooth_physics_enabled()
        key = (enabled, get_smooth_temperature() if enabled else 0.0)
        compiled = cache.get(key)
        if compiled is None:
            # Create a distinct Python function identity per (enabled, temp) key so
            # JAX's internal jax.jit function-identity cache never reuses a stale executable.
            @functools.wraps(fn)
            def _context_bound_fn(*args: Any, **kwargs: Any) -> Any:
                return fn(*args, **kwargs)

            compiled = jax.jit(_context_bound_fn, **jit_kwargs)
            cache[key] = compiled
        return compiled

    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        return _get_compiled()(*args, **kwargs)

    _wrapper.__wrapped__ = fn
    _wrapper.lower = lambda *args, **kwargs: _get_compiled().lower(*args, **kwargs)
    _wrapper.clear_cache = cache.clear
    return _wrapper


def annealed_sigmoid(
    x: Any,
    threshold: Any = 0.0,
    temperature: float = 1.0,
) -> jax.Array:
    """Temperature-annealed sigmoid centered at ``threshold``."""
    x_arr = jnp.asarray(x)
    dtype = x_arr.dtype if jnp.issubdtype(x_arr.dtype, jnp.floating) else jnp.float32
    x_f = x_arr.astype(dtype)
    thr = jnp.asarray(threshold, dtype=dtype)
    temp_val = float(temperature)
    if (not math.isfinite(temp_val)) or temp_val <= 0.0:
        return (x_f > thr).astype(dtype)
    temp = jnp.asarray(temp_val, dtype=dtype)
    return jax.nn.sigmoid((x_f - thr) / temp)


def smooth_where(
    x: Any,
    threshold: Any,
    true_val: Any,
    false_val: Any,
    temperature: float = 1.0,
    *,
    smooth: bool | None = None,
) -> jax.Array:
    """Smooth replacement for ``jnp.where(x > threshold, true_val, false_val)``."""
    use_smooth = is_smooth_physics_enabled() if smooth is None else bool(smooth)
    x_arr = jnp.asarray(x)
    t_arr = jnp.asarray(true_val)
    f_arr = jnp.asarray(false_val)
    if not use_smooth:
        return jnp.where(x_arr > jnp.asarray(threshold, dtype=x_arr.dtype), t_arr, f_arr)
    w = annealed_sigmoid(x_arr, threshold=threshold, temperature=temperature)
    out_dtype = jnp.result_type(t_arr, f_arr, w)
    w_cast = w.astype(out_dtype)
    one = jnp.asarray(1.0, dtype=out_dtype)
    return w_cast * t_arr.astype(out_dtype) + (one - w_cast) * f_arr.astype(out_dtype)


def straight_through_where(
    x: Any,
    threshold: Any,
    true_val: Any,
    false_val: Any,
    temperature: float = 1.0,
) -> jax.Array:
    """Exact hard ``jnp.where`` in forward pass with smooth sigmoid gradient in backward."""
    hard = smooth_where(x, threshold, true_val, false_val, temperature=temperature, smooth=False)
    soft = smooth_where(x, threshold, true_val, false_val, temperature=temperature, smooth=True)
    out_dtype = jnp.result_type(hard, soft)
    hard_c = hard.astype(out_dtype)
    soft_c = soft.astype(out_dtype)
    return jax.lax.stop_gradient(hard_c - soft_c) + soft_c


def smooth_pos(
    x: Any,
    eps: float = 1.0e-6,
    *,
    smooth: bool | None = None,
) -> jax.Array:
    """Smooth positive-part operator ``max(x, 0)`` via scaled softplus."""
    use_smooth = is_smooth_physics_enabled() if smooth is None else bool(smooth)
    x_arr = jnp.asarray(x)
    dtype = x_arr.dtype if jnp.issubdtype(x_arr.dtype, jnp.floating) else jnp.float32
    x_f = x_arr.astype(dtype)
    eps_val = float(eps)
    if (not use_smooth) or (not math.isfinite(eps_val)) or eps_val <= 0.0:
        return jnp.maximum(x_f, jnp.asarray(0.0, dtype=dtype))
    e = jnp.asarray(eps_val, dtype=dtype)
    return e * jax.nn.softplus(x_f / e)


def smooth_clip(
    x: Any,
    a_min: Any,
    a_max: Any,
    eps: float = 1.0e-3,
    *,
    smooth: bool | None = None,
) -> jax.Array:
    """Smooth replacement for ``jnp.clip(x, a_min, a_max)`` with finite kink gradients."""
    use_smooth = is_smooth_physics_enabled() if smooth is None else bool(smooth)
    x_arr = jnp.asarray(x)
    dtype = x_arr.dtype if jnp.issubdtype(x_arr.dtype, jnp.floating) else jnp.float32
    x_f = x_arr.astype(dtype)
    lo = jnp.asarray(a_min, dtype=dtype)
    hi = jnp.asarray(a_max, dtype=dtype)
    eps_val = float(eps)
    if (not use_smooth) or (not math.isfinite(eps_val)) or eps_val <= 0.0:
        return jnp.clip(x_f, lo, hi)
    lowered = lo + smooth_pos(x_f - lo, eps=eps_val, smooth=True)
    return hi - smooth_pos(hi - lowered, eps=eps_val, smooth=True)


def smooth_abs(
    x: Any,
    eps: float = 1.0e-6,
    *,
    smooth: bool | None = None,
) -> jax.Array:
    """Smooth replacement for ``jnp.abs(x)`` via ``sqrt(x^2 + eps^2)``."""
    use_smooth = is_smooth_physics_enabled() if smooth is None else bool(smooth)
    x_arr = jnp.asarray(x)
    dtype = x_arr.dtype if jnp.issubdtype(x_arr.dtype, jnp.floating) else jnp.float32
    x_f = x_arr.astype(dtype)
    eps_val = float(eps)
    if (not use_smooth) or (not math.isfinite(eps_val)) or eps_val <= 0.0:
        return jnp.abs(x_f)
    e = jnp.asarray(eps_val, dtype=dtype)
    return jnp.sqrt(x_f * x_f + e * e)


def _destagger_axis(arr: jax.Array, target_len: int, axis: int) -> jax.Array:
    """Map an array along ``axis`` onto mass-grid length ``target_len``."""
    cur_len = arr.shape[axis]
    if cur_len == target_len:
        return arr
    if cur_len == target_len + 1:
        sl_lo = [slice(None)] * arr.ndim
        sl_hi = [slice(None)] * arr.ndim
        sl_lo[axis] = slice(0, target_len)
        sl_hi[axis] = slice(1, target_len + 1)
        return jnp.asarray(0.5, dtype=arr.dtype) * (arr[tuple(sl_lo)] + arr[tuple(sl_hi)])
    if cur_len > target_len:
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(0, target_len)
        return arr[tuple(sl)]
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (0, target_len - cur_len)
    return jnp.pad(arr, pad_width, mode="edge")


def _destagger_to_mass(arr: jax.Array, target_shape: tuple[int, ...]) -> jax.Array:
    """Destagger a 3D WRF array in ``(x, z, y)`` layout to mass-grid ``target_shape``."""
    out = arr
    if out.shape == target_shape:
        return out
    for axis in range(min(out.ndim, len(target_shape))):
        if out.shape[axis] != target_shape[axis]:
            out = _destagger_axis(out, target_shape[axis], axis)
    return out


def _restagger_axis(arr: jax.Array, target_len: int, axis: int) -> jax.Array:
    """Map a mass-grid array along ``axis`` back to staggered length ``target_len``."""
    cur_len = arr.shape[axis]
    if cur_len == target_len:
        return arr
    if target_len == cur_len + 1:
        sl_first = [slice(None)] * arr.ndim
        sl_last = [slice(None)] * arr.ndim
        sl_first[axis] = slice(0, 1)
        sl_last[axis] = slice(cur_len - 1, cur_len)
        if cur_len == 1:
            return jnp.concatenate([arr[tuple(sl_first)], arr[tuple(sl_last)]], axis=axis)
        sl_lo = [slice(None)] * arr.ndim
        sl_hi = [slice(None)] * arr.ndim
        sl_lo[axis] = slice(0, cur_len - 1)
        sl_hi[axis] = slice(1, cur_len)
        interior = jnp.asarray(0.5, dtype=arr.dtype) * (arr[tuple(sl_lo)] + arr[tuple(sl_hi)])
        return jnp.concatenate(
            [arr[tuple(sl_first)], interior, arr[tuple(sl_last)]],
            axis=axis,
        )
    if cur_len > target_len:
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(0, target_len)
        return arr[tuple(sl)]
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (0, target_len - cur_len)
    return jnp.pad(arr, pad_width, mode="edge")


def _restagger_from_mass(arr: jax.Array, target_shape: tuple[int, ...]) -> jax.Array:
    """Restagger a 3D mass-grid array back to original staggered ``target_shape``."""
    out = arr
    if out.shape == target_shape:
        return out
    for axis in range(min(out.ndim, len(target_shape))):
        if out.shape[axis] != target_shape[axis]:
            out = _restagger_axis(out, target_shape[axis], axis)
    return out


class NeuralPhysicsResidual(nn.Module):
    """Zero-initialized local-3D ConvNeXt / MLP hybrid physics tendency residual.

    Maps WRF-JAX atmospheric state ``(u, v, t, qv, p)`` in ``(x, z, y)`` layout
    (supporting both padded equal-shape arrays and staggered ``(nx+1, nz, ny)`` /
    ``(nx, nz, ny+1)`` arrays) to physical tendency residuals ``(du, dv, dt, dqv)``
    with exact matching shapes and dtypes.
    """

    hidden_dim: int = 24
    num_blocks: int = 2
    kernel_size: tuple[int, int, int] = (3, 3, 3)
    mode: str = "conv"
    tendency_scales: tuple[float, float, float, float] = (
        2.0e-3,
        2.0e-3,
        2.0e-3,
        1.0e-6,
    )

    @nn.compact
    def __call__(
        self,
        u: Any,
        v: Any,
        t: Any,
        qv: Any,
        p: Any,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        u_arr = jnp.asarray(u)
        v_arr = jnp.asarray(v)
        t_arr = jnp.asarray(t)
        qv_arr = jnp.asarray(qv)
        p_arr = jnp.asarray(p)

        u_shape, u_dtype = u_arr.shape, u_arr.dtype
        v_shape, v_dtype = v_arr.shape, v_arr.dtype
        t_shape, t_dtype = t_arr.shape, t_arr.dtype
        qv_shape, qv_dtype = qv_arr.shape, qv_arr.dtype

        compute_dtype = jnp.result_type(u_dtype, v_dtype, t_dtype, qv_dtype, jnp.float32)

        u_m = _destagger_to_mass(u_arr, t_shape).astype(compute_dtype)
        v_m = _destagger_to_mass(v_arr, t_shape).astype(compute_dtype)
        t_m = t_arr.astype(compute_dtype)
        qv_m = _destagger_to_mass(qv_arr, t_shape).astype(compute_dtype)
        p_m = _destagger_to_mass(p_arr, t_shape).astype(compute_dtype)

        # Fixed physical scale normalization (preserves uniform shift signals).
        x = jnp.stack(
            (
                u_m / jnp.asarray(20.0, dtype=compute_dtype),
                v_m / jnp.asarray(20.0, dtype=compute_dtype),
                t_m / jnp.asarray(20.0, dtype=compute_dtype),
                qv_m / jnp.asarray(1.0e-2, dtype=compute_dtype),
                (p_m - jnp.asarray(50000.0, dtype=compute_dtype))
                / jnp.asarray(50000.0, dtype=compute_dtype),
            ),
            axis=-1,
        )

        h = nn.gelu(nn.Dense(self.hidden_dim, name="stem")(x))

        use_conv = (self.mode == "conv") and (h.ndim == 4)
        for i in range(self.num_blocks):
            if use_conv:
                # Add explicit batch axis so 3D depthwise Conv is 5D (N, X, Z, Y, C).
                delta = nn.Conv(
                    features=self.hidden_dim,
                    kernel_size=self.kernel_size,
                    padding="SAME",
                    feature_group_count=self.hidden_dim,
                    name=f"dwconv_{i}",
                )(h[None, ...])[0]
            else:
                delta = h
            delta = nn.LayerNorm(name=f"ln_{i}")(delta)
            delta = nn.Dense(2 * self.hidden_dim, name=f"pw1_{i}")(delta)
            delta = nn.gelu(delta)
            delta = nn.Dense(self.hidden_dim, name=f"pw2_{i}")(delta)
            h = h + delta

        h = nn.LayerNorm(name="out_norm")(h)

        # Zero-initialized output head guarantees exact pure-physics parity at step 0
        # while maintaining non-zero O(1) hidden activations for step-0 gradients.
        raw = nn.Dense(
            4,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            name="out_head",
        )(h)

        su, sv, st, sqv = (
            jnp.asarray(float(s), dtype=compute_dtype) for s in self.tendency_scales
        )
        du_m = raw[..., 0] * su
        dv_m = raw[..., 1] * sv
        dt_m = raw[..., 2] * st
        dqv_m = raw[..., 3] * sqv

        du = _restagger_from_mass(du_m, u_shape).astype(u_dtype)
        dv = _restagger_from_mass(dv_m, v_shape).astype(v_dtype)
        dt = dt_m.astype(t_dtype)
        dqv = _restagger_from_mass(dqv_m, qv_shape).astype(qv_dtype)
        return du, dv, dt, dqv


__all__ = [
    "NeuralPhysicsResidual",
    "annealed_sigmoid",
    "get_smooth_temperature",
    "is_smooth_physics_enabled",
    "smooth_abs",
    "smooth_clip",
    "smooth_context_jit",
    "smooth_physics_context",
    "smooth_physics_enabled",
    "smooth_pos",
    "smooth_where",
    "straight_through_where",
]
