"""Pure-JAX localized 3D Optimal Interpolation (3D-OI) baseline for WRF-JAX DA.

Implements the classical meteorological 3D-OI analysis equation:
    delta_x = B H^T (H B H^T + R)^{-1} (y - H(x_b))

where:
- ``B`` is a separable 3D Gaussian-localized background error covariance operator
  with per-variable prior standard deviations ``(sigma_u, sigma_v, sigma_t, sigma_qv)``,
- ``H`` and ``H^T`` are exact Jacobian-vector (``jax.jvp``) and vector-Jacobian
  (``jax.vjp``) linearizations of any differentiable observation operator ``h_op``
  (ERA5 pressure levels, HRRR surface/REFC, NEXRAD dBZ),
- ``(H B H^T + R)^{-1} d`` is solved matrix-free via pure-JAX Conjugate Gradient
  (``jax.scipy.sparse.linalg.cg``),
- Zero-mask inputs guarantee exact identity (``state_a == state_b``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from wrf_jax.da.direct_inference import (
    _apply_mass_increment_to_state,
    _extract_mass_state_tuple,
)
from wrf_jax.da.obs_operators import (
    _destagger_u,
    _destagger_v,
    _state_to_dict,
)
from wrf_jax.da.observer_pde import (
    _OBS_VAR_SCALES,
    compute_mask_gate,
)
from wrf_jax.physics.module_fddagd_driver import (
    _match_stagger_u,
    _match_stagger_v,
)


def _gaussian_blur_1d_symmetric(arr: jax.Array, sigma_grid: float, axis: int) -> jax.Array:
    """Apply a symmetric 1D Gaussian correlation filter along ``axis`` via FFT."""
    n = int(arr.shape[axis])
    if n <= 1 or sigma_grid <= 0.0:
        return arr
    # Symmetric spectral Gaussian filter preserves PSD symmetry of B = B^{1/2} B^{T/2}.
    freqs = jnp.fft.fftfreq(n, d=1.0).astype(arr.dtype)
    # Use discrete cosine/Fourier kernel exp(-2 * pi^2 * sigma^2 * f^2) so DC = 1.0 and >= 0.
    w = jnp.exp(-jnp.asarray(2.0 * (jnp.pi ** 2) * (sigma_grid ** 2), dtype=arr.dtype) * (freqs ** 2))
    # Normalize variance roughly so amplitude stays well-conditioned while remaining PSD.
    w = w / jnp.maximum(jnp.sqrt(jnp.mean(w * w)), jnp.asarray(1.0e-6, dtype=arr.dtype))
    shape = [1] * arr.ndim
    shape[axis] = n
    w = w.reshape(tuple(shape))
    spec = jnp.fft.fft(arr, axis=axis)
    filtered = jnp.fft.ifft(spec * w, axis=axis).real
    return filtered.astype(arr.dtype)


def _apply_localized_B(
    delta_mass: jax.Array,
    *,
    bg_std: tuple[float, float, float, float],
    loc_len_grid: float,
    vert_loc_grid: float,
) -> jax.Array:
    """Symmetric positive-definite localized background covariance operator ``B(v)``."""
    dtype = delta_mass.dtype
    stds = jnp.asarray(bg_std, dtype=dtype)
    var = stds * stds
    # Apply B^{1/2} in spatial/vertical dimensions and scale by prior variance.
    out = delta_mass
    if loc_len_grid > 0.0:
        out = _gaussian_blur_1d_symmetric(out, loc_len_grid, axis=0)
        out = _gaussian_blur_1d_symmetric(out, loc_len_grid, axis=2)
    if vert_loc_grid > 0.0:
        out = _gaussian_blur_1d_symmetric(out, vert_loc_grid, axis=1)
    return out * var[None, None, None, :]


def _build_mass_meta(state_b: Any) -> tuple[dict[str, Any], jax.Array]:
    """Extract mass-grid ``(u, v, t, qv)`` stack and re-staggering metadata."""
    sd = _state_to_dict(state_b)
    u_key = next((k for k in ("u_2", "u", "u_1") if k in sd and sd[k] is not None), None)
    v_key = next((k for k in ("v_2", "v", "v_1") if k in sd and sd[k] is not None), None)
    t_key = next((k for k in ("t_2", "t", "t_1") if k in sd and sd[k] is not None), None)
    if t_key is None:
        raise KeyError("state_b must contain potential temperature ('t_2' or 't')")

    t_arr = jnp.asarray(sd[t_key])
    dtype = t_arr.dtype
    u_arr = jnp.asarray(sd[u_key]) if u_key is not None else jnp.zeros_like(t_arr)
    v_arr = jnp.asarray(sd[v_key]) if v_key is not None else jnp.zeros_like(t_arr)

    has_moist = (
        "moist" in sd
        and sd["moist"] is not None
        and jnp.asarray(sd["moist"]).ndim >= 4
        and jnp.asarray(sd["moist"]).shape[-1] > 1
    )
    moist_arr = jnp.asarray(sd["moist"]) if has_moist else None
    qv_key = "qvapor" if ("qvapor" in sd and sd["qvapor"] is not None) else None

    u_m, v_m, t_m, qv_m = _extract_mass_state_tuple(state_b)
    x_mass = jnp.stack([u_m, v_m, t_m, qv_m], axis=-1).astype(dtype)
    meta = {
        "u_key": u_key,
        "v_key": v_key,
        "t_key": t_key,
        "qv_key": qv_key,
        "has_moist": has_moist,
        "u_shape": u_arr.shape,
        "u_dtype": u_arr.dtype,
        "v_shape": v_arr.shape,
        "v_dtype": v_arr.dtype,
        "t_shape": t_arr.shape,
        "t_dtype": t_arr.dtype,
        "qv_shape": qv_m.shape,
        "qv_dtype": moist_arr.dtype if (has_moist and moist_arr is not None) else qv_m.dtype,
        "dtype": dtype,
    }
    return meta, x_mass


def _obs_scale_for_key(key: str) -> float:
    base = str(key).split("__")[-1].lower()
    return float(_OBS_VAR_SCALES.get(base, 10.0))


def _broadcast_mask_and_target(
    pred: Any,
    obs: Any,
    obs_mask: Any,
) -> tuple[Any, Any, Any]:
    """Align ``obs`` and ``obs_mask`` PyTrees to the exact leaf structure of ``pred``."""
    if isinstance(pred, Mapping) and isinstance(obs, Mapping):
        common = sorted(set(pred.keys()) & set(obs.keys()))
        p_sub = {k: jnp.asarray(pred[k]) for k in common}
        o_sub = {k: jnp.asarray(obs[k], dtype=p_sub[k].dtype) for k in common}
        m_sub: dict[str, jax.Array] = {}
        r_sub: dict[str, jax.Array] = {}
        for k in common:
            p_arr = p_sub[k]
            if isinstance(obs_mask, Mapping):
                m_raw = obs_mask.get(k, jnp.ones_like(p_arr))
            else:
                m_raw = obs_mask
            m_sub[k] = jnp.broadcast_to(jnp.asarray(m_raw, dtype=p_arr.dtype), p_arr.shape)
            scale = _obs_scale_for_key(k)
            r_sub[k] = jnp.asarray(scale * scale, dtype=p_arr.dtype)
        return p_sub, o_sub, (m_sub, r_sub)

    p_leaves, p_def = jax.tree_util.tree_flatten(pred)
    o_leaves = jax.tree_util.tree_leaves(obs)
    m_leaves = jax.tree_util.tree_leaves(obs_mask)
    if len(m_leaves) == 1 and len(p_leaves) > 1:
        m_leaves = m_leaves * len(p_leaves)

    p_cast = [jnp.asarray(p) for p in p_leaves]
    o_cast = [jnp.asarray(o, dtype=p.dtype) for p, o in zip(p_cast, o_leaves)]
    m_cast = [
        jnp.broadcast_to(jnp.asarray(m, dtype=p.dtype), p.shape)
        for p, m in zip(p_cast, m_leaves)
    ]
    r_cast = [jnp.asarray(20.0 * 20.0, dtype=p.dtype) for p in p_cast]
    return (
        jax.tree_util.tree_unflatten(p_def, p_cast),
        jax.tree_util.tree_unflatten(p_def, o_cast),
        (
            jax.tree_util.tree_unflatten(p_def, m_cast),
            jax.tree_util.tree_unflatten(p_def, r_cast),
        ),
    )


@dataclass(frozen=True)
class OptimalInterpolationBaseline:
    """Classical pure-JAX localized 3D Optimal Interpolation (3D-OI) baseline.

    Solves ``delta_x = B H^T (H B H^T + R)^{-1} (y - H(x_b))`` using a Gaussian
    spatially localized background error covariance ``B`` and matrix-free Conjugate
    Gradient over exact ``jax.jvp`` / ``jax.vjp`` linearizations of ``h_op``.
    """

    loc_len_grid: float = 3.0
    vert_loc_grid: float = 1.0
    bg_std: tuple[float, float, float, float] = (3.5, 3.5, 2.0, 1.5e-3)
    obs_err_factor: float = 0.35
    cg_maxiter: int = 12
    cg_tol: float = 1.0e-4
    max_increment_scales: tuple[float, float, float, float] = (15.0, 15.0, 10.0, 5.0e-3)

    def analyze(
        self,
        state_b: Any,
        obs: Any,
        obs_mask: Any,
        h_op: Callable[[Any], Any],
    ) -> Any:
        """Compute the 3D-OI analysis ``state_a = state_b + delta_x``."""
        meta, x_b_mass = _build_mass_meta(state_b)
        dtype = meta["dtype"]
        _, gate = compute_mask_gate(obs_mask, dtype=dtype)

        def _h_mass(x_mass: jax.Array) -> Any:
            st_cand = _apply_mass_increment_to_state(state_b, x_mass - x_b_mass, meta)
            pred_raw = h_op(st_cand)
            if isinstance(pred_raw, Mapping) and isinstance(obs, Mapping):
                common = sorted(set(pred_raw.keys()) & set(obs.keys()))
                return {k: jnp.asarray(pred_raw[k]) for k in common}
            return pred_raw

        yb, vjp_fn = jax.vjp(_h_mass, x_b_mass)
        yb_aligned, obs_aligned, (mask_aligned, r_var_tree) = _broadcast_mask_and_target(
            yb, obs, obs_mask
        )

        # Innovation vector d = M * (y - H(x_b))
        innov_tree = jax.tree_util.tree_map(
            lambda m, y, hb: m * (y - hb),
            mask_aligned,
            obs_aligned,
            yb_aligned,
        )

        r_factor = float(self.obs_err_factor) ** 2

        def _matvec(w_tree: Any) -> Any:
            mw = jax.tree_util.tree_map(lambda m, w: m * w, mask_aligned, w_tree)
            (ht_mw,) = vjp_fn(mw)
            b_ht_mw = _apply_localized_B(
                ht_mw,
                bg_std=self.bg_std,
                loc_len_grid=self.loc_len_grid,
                vert_loc_grid=self.vert_loc_grid,
            )
            _, h_b_ht_mw = jax.jvp(_h_mass, (x_b_mass,), (b_ht_mw,))
            return jax.tree_util.tree_map(
                lambda m, hbhtw, r_var, w: m * hbhtw + jnp.maximum(r_var * r_factor, jnp.asarray(1.0e-6, dtype=w.dtype)) * w,
                mask_aligned,
                h_b_ht_mw,
                r_var_tree,
                w_tree,
            )

        w_sol, _ = jax.scipy.sparse.linalg.cg(
            _matvec,
            innov_tree,
            maxiter=int(self.cg_maxiter),
            tol=float(self.cg_tol),
        )
        mw_sol = jax.tree_util.tree_map(lambda m, w: m * w, mask_aligned, w_sol)
        (ht_sol,) = vjp_fn(mw_sol)
        delta_raw = _apply_localized_B(
            ht_sol,
            bg_std=self.bg_std,
            loc_len_grid=self.loc_len_grid,
            vert_loc_grid=self.vert_loc_grid,
        )

        scales = jnp.asarray(self.max_increment_scales, dtype=dtype)
        delta_mass = gate * scales * jnp.tanh(delta_raw / jnp.maximum(scales, jnp.asarray(1.0e-8, dtype=dtype)))
        return _apply_mass_increment_to_state(state_b, delta_mass, meta)

    def __call__(
        self,
        state_b: Any,
        obs: Any,
        obs_mask: Any,
        h_op: Callable[[Any], Any],
    ) -> Any:
        return self.analyze(state_b, obs, obs_mask, h_op)


__all__ = [
    "OptimalInterpolationBaseline",
]
