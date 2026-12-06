"""Neural Nudging / Observer PDE Data Assimilation module (F12).

Implements continuous-time data assimilation formulated as an Observer PDE:
    d x / d t = F_WRF(x) + G_theta(x, y - H(x), M)

where ``G_theta`` produces uncoupled WRF FDDA grid-nudging tendencies
``{"rundgdten", "rvndgdten", "rthndgdten", "rqvndgdten"}`` coupled natively
into the differentiable WRF-JAX RK3 step via ``make_differentiable_step(..., nudging_fn=...)``
and ``wrf_jax.physics.module_fddagd_driver``.

Also provides:
- Shared polymorphic observation-misfit & exact JAX adjoint feature extraction
  (supporting both ``dict[str, Array]`` like ``H_ERA5`` and single ``Array``
  like ``H_NEXRAD``),
- ``StaticNudgingBaseline`` for apples-to-apples comparison against traditional
  constant-gain relaxation / OI nudging,
- ``make_nudging_fn`` helper for rollout integration.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from flax import linen as nn
import jax
import jax.numpy as jnp

from wrf_jax.da.obs_operators import (
    _destagger_u,
    _destagger_v,
    _state_to_dict,
)
from wrf_jax.physics.module_fddagd_driver import (
    _match_stagger_u,
    _match_stagger_v,
)

# Characteristic physical scales for normalizing observation innovations.
_OBS_VAR_SCALES: dict[str, float] = {
    "u": 10.0,
    "v": 10.0,
    "t": 5.0,
    "qv": 5.0e-3,
    "qvapor": 5.0e-3,
    "z": 100.0,
    "dbz": 20.0,
    "refc": 20.0,
}


def compute_mask_gate(obs_mask: Any, dtype: Any) -> tuple[jax.Array, jax.Array]:
    """Compute total mask weight and smooth activity gate in ``[0, 1)``.

    Returns ``(mask_sum, gate)`` where ``gate = mask_sum / (mask_sum + 1e-8)``.
    When all entries of ``obs_mask`` are zero, ``gate == 0.0`` identically and
    all gradients are finite (no ``0/0`` division).
    """
    leaves = jax.tree_util.tree_leaves(obs_mask)
    if not leaves:
        zero = jnp.asarray(0.0, dtype=dtype)
        return zero, zero
    mask_sum = sum(
        (jnp.sum(jnp.maximum(jnp.asarray(leaf, dtype=dtype), 0.0)) for leaf in leaves),
        jnp.asarray(0.0, dtype=dtype),
    )
    gate = mask_sum / (mask_sum + jnp.asarray(1.0e-8, dtype=dtype))
    return mask_sum, gate


def _pair_obs_leaves(
    pred: Any,
    obs: Any,
    obs_mask: Any,
) -> list[tuple[str, jax.Array, jax.Array, jax.Array, float]]:
    """Pair predicted observations, target observations, and masks polymorphically.

    Supports:
    - ``dict[str, Array]`` (e.g. ``H_ERA5`` returning ``{u, v, t, qv, z}``),
    - single ``Array`` (e.g. ``H_NEXRAD`` returning 3D or 2D dBZ),
    - arbitrary matching PyTrees.
    """
    pairs: list[tuple[str, jax.Array, jax.Array, jax.Array, float]] = []

    if isinstance(pred, Mapping) and isinstance(obs, Mapping):
        common_keys = sorted(set(pred.keys()) & set(obs.keys()))
        for key in common_keys:
            p_arr = jnp.asarray(pred[key])
            o_arr = jnp.asarray(obs[key], dtype=p_arr.dtype)
            if isinstance(obs_mask, Mapping):
                m_raw = obs_mask.get(key, jnp.ones_like(p_arr))
            else:
                m_raw = obs_mask
            m_arr = jnp.broadcast_to(jnp.asarray(m_raw, dtype=p_arr.dtype), p_arr.shape)
            base_key = str(key).split("__")[-1].lower()
            scale = _OBS_VAR_SCALES.get(base_key, 10.0)
            pairs.append((str(key), p_arr, o_arr, m_arr, scale))
        return pairs

    pred_leaves = jax.tree_util.tree_leaves(pred)
    obs_leaves = jax.tree_util.tree_leaves(obs)
    mask_leaves = jax.tree_util.tree_leaves(obs_mask)
    if len(mask_leaves) == 1 and len(pred_leaves) > 1:
        mask_leaves = mask_leaves * len(pred_leaves)

    for idx, (p_raw, o_raw, m_raw) in enumerate(zip(pred_leaves, obs_leaves, mask_leaves)):
        p_arr = jnp.asarray(p_raw)
        o_arr = jnp.asarray(o_raw, dtype=p_arr.dtype)
        m_arr = jnp.broadcast_to(jnp.asarray(m_raw, dtype=p_arr.dtype), p_arr.shape)
        pairs.append((f"leaf_{idx}", p_arr, o_arr, m_arr, 20.0))
    return pairs


def _replace_state_vars(
    state: Any,
    u_key: str | None,
    v_key: str | None,
    t_key: str | None,
    qv_key: str | None,
    has_moist: bool,
    u_val: jax.Array,
    v_val: jax.Array,
    t_val: jax.Array,
    qv_val: jax.Array,
    moist_val: jax.Array | None,
) -> Any:
    """Pure-JAX replacement of prognostic variables inside ModelState or dict."""
    updates: dict[str, Any] = {}
    if u_key is not None:
        updates[u_key] = u_val
    if v_key is not None:
        updates[v_key] = v_val
    if t_key is not None:
        updates[t_key] = t_val
    if has_moist and moist_val is not None:
        updates["moist"] = moist_val
    if qv_key is not None:
        updates[qv_key] = qv_val

    if hasattr(state, "with_arrays") and callable(state.with_arrays):
        return state.with_arrays(updates)
    if isinstance(state, Mapping):
        out = dict(state)
        out.update(updates)
        return out
    raise TypeError(f"Unsupported state type: {type(state)!r}")


def _project_innovation_to_mass_grid(
    pairs: list[tuple[str, jax.Array, jax.Array, jax.Array, float]],
    nx_m: int,
    nz: int,
    ny_m: int,
    dtype: Any,
) -> jax.Array:
    """Summarize masked normalized observation innovations onto ``(nx_m, nz, ny_m)``."""
    acc = jnp.zeros((nx_m, nz, ny_m), dtype=dtype)
    if not pairs:
        return acc

    count = 0
    for _, p_arr, o_arr, m_arr, scale in pairs:
        innov = m_arr * (o_arr - p_arr) / jnp.asarray(scale, dtype=p_arr.dtype)
        innov = innov.astype(dtype)
        if innov.shape == (nx_m, nz, ny_m):
            mapped = innov
        elif innov.ndim == 3 and innov.shape[0] == nx_m and innov.shape[2] == ny_m:
            # Pressure-level observation (nx, n_plev, ny) -> broadcast column mean to nz.
            mapped = jnp.broadcast_to(jnp.mean(innov, axis=1, keepdims=True), (nx_m, nz, ny_m))
        elif innov.ndim == 2 and innov.shape == (nx_m, ny_m):
            # 2D surface / composite radar observation (nx, ny) -> broadcast along z.
            mapped = jnp.broadcast_to(innov[:, None, :], (nx_m, nz, ny_m))
        else:
            mapped = jnp.full((nx_m, nz, ny_m), jnp.mean(innov), dtype=dtype)
        acc = acc + mapped
        count += 1

    return jnp.tanh(acc / jnp.asarray(max(count, 1), dtype=dtype))


def _normalize_adjoint(g: jax.Array, dtype: Any) -> jax.Array:
    """Smoothly normalize an adjoint field to O(1) while preserving exact zero."""
    g_cast = jnp.asarray(g, dtype=dtype)
    rms = jnp.sqrt(jnp.mean(g_cast * g_cast) + jnp.asarray(1.0e-8, dtype=dtype))
    return jnp.tanh(g_cast / rms)


def extract_da_features(
    state: Any,
    obs: Any,
    obs_mask: Any,
    h_op: Callable[[Any], Any],
) -> dict[str, Any]:
    """Compute mass-grid state features, exact JAX observation adjoint, and mask gate.

    Shared by ``NeuralObserverPDE``, ``StaticNudgingBaseline``, ``DirectInferenceDA``,
    and ``UnrolledVariationalDA``.

    Returns a dictionary containing:
    - ``features``: ``(nx_m, nz, ny_m, 10)`` float tensor on mass grid.
    - ``adj_mass``: ``(nx_m, nz, ny_m, 5)`` normalized adjoint ``(g_u, g_v, g_t, g_qv, g_hydro)``.
    - ``innov_spatial``: ``(nx_m, nz, ny_m)`` bounded spatial innovation summary.
    - ``gate``: scalar mask gate in ``[0, 1)`` (exact ``0.0`` when ``obs_mask == 0``).
    - ``meta``: dict with original keys, shapes, and dtypes for exact re-staggering.
    """
    state_dict = _state_to_dict(state)

    u_key = next((k for k in ("u_2", "u", "u_1") if k in state_dict and state_dict[k] is not None), None)
    v_key = next((k for k in ("v_2", "v", "v_1") if k in state_dict and state_dict[k] is not None), None)
    t_key = next((k for k in ("t_2", "t", "t_1") if k in state_dict and state_dict[k] is not None), None)
    if t_key is None:
        raise KeyError("state must contain potential temperature ('t_2' or 't')")

    t_arr = jnp.asarray(state_dict[t_key])
    dtype = t_arr.dtype
    nx_m, nz, ny_m = t_arr.shape[-3], t_arr.shape[-2], t_arr.shape[-1]

    u_arr = jnp.asarray(state_dict[u_key]) if u_key is not None else jnp.zeros_like(t_arr)
    v_arr = jnp.asarray(state_dict[v_key]) if v_key is not None else jnp.zeros_like(t_arr)

    has_moist = (
        "moist" in state_dict
        and state_dict["moist"] is not None
        and jnp.asarray(state_dict["moist"]).ndim >= 4
        and jnp.asarray(state_dict["moist"]).shape[-1] > 1
    )
    moist_arr = jnp.asarray(state_dict["moist"]) if has_moist else None
    qv_key = "qvapor" if ("qvapor" in state_dict and state_dict["qvapor"] is not None) else None

    if has_moist and moist_arr is not None:
        qv_arr = moist_arr[..., 1]
    elif qv_key is not None:
        qv_arr = jnp.asarray(state_dict[qv_key])
    else:
        qv_arr = jnp.zeros_like(t_arr)

    mask_sum, gate = compute_mask_gate(obs_mask, dtype=dtype)
    denom = jnp.maximum(mask_sum, jnp.asarray(1.0, dtype=dtype))

    # Exact first-order observation adjoint w.r.t. prognostic variables.
    def _obs_misfit_and_innov(
        u_in: jax.Array,
        v_in: jax.Array,
        t_in: jax.Array,
        qv_in: jax.Array,
        moist_in: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array]:
        st_in = _replace_state_vars(
            state,
            u_key=u_key,
            v_key=v_key,
            t_key=t_key,
            qv_key=qv_key,
            has_moist=has_moist,
            u_val=u_in,
            v_val=v_in,
            t_val=t_in,
            qv_val=qv_in,
            moist_val=moist_in,
        )
        pred = h_op(st_in)
        pairs = _pair_obs_leaves(pred, obs, obs_mask)
        loss = jnp.asarray(0.0, dtype=dtype)
        for _, p_arr, o_arr, m_arr, scale in pairs:
            diff = m_arr * (p_arr - o_arr) / jnp.asarray(scale, dtype=p_arr.dtype)
            loss = loss + jnp.asarray(0.5, dtype=dtype) * jnp.sum(diff.astype(dtype) ** 2)
        loss = loss / denom
        innov_sp = _project_innovation_to_mass_grid(pairs, nx_m, nz, ny_m, dtype)
        return loss, innov_sp

    (_, innov_spatial), grads = jax.value_and_grad(
        _obs_misfit_and_innov,
        argnums=(0, 1, 2, 3, 4) if has_moist else (0, 1, 2, 3),
        has_aux=True,
    )(u_arr, v_arr, t_arr, qv_arr, moist_arr)

    if has_moist:
        gu_raw, gv_raw, gt_raw, gqv_raw, gmoist_raw = grads
        gqv_comb = gqv_raw + gmoist_raw[..., 1]
        g_qr_raw = gmoist_raw[..., 3] if gmoist_raw.shape[-1] > 3 else jnp.zeros_like(t_arr)
        g_qs_raw = gmoist_raw[..., 5] if gmoist_raw.shape[-1] > 5 else jnp.zeros_like(t_arr)
        g_qg_raw = gmoist_raw[..., 6] if gmoist_raw.shape[-1] > 6 else jnp.zeros_like(t_arr)
        ghydro_raw = g_qr_raw + g_qs_raw + g_qg_raw
    else:
        gu_raw, gv_raw, gt_raw, gqv_comb = grads
        g_qr_raw = jnp.zeros_like(t_arr)
        g_qs_raw = jnp.zeros_like(t_arr)
        g_qg_raw = jnp.zeros_like(t_arr)
        ghydro_raw = jnp.zeros_like(t_arr)

    # Negate for descent direction (-grad J_obs) and stop second-order backprop
    # through H_op interpolation while preserving exact dL/dtheta.
    g_u_m = jax.lax.stop_gradient(-_destagger_u(gu_raw, nx_m, ny_m).astype(dtype))
    g_v_m = jax.lax.stop_gradient(-_destagger_v(gv_raw, nx_m, ny_m).astype(dtype))
    g_t_m = jax.lax.stop_gradient(-gt_raw.astype(dtype))
    g_qv_m = jax.lax.stop_gradient(-gqv_comb.astype(dtype))
    g_hydro_m = jax.lax.stop_gradient(-ghydro_raw.astype(dtype))
    g_qr_m = jax.lax.stop_gradient(-g_qr_raw.astype(dtype))
    g_qs_m = jax.lax.stop_gradient(-g_qs_raw.astype(dtype))
    g_qg_m = jax.lax.stop_gradient(-g_qg_raw.astype(dtype))
    innov_spatial = jax.lax.stop_gradient(innov_spatial)

    g_u_n = _normalize_adjoint(g_u_m, dtype)
    g_v_n = _normalize_adjoint(g_v_m, dtype)
    g_t_n = _normalize_adjoint(g_t_m, dtype)
    g_qv_n = _normalize_adjoint(g_qv_m, dtype)
    g_hydro_n = _normalize_adjoint(g_hydro_m, dtype)
    g_qr_n = _normalize_adjoint(g_qr_m, dtype)
    g_qs_n = _normalize_adjoint(g_qs_m, dtype)
    g_qg_n = _normalize_adjoint(g_qg_m, dtype)

    u_m = _destagger_u(u_arr, nx_m, ny_m).astype(dtype)
    v_m = _destagger_v(v_arr, nx_m, ny_m).astype(dtype)
    t_m = t_arr.astype(dtype)
    qv_m = qv_arr.astype(dtype)

    adj_mass = jnp.stack([g_u_n, g_v_n, g_t_n, g_qv_n, g_hydro_n], axis=-1)
    adj_hydro_species = jnp.stack([g_qr_n, g_qs_n, g_qg_n], axis=-1)
    features = jnp.stack(
        [
            u_m / jnp.asarray(10.0, dtype=dtype),
            v_m / jnp.asarray(10.0, dtype=dtype),
            t_m / jnp.asarray(10.0, dtype=dtype),
            qv_m * jnp.asarray(100.0, dtype=dtype),
            g_u_n,
            g_v_n,
            g_t_n,
            g_qv_n,
            g_hydro_n,
            innov_spatial,
        ],
        axis=-1,
    )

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
        "qv_shape": qv_arr.shape,
        "qv_dtype": moist_arr.dtype if (has_moist and moist_arr is not None) else qv_arr.dtype,
        "dtype": dtype,
    }
    return {
        "features": features,
        "adj_mass": adj_mass,
        "adj_hydro_species": adj_hydro_species,
        "innov_spatial": innov_spatial,
        "gate": gate,
        "meta": meta,
    }


class NeuralObserverPDE(nn.Module):
    """Continuous-time Neural Nudging / Observer PDE module (F12).

    Maps ``(state, obs, obs_mask, h_op)`` to uncoupled WRF FDDA tendencies
    ``{"rundgdten", "rvndgdten", "rthndgdten", "rqvndgdten"}`` using:
    1. Exact JAX adjoint back-projection ``-grad_x J_obs(x)``,
    2. A lightweight 3D convolutional residual block capturing flow-dependent,
       spatially correlated, cross-variable error covariances,
    3. A physics-aligned learnable linear skip gain + cross-variable coupling,
    4. Smooth mask gating ``mask_sum / (mask_sum + 1e-8)`` guaranteeing exact
       zero tendencies and 100% finite gradients when ``obs_mask == 0``.
    """

    hidden_dim: int = 24
    max_tendency_scales: tuple[float, float, float, float] = (0.1, 0.1, 0.1, 1.0e-4)
    init_linear_gain: float = 5.0e-2
    use_spatial_conv: bool = True
    include_hydrometeors: bool = False
    max_hydro_scales: tuple[float, float, float] = (5.0e-5, 5.0e-5, 5.0e-5)

    @nn.compact
    def __call__(
        self,
        state: Any,
        obs: Any,
        obs_mask: Any,
        h_op: Callable[[Any], Any],
    ) -> dict[str, jax.Array]:
        extracted = extract_da_features(state, obs, obs_mask, h_op)
        features = extracted["features"]          # (nx, nz, ny, 10)
        adj_mass = extracted["adj_mass"]          # (nx, nz, ny, 5)
        adj_hydro = extracted["adj_hydro_species"]  # (nx, nz, ny, 3)
        innov_spatial = extracted["innov_spatial"]  # (nx, nz, ny)
        gate = extracted["gate"]
        meta = extracted["meta"]
        dtype = meta["dtype"]

        # 3D convolutional residual block for spatially correlated cross-variable nudging.
        ksize = (3, 3, 3) if self.use_spatial_conv else (1, 1, 1)
        h = nn.Conv(
            features=self.hidden_dim,
            kernel_size=ksize,
            padding="SAME",
            dtype=dtype,
            param_dtype=jnp.float32,
            name="conv_in",
        )(features)
        h = nn.LayerNorm(dtype=dtype, param_dtype=jnp.float32, name="norm_1")(h)
        h = nn.silu(h)
        h = nn.Conv(
            features=self.hidden_dim,
            kernel_size=ksize,
            padding="SAME",
            dtype=dtype,
            param_dtype=jnp.float32,
            name="conv_mid",
        )(h)
        h = nn.silu(h)
        delta_nn = nn.Conv(
            features=4,
            kernel_size=(1, 1, 1),
            padding="SAME",
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            dtype=dtype,
            param_dtype=jnp.float32,
            name="conv_out",
        )(h)

        # Physics-aligned learnable linear skip gains (immediate non-zero downhill grad on step 0).
        linear_gain = self.param(
            "linear_gain",
            nn.initializers.constant(self.init_linear_gain),
            (4,),
            jnp.float32,
        ).astype(dtype)
        innov_gain = self.param(
            "innov_gain",
            nn.initializers.constant(self.init_linear_gain),
            (4,),
            jnp.float32,
        ).astype(dtype)
        cross_gain = self.param(
            "cross_gain",
            nn.initializers.zeros,
            (5, 4),
            jnp.float32,
        ).astype(dtype)

        linear_skip = adj_mass[..., :4] * linear_gain
        innov_skip = innov_spatial[..., None] * innov_gain
        cross_skip = jnp.einsum("...c,cd->...d", adj_mass, cross_gain)

        raw = delta_nn + linear_skip + innov_skip + cross_skip
        scales = jnp.asarray(self.max_tendency_scales, dtype=dtype)
        tend_mass = gate * scales * jnp.tanh(raw)

        rundgdten = _match_stagger_u(tend_mass[..., 0], meta["u_shape"], meta["u_dtype"])
        rvndgdten = _match_stagger_v(tend_mass[..., 1], meta["v_shape"], meta["v_dtype"])
        rthndgdten = tend_mass[..., 2].astype(meta["t_dtype"])
        rqvndgdten = tend_mass[..., 3].astype(meta["qv_dtype"])

        out = {
            "rundgdten": rundgdten,
            "rvndgdten": rvndgdten,
            "rthndgdten": rthndgdten,
            "rqvndgdten": rqvndgdten,
        }
        if self.include_hydrometeors:
            hydro_nn = nn.Conv(
                features=3,
                kernel_size=(1, 1, 1),
                padding="SAME",
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
                dtype=dtype,
                param_dtype=jnp.float32,
                name="hydro_out",
            )(h)
            hydro_gain = self.param(
                "hydro_gain",
                nn.initializers.constant(self.init_linear_gain),
                (3,),
                jnp.float32,
            ).astype(dtype)
            hydro_cross = self.param(
                "hydro_cross",
                nn.initializers.zeros,
                (3, 3),
                jnp.float32,
            ).astype(dtype)
            raw_hydro = hydro_nn + adj_hydro * hydro_gain + jnp.einsum("...c,cd->...d", adj_hydro, hydro_cross)
            hydro_scales = jnp.asarray(self.max_hydro_scales, dtype=dtype)
            tend_hydro = gate * hydro_scales * jnp.tanh(raw_hydro)
            hydro_dtype = meta["qv_dtype"]
            out["rqrndgdten"] = tend_hydro[..., 0].astype(hydro_dtype)
            out["rqsndgdten"] = tend_hydro[..., 1].astype(hydro_dtype)
            out["rqgndgdten"] = tend_hydro[..., 2].astype(hydro_dtype)
        return out


@dataclass(frozen=True)
class StaticNudgingBaseline:
    """Traditional constant-gain FDDA relaxation / OI baseline (zero learned params).

    Applies fixed relaxation gains along the exact observation adjoint direction
    ``-grad_x J_obs(x)`` for apples-to-apples comparison against ``NeuralObserverPDE``.
    """

    gain_u: float = 5.0e-4
    gain_v: float = 5.0e-4
    gain_t: float = 5.0e-4
    gain_qv: float = 5.0e-6
    max_tendency_scales: tuple[float, float, float, float] = (0.05, 0.05, 0.05, 5.0e-5)

    def __call__(
        self,
        state: Any,
        obs: Any,
        obs_mask: Any,
        h_op: Callable[[Any], Any],
    ) -> dict[str, jax.Array]:
        extracted = extract_da_features(state, obs, obs_mask, h_op)
        adj_mass = extracted["adj_mass"]
        gate = extracted["gate"]
        meta = extracted["meta"]
        dtype = meta["dtype"]

        gains = jnp.asarray(
            [self.gain_u, self.gain_v, self.gain_t, self.gain_qv],
            dtype=dtype,
        )
        scales = jnp.asarray(self.max_tendency_scales, dtype=dtype)
        raw = adj_mass[..., :4] * gains
        tend_mass = gate * scales * jnp.tanh(raw / jnp.maximum(scales, jnp.asarray(1.0e-8, dtype=dtype)))

        return {
            "rundgdten": _match_stagger_u(tend_mass[..., 0], meta["u_shape"], meta["u_dtype"]),
            "rvndgdten": _match_stagger_v(tend_mass[..., 1], meta["v_shape"], meta["v_dtype"]),
            "rthndgdten": tend_mass[..., 2].astype(meta["t_dtype"]),
            "rqvndgdten": tend_mass[..., 3].astype(meta["qv_dtype"]),
        }

    def make_nudging_fn(
        self,
        obs: Any,
        obs_mask: Any,
        h_op: Callable[[Any], Any],
    ) -> Callable[[Any, Any, Any], dict[str, jax.Array]]:
        """Return a ``nudging_fn(state, params, forcing)`` compatible with ``make_differentiable_step``."""
        def _nudging_fn(state: Any, params: Any = None, forcing: Any = None) -> dict[str, jax.Array]:
            del params
            obs_curr = forcing["obs"] if isinstance(forcing, Mapping) and "obs" in forcing else obs
            mask_curr = forcing["obs_mask"] if isinstance(forcing, Mapping) and "obs_mask" in forcing else obs_mask
            return self(state, obs_curr, mask_curr, h_op)

        return _nudging_fn


def make_nudging_fn(
    observer_or_apply: Any,
    obs: Any,
    obs_mask: Any,
    h_op: Callable[[Any], Any],
    *,
    obs_schedule_fn: Callable[[Any, Any, Any, Any], tuple[Any, Any]] | None = None,
) -> Callable[[Any, Any, Any], dict[str, jax.Array]]:
    """Wrap a ``NeuralObserverPDE`` (or its ``apply`` callable) as a rollout ``nudging_fn``.

    The returned ``nudging_fn(state, params, forcing)`` plugs directly into
    ``wrf_jax.differentiable.rollout.make_differentiable_step(..., nudging_fn=...)``
    and ``wrf_jax.physics.module_fddagd_driver.fddagd_driver(..., nudging_fn=...)``.
    """
    apply_fn = observer_or_apply.apply if hasattr(observer_or_apply, "apply") else observer_or_apply

    def _nudging_fn(state: Any, params: Any, forcing: Any = None) -> dict[str, jax.Array]:
        if obs_schedule_fn is not None:
            obs_curr, mask_curr = obs_schedule_fn(state, forcing, obs, obs_mask)
        elif isinstance(forcing, Mapping) and "obs" in forcing:
            obs_curr = forcing["obs"]
            mask_curr = forcing.get("obs_mask", obs_mask)
        else:
            obs_curr = obs
            mask_curr = obs_mask
        return apply_fn(params, state, obs_curr, mask_curr, h_op)

    return _nudging_fn


__all__ = [
    "NeuralObserverPDE",
    "StaticNudgingBaseline",
    "compute_mask_gate",
    "extract_da_features",
    "make_nudging_fn",
]
