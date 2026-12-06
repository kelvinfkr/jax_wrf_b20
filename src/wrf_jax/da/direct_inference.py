"""Amortized Direct Inference & Unrolled Variational Data Assimilation (F13).

Implements two complementary pure-JAX differentiable DA architectures:
1. ``DirectInferenceDA``: One-shot amortized neural analysis
   ``x_a = x_b + gate(M) * A_psi(x_b, y - H(x_b), M, -grad J_obs(x_b))``
   producing a full 3D analysis increment in milliseconds.
2. ``UnrolledVariationalDA``: K-step unrolled learned variational / 4D-Var DA
   (Learned Primal-Dual / 4DVarNet style) alternating exact JAX observation
   adjoints ``-grad J_obs(x^(k))`` (optionally through a ``rollout_fn``) with
   learned 3D convolutional proximal/preconditioning updates and background
   regularization.

Both modules:
- Require zero constructor arguments (all hyperparameters have defaults),
- Accept polymorphic ``obs`` / ``obs_mask`` (``dict[str, Array]`` or single ``Array``),
- Preserve the exact ``ModelState`` / ``dict`` PyTree structure and array dtypes,
- Return exact identity (``state_a == state_b``) with 100% finite gradients when
  ``obs_mask`` is all zeros.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flax import linen as nn
import jax
import jax.numpy as jnp

from wrf_jax.da.obs_operators import (
    _destagger_u,
    _destagger_v,
    _state_to_dict,
)
from wrf_jax.da.observer_pde import extract_da_features
from wrf_jax.physics.module_fddagd_driver import (
    _match_stagger_u,
    _match_stagger_v,
    apply_nudging_tendencies_to_state,
)


class _ProximalConvBlock(nn.Module):
    """Lightweight 3D convolutional residual block for DA increment prediction."""

    hidden_dim: int = 24
    use_spatial_conv: bool = True

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        dtype = x.dtype
        ksize = (3, 3, 3) if self.use_spatial_conv else (1, 1, 1)
        h = nn.Conv(
            features=self.hidden_dim,
            kernel_size=ksize,
            padding="SAME",
            dtype=dtype,
            param_dtype=jnp.float32,
            name="conv_in",
        )(x)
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
        return nn.Conv(
            features=4,
            kernel_size=(1, 1, 1),
            padding="SAME",
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            dtype=dtype,
            param_dtype=jnp.float32,
            name="conv_out",
        )(h)


def _extract_mass_state_tuple(state: Any) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Extract ``(u_m, v_m, t_m, qv_m)`` on the mass grid ``(nx, nz, ny)``."""
    sd = _state_to_dict(state)
    t_key = next((k for k in ("t_2", "t", "t_1") if k in sd and sd[k] is not None), None)
    if t_key is None:
        raise KeyError("state must contain potential temperature ('t_2' or 't')")
    t_arr = jnp.asarray(sd[t_key])
    dtype = t_arr.dtype
    nx_m, _, ny_m = t_arr.shape[-3], t_arr.shape[-2], t_arr.shape[-1]

    u_key = next((k for k in ("u_2", "u", "u_1") if k in sd and sd[k] is not None), None)
    v_key = next((k for k in ("v_2", "v", "v_1") if k in sd and sd[k] is not None), None)
    u_m = _destagger_u(sd[u_key], nx_m, ny_m).astype(dtype) if u_key is not None else jnp.zeros_like(t_arr)
    v_m = _destagger_v(sd[v_key], nx_m, ny_m).astype(dtype) if v_key is not None else jnp.zeros_like(t_arr)

    if "moist" in sd and sd["moist"] is not None and jnp.asarray(sd["moist"]).ndim >= 4 and jnp.asarray(sd["moist"]).shape[-1] > 1:
        qv_m = jnp.asarray(sd["moist"], dtype=dtype)[..., 1]
    elif "qvapor" in sd and sd["qvapor"] is not None:
        qv_m = jnp.asarray(sd["qvapor"], dtype=dtype)
    else:
        qv_m = jnp.zeros_like(t_arr)

    return u_m, v_m, t_arr, qv_m


def _apply_mass_increment_to_state(
    state: Any,
    delta_mass: jax.Array,
    meta: dict[str, Any],
) -> Any:
    """Re-stagger mass-grid increments ``(nx, nz, ny, 4)`` and add to ``state``."""
    increments = {
        "rundgdten": _match_stagger_u(delta_mass[..., 0], meta["u_shape"], meta["u_dtype"]),
        "rvndgdten": _match_stagger_v(delta_mass[..., 1], meta["v_shape"], meta["v_dtype"]),
        "rthndgdten": delta_mass[..., 2].astype(meta["t_dtype"]),
        "rqvndgdten": delta_mass[..., 3].astype(meta["qv_dtype"]),
    }
    return apply_nudging_tendencies_to_state(state, increments, dt=1.0)


class DirectInferenceDA(nn.Module):
    """One-shot amortized Direct Inference DA module (F13).

    Produces an analyzed state ``state_a = state_b + delta_state`` in a single
    forward pass, combining exact JAX observation adjoints with a learned 3D
    convolutional analysis network.
    """

    hidden_dim: int = 24
    init_step_size: float = 1.0e-2
    max_increment_scales: tuple[float, float, float, float] = (15.0, 15.0, 10.0, 5.0e-3)
    use_spatial_conv: bool = True

    @nn.compact
    def __call__(
        self,
        state_b: Any,
        obs: Any,
        obs_mask: Any,
        h_op: Callable[[Any], Any],
    ) -> Any:
        extracted = extract_da_features(state_b, obs, obs_mask, h_op)
        features = extracted["features"]
        adj_mass = extracted["adj_mass"]
        innov_spatial = extracted["innov_spatial"]
        gate = extracted["gate"]
        meta = extracted["meta"]
        dtype = meta["dtype"]

        delta_nn = _ProximalConvBlock(
            hidden_dim=self.hidden_dim,
            use_spatial_conv=self.use_spatial_conv,
            name="analysis_net",
        )(features)

        step_size = self.param(
            "step_size",
            nn.initializers.constant(self.init_step_size),
            (4,),
            jnp.float32,
        ).astype(dtype)
        innov_gain = self.param(
            "innov_gain",
            nn.initializers.constant(self.init_step_size),
            (4,),
            jnp.float32,
        ).astype(dtype)
        cross_gain = self.param(
            "cross_gain",
            nn.initializers.zeros,
            (5, 4),
            jnp.float32,
        ).astype(dtype)

        linear_step = adj_mass[..., :4] * step_size
        innov_step = innov_spatial[..., None] * innov_gain
        cross_step = jnp.einsum("...c,cd->...d", adj_mass, cross_gain)

        raw = delta_nn + linear_step + innov_step + cross_step
        scales = jnp.asarray(self.max_increment_scales, dtype=dtype)
        delta_mass = gate * scales * jnp.tanh(raw)

        return _apply_mass_increment_to_state(state_b, delta_mass, meta)


class UnrolledVariationalDA(nn.Module):
    """K-step unrolled learned variational / 4D-Var DA module (F13).

    Iteratively refines ``state^(0) = state_b`` for ``num_steps`` unrolled
    variational updates:
        x^(k+1) = x^(k) + gate(M) * P_psi^(k)(x^(k), x^(k) - x_b, -grad J_obs(x^(k)))

    When ``rollout_fn`` is provided, ``J_obs`` is evaluated along the forecast
    trajectory ``h_op(rollout_fn(x^(k)))``, realizing an amortized unrolled 4D-Var
    solver.
    """

    num_steps: int = 3
    hidden_dim: int = 24
    init_step_size: float = 5.0e-2
    bg_weight: float = 0.01
    max_increment_scales: tuple[float, float, float, float] = (15.0, 15.0, 10.0, 5.0e-3)
    shared_weights: bool = False
    use_spatial_conv: bool = True

    @nn.compact
    def __call__(
        self,
        state_b: Any,
        obs: Any,
        obs_mask: Any,
        h_op: Callable[[Any], Any],
        rollout_fn: Callable[[Any], Any] | None = None,
    ) -> Any:
        eff_h_op = h_op if rollout_fn is None else (lambda st: h_op(rollout_fn(st)))
        u_b, v_b, t_b, qv_b = _extract_mass_state_tuple(state_b)

        state_curr = state_b
        n_iters = max(int(self.num_steps), 1)
        per_step_scales = tuple(s / float(n_iters) for s in self.max_increment_scales)

        if self.shared_weights:
            shared_block = _ProximalConvBlock(
                hidden_dim=self.hidden_dim,
                use_spatial_conv=self.use_spatial_conv,
                name="shared_prox",
            )

        for step_idx in range(n_iters):
            extracted = extract_da_features(state_curr, obs, obs_mask, eff_h_op)
            features = extracted["features"]
            adj_mass = extracted["adj_mass"]
            innov_spatial = extracted["innov_spatial"]
            gate = extracted["gate"]
            meta = extracted["meta"]
            dtype = meta["dtype"]

            u_k, v_k, t_k, qv_k = _extract_mass_state_tuple(state_curr)
            bg_dep = jnp.stack(
                [
                    (u_k - u_b) / jnp.asarray(10.0, dtype=dtype),
                    (v_k - v_b) / jnp.asarray(10.0, dtype=dtype),
                    (t_k - t_b) / jnp.asarray(10.0, dtype=dtype),
                    (qv_k - qv_b) * jnp.asarray(100.0, dtype=dtype),
                ],
                axis=-1,
            )
            prox_in = jnp.concatenate([features, bg_dep], axis=-1)

            if self.shared_weights:
                delta_nn = shared_block(prox_in)
                suffix = "shared" if step_idx == 0 else None
            else:
                delta_nn = _ProximalConvBlock(
                    hidden_dim=self.hidden_dim,
                    use_spatial_conv=self.use_spatial_conv,
                    name=f"prox_step_{step_idx}",
                )(prox_in)
                suffix = f"step_{step_idx}"

            if suffix is not None:
                step_size = self.param(
                    f"step_size_{suffix}",
                    nn.initializers.constant(self.init_step_size),
                    (4,),
                    jnp.float32,
                ).astype(dtype)
                innov_gain = self.param(
                    f"innov_gain_{suffix}",
                    nn.initializers.constant(self.init_step_size * 0.5),
                    (4,),
                    jnp.float32,
                ).astype(dtype)
                bg_reg = self.param(
                    f"bg_reg_{suffix}",
                    nn.initializers.constant(self.bg_weight),
                    (4,),
                    jnp.float32,
                ).astype(dtype)
                cross_gain = self.param(
                    f"cross_gain_{suffix}",
                    nn.initializers.zeros,
                    (5, 4),
                    jnp.float32,
                ).astype(dtype)

            raw = (
                delta_nn
                + adj_mass[..., :4] * step_size
                + innov_spatial[..., None] * innov_gain
                + jnp.einsum("...c,cd->...d", adj_mass, cross_gain)
                - bg_dep * jnp.abs(bg_reg)
            )
            scales = jnp.asarray(per_step_scales, dtype=dtype)
            delta_mass = gate * scales * jnp.tanh(raw)
            state_curr = _apply_mass_increment_to_state(state_curr, delta_mass, meta)

        return state_curr


__all__ = [
    "DirectInferenceDA",
    "UnrolledVariationalDA",
]
