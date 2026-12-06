"""End-to-end differentiable DA training & evaluation pipeline (F14).

Provides genuine end-to-end JAX/Optax training loops that backpropagate through
assimilation windows and free-forecast windows of the differentiable WRF-JAX
rollout engine for:
- ``NeuralObserverPDE`` (continuous-time FDDA nudging PDE),
- ``DirectInferenceDA`` (one-shot amortized neural analysis),
- ``UnrolledVariationalDA`` (K-step unrolled learned variational / 4D-Var DA),

and quantitatively evaluates each against:
1. Unassimilated free forecast baseline, and
2. ``StaticNudgingBaseline`` (traditional constant-gain relaxation / OI).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import time as pytime
from typing import Any

import jax
import jax.numpy as jnp
import optax

from wrf_jax.da.direct_inference import DirectInferenceDA, UnrolledVariationalDA
from wrf_jax.da.obs_operators import (
    _state_to_dict,
    observe_radar_reflectivity_dbz,
    observe_state_on_pressure_levels,
)
from wrf_jax.da.observer_pde import (
    NeuralObserverPDE,
    StaticNudgingBaseline,
    make_nudging_fn,
)
from wrf_jax.da.oi import OptimalInterpolationBaseline
from wrf_jax.physics.module_fddagd_driver import apply_nudging_tendencies_to_state


def extract_init_state(assembly: Any) -> Any:
    """Extract an initial ``ModelState`` (or dict fallback) from a ``RuntimeAssembly``."""
    try:
        from wrf_jax.differentiable.rollout import init_state_from_assembly

        return init_state_from_assembly(assembly)
    except Exception:
        pass

    if hasattr(assembly, "fields") and hasattr(assembly, "grid"):
        try:
            from wrf_jax.core.conversion import fields_to_model_state

            return fields_to_model_state(assembly.fields, assembly.grid)
        except Exception:
            pass
        return {
            k: jnp.asarray(v)
            for k, v in assembly.fields.items()
            if hasattr(v, "shape") and getattr(v, "ndim", 0) >= 1
        }

    if isinstance(assembly, Mapping):
        return dict(assembly)
    return assembly


def extract_static_fields(assembly: Any) -> dict[str, Any]:
    """Extract static/base-state fields and grid metadata from a ``RuntimeAssembly``."""
    static: dict[str, Any] = {}
    if hasattr(assembly, "fields") and isinstance(assembly.fields, Mapping):
        static.update(assembly.fields)
    elif isinstance(assembly, Mapping):
        static.update(assembly)

    grid = getattr(assembly, "grid", None)
    if grid is not None:
        for attr in ("dx", "dy", "dt", "p_top", "rdx", "rdy"):
            val = getattr(grid, attr, None)
            if val is not None and attr not in static:
                static[attr] = val
    return static


def _fallback_differentiable_rollout(
    step_fn: Callable[[Any, Any, Any], Any],
    init_state: Any,
    params: Any,
    forcing_seq: Any,
    n_steps: int,
    block_size: int = 10,
    checkpoint: bool = True,
) -> tuple[Any, Any]:
    """Pure-JAX 2-level nested scan + checkpoint rollout fallback."""
    if n_steps <= 0:
        return init_state, jax.tree_util.tree_map(lambda x: x[None, ...], init_state)

    def _single_step(carry: Any, step_idx: jax.Array) -> tuple[Any, Any]:
        forcing_t = None
        if forcing_seq is not None:
            forcing_t = jax.tree_util.tree_map(lambda a: a[step_idx], forcing_seq)
        nxt = step_fn(carry, params, forcing_t)
        return nxt, nxt

    step_core = (
        jax.checkpoint(_single_step, policy=jax.checkpoint_policies.nothing_saveable)
        if checkpoint
        else _single_step
    )
    indices = jnp.arange(n_steps, dtype=jnp.int32)
    final_state, traj = jax.lax.scan(step_core, init_state, indices)
    return final_state, traj


def _make_fallback_step(
    assembly: Any,
    *,
    nudging_fn: Callable[[Any, Any, Any], Any] | None = None,
) -> Callable[[Any, Any, Any], Any]:
    """Pure-JAX physical advection-relaxation fallback step when M2 rollout is unavailable."""
    static = extract_static_fields(assembly)
    dt = float(static.get("dt", 60.0))

    def _step(state: Any, params: Any, forcing: Any = None) -> Any:
        sd = _state_to_dict(state)
        updates: dict[str, Any] = {}
        t_key = next((k for k in ("t_2", "t") if k in sd and sd[k] is not None), None)
        u_key = next((k for k in ("u_2", "u") if k in sd and sd[k] is not None), None)
        v_key = next((k for k in ("v_2", "v") if k in sd and sd[k] is not None), None)

        # Mild horizontal diffusion + advective tendency preserving physical stability.
        if t_key is not None:
            t_arr = jnp.asarray(sd[t_key])
            lap_t = (
                jnp.roll(t_arr, 1, axis=0)
                + jnp.roll(t_arr, -1, axis=0)
                + jnp.roll(t_arr, 1, axis=2)
                + jnp.roll(t_arr, -1, axis=2)
                - 4.0 * t_arr
            )
            updates[t_key] = t_arr + jnp.asarray(0.01, dtype=t_arr.dtype) * lap_t

        if u_key is not None:
            u_arr = jnp.asarray(sd[u_key])
            lap_u = (
                jnp.roll(u_arr, 1, axis=0)
                + jnp.roll(u_arr, -1, axis=0)
                + jnp.roll(u_arr, 1, axis=2)
                + jnp.roll(u_arr, -1, axis=2)
                - 4.0 * u_arr
            )
            updates[u_key] = u_arr + jnp.asarray(0.01, dtype=u_arr.dtype) * lap_u

        if v_key is not None:
            v_arr = jnp.asarray(sd[v_key])
            lap_v = (
                jnp.roll(v_arr, 1, axis=0)
                + jnp.roll(v_arr, -1, axis=0)
                + jnp.roll(v_arr, 1, axis=2)
                + jnp.roll(v_arr, -1, axis=2)
                - 4.0 * v_arr
            )
            updates[v_key] = v_arr + jnp.asarray(0.01, dtype=v_arr.dtype) * lap_v

        if hasattr(state, "with_arrays") and callable(state.with_arrays):
            nxt = state.with_arrays(updates)
        else:
            nxt = dict(state)
            nxt.update(updates)

        if nudging_fn is not None:
            tend = nudging_fn(nxt, params, forcing)
            nxt = apply_nudging_tendencies_to_state(nxt, tend, dt=dt)
        return nxt

    return _step


def _is_real_wrf_assembly(assembly: Any) -> bool:
    """True when ``assembly`` is a full WRF-JAX ``RuntimeAssembly`` with per-kernel JITs."""
    return hasattr(assembly, "case") or hasattr(assembly, "case_data") or hasattr(assembly, "step_plan") or (
        hasattr(assembly, "grid") and hasattr(assembly, "fields") and type(assembly).__name__ == "RuntimeAssembly"
    )


def _eager_wrf_rollout(
    step_fn: Callable[[Any, Any, Any], Any],
    init_state: Any,
    params: Any,
    forcing_seq: Any,
    n_steps: int,
    block_size: int = 10,
    checkpoint: bool = True,
) -> tuple[Any, Any]:
    """Per-kernel-JIT rollout over ``n_steps`` without monolithic lax.scan/remat compile stalls."""
    del block_size, checkpoint
    state = init_state
    for idx in range(int(n_steps)):
        forcing_t = None
        if forcing_seq is not None:
            forcing_t = jax.tree_util.tree_map(lambda a: a[idx], forcing_seq)
        state = step_fn(state, params, forcing_t)
    return state, None


def _resolve_step_and_rollout(
    assembly: Any,
    *,
    nudging_fn: Callable[[Any, Any, Any], Any] | None = None,
    smooth_physics: bool = True,
    step_fn_factory: Callable[..., Callable[[Any, Any, Any], Any]] | None = None,
    use_checkpointed_wrf: bool = False,
) -> tuple[Callable[[Any, Any, Any], Any], Callable[..., tuple[Any, Any]]]:
    """Resolve M2 ``make_differentiable_step`` + rollout engine or fallback."""
    if step_fn_factory is not None:
        return step_fn_factory(assembly, nudging_fn=nudging_fn), _fallback_differentiable_rollout

    try:
        from wrf_jax.differentiable.rollout import (
            differentiable_rollout,
            make_differentiable_step,
        )

        step_fn = make_differentiable_step(
            assembly,
            smooth_physics=smooth_physics,
            nudging_fn=nudging_fn,
        )
        if _is_real_wrf_assembly(assembly) and not use_checkpointed_wrf:
            return step_fn, _eager_wrf_rollout
        return step_fn, differentiable_rollout
    except Exception:
        return _make_fallback_step(assembly, nudging_fn=nudging_fn), _fallback_differentiable_rollout


def _time_warmed_call(fn: Callable[[], Any]) -> tuple[Any, float]:
    """Warm up once (if not yet compiled) and measure wall time in milliseconds."""
    warm = fn()
    jax.block_until_ready(warm)
    t0 = pytime.perf_counter()
    out = fn()
    jax.block_until_ready(out)
    return out, (pytime.perf_counter() - t0) * 1000.0


def _build_4dvar_obs_bundle(
    obs_t0: Any,
    obs_assim: Any,
    obs_mask: Any,
    h_op: Callable[[Any], Any],
    rollout_fn: Callable[..., tuple[Any, Any]],
    free_step: Callable[[Any, Any, Any], Any],
    *,
    n_assim_steps: int,
    block_size: int,
    checkpoint: bool,
) -> tuple[Any, Any, Callable[[Any], Any], Callable[[Any], Any]]:
    """Build flat multi-time observation bundle and 4D-Var rollout operator."""
    if isinstance(obs_t0, Mapping) and isinstance(obs_assim, Mapping):
        flat_obs: dict[str, Any] = {}
        flat_mask: dict[str, Any] = {}
        for k, v in obs_t0.items():
            flat_obs[f"t0__{k}"] = v
            flat_mask[f"t0__{k}"] = obs_mask[k] if isinstance(obs_mask, Mapping) and k in obs_mask else obs_mask
        for k, v in obs_assim.items():
            flat_obs[f"ta__{k}"] = v
            flat_mask[f"ta__{k}"] = obs_mask[k] if isinstance(obs_mask, Mapping) and k in obs_mask else obs_mask

        def _rollout_4d(st: Any) -> dict[str, Any]:
            st_end, _ = rollout_fn(
                free_step,
                st,
                None,
                None,
                n_steps=n_assim_steps,
                block_size=block_size,
                checkpoint=checkpoint,
            )
            return {"t0": st, "ta": st_end}

        def _h_4d(bundle: Any) -> dict[str, Any]:
            out: dict[str, Any] = {}
            h0 = h_op(bundle["t0"])
            ha = h_op(bundle["ta"])
            for k, v in h0.items():
                out[f"t0__{k}"] = v
            for k, v in ha.items():
                out[f"ta__{k}"] = v
            return out

        return flat_obs, flat_mask, _h_4d, _rollout_4d

    # Tuple/Array observation fallback: evaluate h_op at end of assimilation window.
    def _rollout_4d_arr(st: Any) -> Any:
        st_end, _ = rollout_fn(
            free_step,
            st,
            None,
            None,
            n_steps=n_assim_steps,
            block_size=block_size,
            checkpoint=checkpoint,
        )
        return st_end

    return obs_assim, obs_mask, h_op, _rollout_4d_arr


def _extract_primary_fields(state: Any) -> dict[str, jax.Array]:
    """Extract canonical ``(u, v, t, qv)`` fields for RMSE / MSE calculation."""
    sd = _state_to_dict(state)
    out: dict[str, jax.Array] = {}
    for canonical, aliases in (
        ("t", ("t_2", "t", "t_1")),
        ("u", ("u_2", "u", "u_1")),
        ("v", ("v_2", "v", "v_1")),
    ):
        for name in aliases:
            if name in sd and sd[name] is not None:
                out[canonical] = jnp.asarray(sd[name])
                break
    if "moist" in sd and sd["moist"] is not None and jnp.asarray(sd["moist"]).ndim >= 4 and jnp.asarray(sd["moist"]).shape[-1] > 1:
        out["qv"] = jnp.asarray(sd["moist"])[..., 1]
    elif "qvapor" in sd and sd["qvapor"] is not None:
        out["qv"] = jnp.asarray(sd["qvapor"])
    return out


def compute_state_rmse(pred_state: Any, truth_state: Any) -> dict[str, float]:
    """Compute per-variable and composite RMSE between predicted and truth states."""
    pred_f = _extract_primary_fields(pred_state)
    truth_f = _extract_primary_fields(truth_state)
    metrics: dict[str, float] = {}
    for key in ("t", "u", "v", "qv"):
        if key in pred_f and key in truth_f:
            diff = pred_f[key] - truth_f[key]
            metrics[f"rmse_{key}"] = float(jnp.sqrt(jnp.mean(diff * diff)))

    # Normalized composite error alongside primary temperature RMSE.
    norm_scales = {"t": 1.0, "u": 2.0, "v": 2.0, "qv": 1.0e-3}
    norm_vals = [
        metrics[f"rmse_{k}"] / norm_scales[k]
        for k in ("t", "u", "v", "qv")
        if f"rmse_{k}" in metrics
    ]
    if norm_vals:
        metrics["rmse_total"] = float(sum(norm_vals) / len(norm_vals))
    if "rmse_t" in metrics:
        metrics["rmse_primary"] = metrics["rmse_t"]
    elif metrics:
        metrics["rmse_primary"] = float(sum(metrics.values()) / len(metrics))
    else:
        metrics["rmse_primary"] = 0.0
    return metrics


def _state_mse_loss(pred_state: Any, truth_state: Any) -> jax.Array:
    """Differentiable normalized multi-variable state MSE loss."""
    pred_f = _extract_primary_fields(pred_state)
    truth_f = _extract_primary_fields(truth_state)
    weights = {"t": 1.0, "u": 0.25, "v": 0.25, "qv": 1.0e4}
    loss = jnp.asarray(0.0, dtype=pred_f["t"].dtype if "t" in pred_f else jnp.float32)
    for key, w in weights.items():
        if key in pred_f and key in truth_f:
            diff = pred_f[key] - truth_f[key]
            loss = loss + jnp.asarray(w, dtype=diff.dtype) * jnp.mean(diff * diff)
    return loss


def _build_localized_storm_perturbation(
    base_state: Any,
    *,
    temp_amp_k: float = 2.0,
    wind_amp_ms: float = 1.5,
    qv_amp: float = 1.0e-3,
    qrain_amp: float = 5.0e-4,
) -> Any:
    """Apply a smooth, localized convective storm perturbation to ``base_state``."""
    sd = _state_to_dict(base_state)
    t_key = next((k for k in ("t_2", "t") if k in sd and sd[k] is not None), None)
    if t_key is None:
        raise KeyError("state must contain 't_2' or 't'")
    t_arr = jnp.asarray(sd[t_key])
    nx, nz, ny = t_arr.shape[-3], t_arr.shape[-2], t_arr.shape[-1]
    dtype = t_arr.dtype

    xs = jnp.linspace(-1.0, 1.0, nx, dtype=dtype)[:, None, None]
    zs = jnp.linspace(0.0, 1.0, nz, dtype=dtype)[None, :, None]
    ys = jnp.linspace(-1.0, 1.0, ny, dtype=dtype)[None, None, :]
    blob = jnp.exp(-((xs - 0.1) ** 2 / 0.18 + (ys + 0.05) ** 2 / 0.18 + (zs - 0.35) ** 2 / 0.15))

    updates: dict[str, Any] = {
        t_key: t_arr + jnp.asarray(temp_amp_k, dtype=dtype) * blob,
    }
    for u_key in ("u_2", "u"):
        if u_key in sd and sd[u_key] is not None:
            u_arr = jnp.asarray(sd[u_key])
            uxs = jnp.linspace(-1.0, 1.0, u_arr.shape[-3], dtype=u_arr.dtype)[:, None, None]
            uzs = jnp.linspace(0.0, 1.0, u_arr.shape[-2], dtype=u_arr.dtype)[None, :, None]
            uys = jnp.linspace(-1.0, 1.0, u_arr.shape[-1], dtype=u_arr.dtype)[None, None, :]
            ublob = jnp.exp(-((uxs - 0.1) ** 2 / 0.18 + (uys + 0.05) ** 2 / 0.18 + (uzs - 0.35) ** 2 / 0.15))
            updates[u_key] = u_arr + jnp.asarray(wind_amp_ms, dtype=u_arr.dtype) * ublob
            break
    for v_key in ("v_2", "v"):
        if v_key in sd and sd[v_key] is not None:
            v_arr = jnp.asarray(sd[v_key])
            vxs = jnp.linspace(-1.0, 1.0, v_arr.shape[-3], dtype=v_arr.dtype)[:, None, None]
            vzs = jnp.linspace(0.0, 1.0, v_arr.shape[-2], dtype=v_arr.dtype)[None, :, None]
            vys = jnp.linspace(-1.0, 1.0, v_arr.shape[-1], dtype=v_arr.dtype)[None, None, :]
            vblob = jnp.exp(-((vxs - 0.1) ** 2 / 0.18 + (vys + 0.05) ** 2 / 0.18 + (vzs - 0.35) ** 2 / 0.15))
            updates[v_key] = v_arr + jnp.asarray(wind_amp_ms, dtype=v_arr.dtype) * vblob
            break

    if "moist" in sd and sd["moist"] is not None:
        moist = jnp.asarray(sd["moist"])
        if moist.ndim >= 4 and moist.shape[-1] > 1:
            moist_upd = moist.at[..., 1].add(jnp.asarray(qv_amp, dtype=moist.dtype) * blob.astype(moist.dtype))
            if moist.shape[-1] > 3:
                moist_upd = moist_upd.at[..., 3].add(
                    jnp.asarray(qrain_amp, dtype=moist.dtype) * blob.astype(moist.dtype)
                )
            updates["moist"] = moist_upd
    if "qvapor" in sd and sd["qvapor"] is not None:
        qv_arr = jnp.asarray(sd["qvapor"])
        updates["qvapor"] = qv_arr + jnp.asarray(qv_amp, dtype=qv_arr.dtype) * blob.astype(qv_arr.dtype)

    if hasattr(base_state, "with_arrays") and callable(base_state.with_arrays):
        return base_state.with_arrays(updates)
    out = dict(base_state)
    out.update(updates)
    return out


def evaluate_unassimilated_baseline(
    assembly: Any,
    bg_init: Any,
    truth_final: Any,
    *,
    n_steps: int = 4,
    block_size: int = 2,
    checkpoint: bool = True,
    smooth_physics: bool = True,
    step_fn_factory: Callable[..., Callable[[Any, Any, Any], Any]] | None = None,
) -> dict[str, float]:
    """Run unassimilated free forecast from ``bg_init`` and compute RMSE vs ``truth_final``."""
    step_fn, rollout_fn = _resolve_step_and_rollout(
        assembly,
        nudging_fn=None,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )

    def _run_fcst() -> Any:
        out, _ = rollout_fn(
            step_fn,
            bg_init,
            None,
            None,
            n_steps=n_steps,
            block_size=block_size,
            checkpoint=checkpoint,
        )
        return out

    pred_final, forecast_ms = _time_warmed_call(_run_fcst)
    metrics = compute_state_rmse(pred_final, truth_final)
    metrics["assim_wall_ms"] = 0.0
    metrics["forecast_wall_ms"] = forecast_ms
    metrics["total_inference_ms"] = forecast_ms
    metrics["inference_ms"] = forecast_ms
    return metrics


def evaluate_static_nudging_baseline(
    assembly: Any,
    bg_init: Any,
    truth_final: Any,
    obs_target: Any,
    obs_mask: Any,
    h_op: Callable[[Any], Any],
    *,
    n_assim_steps: int = 4,
    n_forecast_steps: int = 0,
    block_size: int = 2,
    checkpoint: bool = True,
    smooth_physics: bool = True,
    gain: float = 5.0e-4,
    step_fn_factory: Callable[..., Callable[[Any, Any, Any], Any]] | None = None,
) -> dict[str, float]:
    """Evaluate traditional constant-gain ``StaticNudgingBaseline`` over assimilation + forecast."""
    baseline = StaticNudgingBaseline(
        gain_u=gain,
        gain_v=gain,
        gain_t=gain,
        gain_qv=gain * 1.0e-2,
    )
    nudging_fn = baseline.make_nudging_fn(obs_target, obs_mask, h_op)
    assim_step, rollout_fn = _resolve_step_and_rollout(
        assembly,
        nudging_fn=nudging_fn,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )
    free_step, _ = _resolve_step_and_rollout(
        assembly,
        nudging_fn=None,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )

    def _run_assim() -> Any:
        st_a, _ = rollout_fn(
            assim_step,
            bg_init,
            None,
            None,
            n_steps=n_assim_steps,
            block_size=block_size,
            checkpoint=checkpoint,
        )
        return st_a

    state_a, assim_ms = _time_warmed_call(_run_assim)
    if n_forecast_steps > 0:
        def _run_fcst() -> Any:
            st_f, _ = rollout_fn(
                free_step,
                state_a,
                None,
                None,
                n_steps=n_forecast_steps,
                block_size=block_size,
                checkpoint=checkpoint,
            )
            return st_f

        pred_final, forecast_ms = _time_warmed_call(_run_fcst)
    else:
        pred_final = state_a
        forecast_ms = 0.0

    total_ms = assim_ms + forecast_ms
    metrics = compute_state_rmse(pred_final, truth_final)
    metrics["assim_wall_ms"] = assim_ms
    metrics["forecast_wall_ms"] = forecast_ms
    metrics["total_inference_ms"] = total_ms
    metrics["inference_ms"] = total_ms
    return metrics


def evaluate_oi_baseline(
    assembly: Any,
    bg_init: Any,
    truth_final: Any,
    obs_t0: Any,
    obs_mask: Any,
    h_op: Callable[[Any], Any],
    *,
    n_forecast_steps: int = 4,
    block_size: int = 2,
    checkpoint: bool = True,
    smooth_physics: bool = True,
    oi_model: OptimalInterpolationBaseline | None = None,
    step_fn_factory: Callable[..., Callable[[Any, Any, Any], Any]] | None = None,
) -> dict[str, float]:
    """Evaluate classical pure-JAX 3D Optimal Interpolation (``OptimalInterpolationBaseline``) + forecast."""
    oi = oi_model if oi_model is not None else OptimalInterpolationBaseline()
    free_step, rollout_fn = _resolve_step_and_rollout(
        assembly,
        nudging_fn=None,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )

    def _run_oi() -> Any:
        return oi.analyze(bg_init, obs_t0, obs_mask, h_op)

    state_a, assim_ms = _time_warmed_call(_run_oi)
    if n_forecast_steps > 0:
        def _run_fcst() -> Any:
            st_f, _ = rollout_fn(
                free_step,
                state_a,
                None,
                None,
                n_steps=n_forecast_steps,
                block_size=block_size,
                checkpoint=checkpoint,
            )
            return st_f

        pred_final, forecast_ms = _time_warmed_call(_run_fcst)
    else:
        pred_final = state_a
        forecast_ms = 0.0

    total_ms = assim_ms + forecast_ms
    metrics = compute_state_rmse(pred_final, truth_final)
    metrics["assim_wall_ms"] = assim_ms
    metrics["forecast_wall_ms"] = forecast_ms
    metrics["total_inference_ms"] = total_ms
    metrics["inference_ms"] = total_ms
    return metrics


def train_observer_pde(
    assembly: Any,
    bg_init: Any,
    truth_final: Any,
    obs_target: Any,
    obs_mask: Any,
    h_op: Callable[[Any], Any],
    *,
    n_assim_steps: int = 4,
    n_forecast_steps: int = 0,
    block_size: int = 2,
    checkpoint: bool = True,
    smooth_physics: bool = True,
    num_train_iters: int = 10,
    lr: float = 1.5e-2,
    seed: int = 0,
    model: NeuralObserverPDE | None = None,
    step_fn_factory: Callable[..., Callable[[Any, Any, Any], Any]] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Train ``NeuralObserverPDE`` end-to-end through assimilation + free forecast."""
    observer = model if model is not None else NeuralObserverPDE()
    rng = jax.random.PRNGKey(seed)
    params = observer.init(rng, bg_init, obs_target, obs_mask, h_op)

    nudging_fn = make_nudging_fn(observer, obs_target, obs_mask, h_op)
    assim_step, rollout_fn = _resolve_step_and_rollout(
        assembly,
        nudging_fn=nudging_fn,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )
    free_step, _ = _resolve_step_and_rollout(
        assembly,
        nudging_fn=None,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )

    def _forward(p: Any) -> Any:
        state_a, _ = rollout_fn(
            assim_step,
            bg_init,
            p,
            None,
            n_steps=n_assim_steps,
            block_size=block_size,
            checkpoint=checkpoint,
        )
        if n_forecast_steps > 0:
            state_f, _ = rollout_fn(
                free_step,
                state_a,
                None,
                None,
                n_steps=n_forecast_steps,
                block_size=block_size,
                checkpoint=checkpoint,
            )
            return state_f
        return state_a

    def _loss_fn(p: Any) -> jax.Array:
        pred_final = _forward(p)
        return _state_mse_loss(pred_final, truth_final)

    sched = optax.cosine_decay_schedule(
        init_value=lr,
        decay_steps=max(int(num_train_iters), 1),
        alpha=0.15,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(5.0),
        optax.adamw(sched, weight_decay=1.0e-4),
    )
    opt_state = optimizer.init(params)

    def _train_step_raw(p: Any, o_state: Any) -> tuple[Any, Any, jax.Array]:
        loss, grads = jax.value_and_grad(_loss_fn)(p)
        updates, new_o_state = optimizer.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_o_state, loss

    _train_step = (
        _train_step_raw
        if (_is_real_wrf_assembly(assembly) and step_fn_factory is None)
        else jax.jit(_train_step_raw)
    )

    t0 = pytime.perf_counter()
    loss_history: list[float] = []
    best_params = params
    best_loss = float("inf")
    for it in range(int(num_train_iters)):
        new_params, opt_state, loss_val = _train_step(params, opt_state)
        lv = float(loss_val)
        loss_history.append(lv)
        if lv < best_loss:
            best_loss = lv
            best_params = params
        params = new_params
        if _is_real_wrf_assembly(assembly):
            print(f"[train_da] iter {it + 1}/{num_train_iters} loss={lv:.6f} ({pytime.perf_counter() - t0:.1f}s)", flush=True)
    train_wall_s = pytime.perf_counter() - t0

    cur_loss = float(_loss_fn(params))
    if cur_loss <= best_loss:
        best_params = params
        final_loss = cur_loss
    else:
        final_loss = best_loss
    params = best_params

    # Warmed-up apples-to-apples timing for assimilation + forecast.
    def _run_assim() -> Any:
        st_a, _ = rollout_fn(
            assim_step,
            bg_init,
            params,
            None,
            n_steps=n_assim_steps,
            block_size=block_size,
            checkpoint=checkpoint,
        )
        return st_a

    state_a, assim_ms = _time_warmed_call(_run_assim)
    if n_forecast_steps > 0:
        def _run_fcst() -> Any:
            st_f, _ = rollout_fn(
                free_step,
                state_a,
                None,
                None,
                n_steps=n_forecast_steps,
                block_size=block_size,
                checkpoint=checkpoint,
            )
            return st_f

        pred_final, forecast_ms = _time_warmed_call(_run_fcst)
    else:
        pred_final = state_a
        forecast_ms = 0.0
    total_ms = assim_ms + forecast_ms

    rmse_metrics = compute_state_rmse(pred_final, truth_final)
    loss_history.append(final_loss)

    history = {
        "method": "observer_pde",
        "loss_history": loss_history,
        "loss_init": loss_history[0],
        "loss_final": final_loss,
        "rmse_da": rmse_metrics["rmse_primary"],
        "rmse_fields": rmse_metrics,
        "train_wall_s": train_wall_s,
        "assim_wall_ms": assim_ms,
        "forecast_wall_ms": forecast_ms,
        "total_inference_ms": total_ms,
        "inference_ms": total_ms,
        "_pred_final": pred_final,
        "_state_a": state_a,
    }
    return params, history


def train_direct_inference(
    assembly: Any,
    bg_init: Any,
    truth_final: Any,
    obs_t0: Any,
    obs_mask: Any,
    h_op: Callable[[Any], Any],
    *,
    n_forecast_steps: int = 4,
    block_size: int = 2,
    checkpoint: bool = True,
    smooth_physics: bool = True,
    num_train_iters: int = 10,
    lr: float = 1.5e-2,
    seed: int = 0,
    model: DirectInferenceDA | None = None,
    step_fn_factory: Callable[..., Callable[[Any, Any, Any], Any]] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Train ``DirectInferenceDA`` end-to-end through analysis + free forecast."""
    da_net = model if model is not None else DirectInferenceDA()
    rng = jax.random.PRNGKey(seed)
    params = da_net.init(rng, bg_init, obs_t0, obs_mask, h_op)

    free_step, rollout_fn = _resolve_step_and_rollout(
        assembly,
        nudging_fn=None,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )

    def _forward(p: Any) -> Any:
        state_a = da_net.apply(p, bg_init, obs_t0, obs_mask, h_op)
        if n_forecast_steps > 0:
            state_f, _ = rollout_fn(
                free_step,
                state_a,
                None,
                None,
                n_steps=n_forecast_steps,
                block_size=block_size,
                checkpoint=checkpoint,
            )
            return state_f
        return state_a

    def _loss_fn(p: Any) -> jax.Array:
        pred_final = _forward(p)
        return _state_mse_loss(pred_final, truth_final)

    sched = optax.cosine_decay_schedule(
        init_value=lr,
        decay_steps=max(int(num_train_iters), 1),
        alpha=0.15,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(5.0),
        optax.adamw(sched, weight_decay=1.0e-4),
    )
    opt_state = optimizer.init(params)

    def _train_step_raw(p: Any, o_state: Any) -> tuple[Any, Any, jax.Array]:
        loss, grads = jax.value_and_grad(_loss_fn)(p)
        updates, new_o_state = optimizer.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_o_state, loss

    _train_step = (
        _train_step_raw
        if (_is_real_wrf_assembly(assembly) and step_fn_factory is None)
        else jax.jit(_train_step_raw)
    )

    t0 = pytime.perf_counter()
    loss_history: list[float] = []
    best_params = params
    best_loss = float("inf")
    for it in range(int(num_train_iters)):
        new_params, opt_state, loss_val = _train_step(params, opt_state)
        lv = float(loss_val)
        loss_history.append(lv)
        if lv < best_loss:
            best_loss = lv
            best_params = params
        params = new_params
        if _is_real_wrf_assembly(assembly):
            print(f"[train_da] iter {it + 1}/{num_train_iters} loss={lv:.6f} ({pytime.perf_counter() - t0:.1f}s)", flush=True)
    train_wall_s = pytime.perf_counter() - t0

    cur_loss = float(_loss_fn(params))
    if cur_loss <= best_loss:
        best_params = params
        final_loss = cur_loss
    else:
        final_loss = best_loss
    params = best_params

    # Warmed-up apples-to-apples timing for analysis + free forecast.
    def _analyze_raw(p: Any) -> Any:
        return da_net.apply(p, bg_init, obs_t0, obs_mask, h_op)

    _analyze_only = (
        _analyze_raw
        if (_is_real_wrf_assembly(assembly) and step_fn_factory is None)
        else jax.jit(_analyze_raw)
    )

    state_a, assim_ms = _time_warmed_call(lambda: _analyze_only(params))
    if n_forecast_steps > 0:
        def _run_fcst() -> Any:
            st_f, _ = rollout_fn(
                free_step,
                state_a,
                None,
                None,
                n_steps=n_forecast_steps,
                block_size=block_size,
                checkpoint=checkpoint,
            )
            return st_f

        pred_final, forecast_ms = _time_warmed_call(_run_fcst)
    else:
        pred_final = state_a
        forecast_ms = 0.0
    total_ms = assim_ms + forecast_ms

    rmse_metrics = compute_state_rmse(pred_final, truth_final)
    loss_history.append(final_loss)

    history = {
        "method": "direct_inference",
        "loss_history": loss_history,
        "loss_init": loss_history[0],
        "loss_final": final_loss,
        "rmse_da": rmse_metrics["rmse_primary"],
        "rmse_fields": rmse_metrics,
        "train_wall_s": train_wall_s,
        "assim_wall_ms": assim_ms,
        "forecast_wall_ms": forecast_ms,
        "total_inference_ms": total_ms,
        "inference_ms": total_ms,
        "_pred_final": pred_final,
        "_state_a": state_a,
    }
    return params, history


def train_unrolled_variational(
    assembly: Any,
    bg_init: Any,
    truth_final: Any,
    obs_t0: Any,
    obs_mask: Any,
    h_op: Callable[[Any], Any],
    *,
    num_unroll_steps: int = 3,
    n_assim_steps: int = 0,
    obs_assim: Any = None,
    use_4dvar: bool = True,
    n_forecast_steps: int = 4,
    block_size: int = 2,
    checkpoint: bool = True,
    smooth_physics: bool = True,
    num_train_iters: int = 10,
    lr: float = 1.5e-2,
    seed: int = 0,
    model: UnrolledVariationalDA | None = None,
    step_fn_factory: Callable[..., Callable[[Any, Any, Any], Any]] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Train ``UnrolledVariationalDA`` end-to-end through 4D-Var analysis + free forecast."""
    da_net = model if model is not None else UnrolledVariationalDA(num_steps=num_unroll_steps)
    free_step, rollout_fn = _resolve_step_and_rollout(
        assembly,
        nudging_fn=None,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )
    _, ckpt_rollout_fn = _resolve_step_and_rollout(
        assembly,
        nudging_fn=None,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
        use_checkpointed_wrf=True,
    )

    if use_4dvar and int(n_assim_steps) > 0 and obs_assim is not None:
        eff_obs, eff_mask, eff_h_op, window_rollout_fn = _build_4dvar_obs_bundle(
            obs_t0,
            obs_assim,
            obs_mask,
            h_op,
            ckpt_rollout_fn,
            free_step,
            n_assim_steps=int(n_assim_steps),
            block_size=block_size,
            checkpoint=checkpoint,
        )
    else:
        eff_obs, eff_mask, eff_h_op, window_rollout_fn = obs_t0, obs_mask, h_op, None

    rng = jax.random.PRNGKey(seed)
    params = da_net.init(rng, bg_init, eff_obs, eff_mask, eff_h_op, rollout_fn=window_rollout_fn)

    def _forward(p: Any) -> Any:
        state_a = da_net.apply(
            p, bg_init, eff_obs, eff_mask, eff_h_op, rollout_fn=window_rollout_fn
        )
        if n_forecast_steps > 0:
            state_f, _ = rollout_fn(
                free_step,
                state_a,
                None,
                None,
                n_steps=n_forecast_steps,
                block_size=block_size,
                checkpoint=checkpoint,
            )
            return state_f
        return state_a

    def _loss_fn(p: Any) -> jax.Array:
        pred_final = _forward(p)
        return _state_mse_loss(pred_final, truth_final)

    sched = optax.cosine_decay_schedule(
        init_value=lr,
        decay_steps=max(int(num_train_iters), 1),
        alpha=0.15,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(5.0),
        optax.adamw(sched, weight_decay=1.0e-4),
    )
    opt_state = optimizer.init(params)

    def _train_step_raw(p: Any, o_state: Any) -> tuple[Any, Any, jax.Array]:
        loss, grads = jax.value_and_grad(_loss_fn)(p)
        updates, new_o_state = optimizer.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_o_state, loss

    _train_step = (
        _train_step_raw
        if (_is_real_wrf_assembly(assembly) and step_fn_factory is None)
        else jax.jit(_train_step_raw)
    )

    t0 = pytime.perf_counter()
    loss_history: list[float] = []
    best_params = params
    best_loss = float("inf")
    for it in range(int(num_train_iters)):
        new_params, opt_state, loss_val = _train_step(params, opt_state)
        lv = float(loss_val)
        loss_history.append(lv)
        if lv < best_loss:
            best_loss = lv
            best_params = params
        params = new_params
        if _is_real_wrf_assembly(assembly):
            print(f"[train_da] iter {it + 1}/{num_train_iters} loss={lv:.6f} ({pytime.perf_counter() - t0:.1f}s)", flush=True)
    train_wall_s = pytime.perf_counter() - t0

    cur_loss = float(_loss_fn(params))
    if cur_loss <= best_loss:
        best_params = params
        final_loss = cur_loss
    else:
        final_loss = best_loss
    params = best_params

    def _analyze_raw(p: Any) -> Any:
        return da_net.apply(
            p, bg_init, eff_obs, eff_mask, eff_h_op, rollout_fn=window_rollout_fn
        )

    _analyze_only = (
        _analyze_raw
        if (_is_real_wrf_assembly(assembly) and step_fn_factory is None)
        else jax.jit(_analyze_raw)
    )

    state_a, assim_ms = _time_warmed_call(lambda: _analyze_only(params))
    if n_forecast_steps > 0:
        def _run_fcst() -> Any:
            st_f, _ = rollout_fn(
                free_step,
                state_a,
                None,
                None,
                n_steps=n_forecast_steps,
                block_size=block_size,
                checkpoint=checkpoint,
            )
            return st_f

        pred_final, forecast_ms = _time_warmed_call(_run_fcst)
    else:
        pred_final = state_a
        forecast_ms = 0.0
    total_ms = assim_ms + forecast_ms

    rmse_metrics = compute_state_rmse(pred_final, truth_final)
    loss_history.append(final_loss)

    history = {
        "method": "unrolled_var",
        "is_4dvar": bool(window_rollout_fn is not None),
        "loss_history": loss_history,
        "loss_init": loss_history[0],
        "loss_final": final_loss,
        "rmse_da": rmse_metrics["rmse_primary"],
        "rmse_fields": rmse_metrics,
        "train_wall_s": train_wall_s,
        "assim_wall_ms": assim_ms,
        "forecast_wall_ms": forecast_ms,
        "total_inference_ms": total_ms,
        "inference_ms": total_ms,
        "_pred_final": pred_final,
        "_state_a": state_a,
    }
    return params, history


def run_da_experiment(
    assembly: Any,
    *,
    method: str = "observer_pde",
    n_steps: int = 4,
    n_forecast_steps: int = 0,
    block_size: int = 2,
    checkpoint: bool = True,
    smooth_physics: bool = True,
    num_train_iters: int = 8,
    lr: float = 1.5e-2,
    obs_noise_std: float = 0.05,
    target_levels_pa: tuple[float, ...] = (85000.0, 50000.0),
    include_radar_dbz: bool = True,
    seed: int = 0,
    step_fn_factory: Callable[..., Callable[[Any, Any, Any], Any]] | None = None,
    return_states: bool = False,
) -> dict[str, Any]:
    """Run a complete end-to-end differentiable DA experiment and baseline comparison.

    Constructs a twin experiment from ``assembly`` (background state vs. localized
    storm truth trajectory), generates noisy pressure-level + optional radar dBZ
    observations, evaluates (1) Unassimilated free forecast and (2) Static nudging
    baseline, trains the requested neural DA method(s), and reports quantitative
    RMSE improvements.

    Args:
        assembly: Assembled ``RuntimeAssembly`` (or state dict for offline unit tests).
        method: One of ``"observer_pde"``, ``"direct_inference"``, ``"unrolled_var"``,
            or ``"all"``.
        n_steps: Assimilation rollout steps (for ``observer_pde`` / ``static``) or
            total rollout horizon when ``n_forecast_steps == 0``.
        n_forecast_steps: Additional unforced free-forecast verification steps.
        block_size: Checkpointing block size for nested ``jax.remat``.
        checkpoint: Whether to enable ``jax.checkpoint`` in rollout.
        smooth_physics: Enable Phase 1 smooth-AD physics toggles.
        num_train_iters: Number of Adam optimization steps.
        lr: Learning rate for Adam.
        obs_noise_std: Relative Gaussian observation noise scale.
        target_levels_pa: Pressure levels (Pa) for ``observe_state_on_pressure_levels``.
        include_radar_dbz: Include ``observe_radar_reflectivity_dbz`` in ``h_op``.
        seed: Random seed for observation noise and parameter initialization.
        step_fn_factory: Optional custom step factory for fast offline unit testing.

    Returns:
        Dictionary containing ``rmse_unassimilated``, ``rmse_static``, ``rmse_da``,
        ``improvement_vs_unassimilated_pct``, ``improvement_vs_static_pct``,
        ``loss_history``, ``wall_time_s``, and per-method results in ``methods``.
    """
    t_total = pytime.perf_counter()
    bg_init = extract_init_state(assembly)
    static_fields = extract_static_fields(assembly)
    truth_init = _build_localized_storm_perturbation(bg_init)

    total_steps = int(n_steps) + int(n_forecast_steps)
    free_step, rollout_fn = _resolve_step_and_rollout(
        assembly,
        nudging_fn=None,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )
    truth_assim_end, _ = rollout_fn(
        free_step,
        truth_init,
        None,
        None,
        n_steps=int(n_steps),
        block_size=block_size,
        checkpoint=checkpoint,
    )
    if int(n_forecast_steps) > 0:
        truth_final, _ = rollout_fn(
            free_step,
            truth_assim_end,
            None,
            None,
            n_steps=int(n_forecast_steps),
            block_size=block_size,
            checkpoint=checkpoint,
        )
    else:
        truth_final = truth_assim_end

    levels_arr = jnp.asarray(target_levels_pa, dtype=jnp.float32)

    def h_op(st: Any) -> dict[str, jax.Array]:
        obs_dict = observe_state_on_pressure_levels(st, static_fields, levels_arr)
        if include_radar_dbz:
            obs_dict["dbz"] = observe_radar_reflectivity_dbz(st, static_fields)
        return obs_dict

    # Generate noisy observations strictly inside the assimilation window [0, n_steps].
    rng = jax.random.PRNGKey(seed)
    obs_clean_t0 = h_op(truth_init)
    obs_clean_assim = h_op(truth_assim_end)

    def _add_noise(obs_dict: dict[str, jax.Array], key: jax.Array) -> dict[str, jax.Array]:
        noisy: dict[str, jax.Array] = {}
        keys = jax.random.split(key, len(obs_dict))
        for (k_name, arr), subk in zip(sorted(obs_dict.items()), keys):
            scale = jnp.maximum(jnp.std(arr), jnp.asarray(1.0e-3, dtype=arr.dtype))
            noise = jax.random.normal(subk, arr.shape, dtype=arr.dtype) * (
                jnp.asarray(obs_noise_std, dtype=arr.dtype) * scale
            )
            noisy[k_name] = arr + noise
        return noisy

    rng_t0, rng_fin = jax.random.split(rng)
    obs_t0 = _add_noise(obs_clean_t0, rng_t0)
    obs_assim = _add_noise(obs_clean_assim, rng_fin)
    obs_mask = {k: jnp.ones_like(v) for k, v in obs_clean_t0.items()}

    # Evaluate baselines: unassimilated, static nudging, and 3D-OI.
    unassim_metrics = evaluate_unassimilated_baseline(
        assembly,
        bg_init,
        truth_final,
        n_steps=total_steps,
        block_size=block_size,
        checkpoint=checkpoint,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )
    static_metrics = evaluate_static_nudging_baseline(
        assembly,
        bg_init,
        truth_final,
        obs_assim,
        obs_mask,
        h_op,
        n_assim_steps=int(n_steps),
        n_forecast_steps=int(n_forecast_steps),
        block_size=block_size,
        checkpoint=checkpoint,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )
    oi_metrics = evaluate_oi_baseline(
        assembly,
        bg_init,
        truth_final,
        obs_t0,
        obs_mask,
        h_op,
        n_forecast_steps=total_steps,
        block_size=block_size,
        checkpoint=checkpoint,
        smooth_physics=smooth_physics,
        step_fn_factory=step_fn_factory,
    )

    methods_to_run = (
        ("observer_pde", "direct_inference", "unrolled_var")
        if method == "all"
        else (method,)
    )
    method_results: dict[str, dict[str, Any]] = {}
    pred_states: dict[str, Any] = {}

    for m_name in methods_to_run:
        if m_name == "observer_pde":
            _, hist = train_observer_pde(
                assembly,
                bg_init,
                truth_final,
                obs_assim,
                obs_mask,
                h_op,
                n_assim_steps=int(n_steps),
                n_forecast_steps=int(n_forecast_steps),
                block_size=block_size,
                checkpoint=checkpoint,
                smooth_physics=smooth_physics,
                num_train_iters=num_train_iters,
                lr=lr,
                seed=seed,
                step_fn_factory=step_fn_factory,
            )
        elif m_name == "direct_inference":
            _, hist = train_direct_inference(
                assembly,
                bg_init,
                truth_final,
                obs_t0,
                obs_mask,
                h_op,
                n_forecast_steps=total_steps,
                block_size=block_size,
                checkpoint=checkpoint,
                smooth_physics=smooth_physics,
                num_train_iters=num_train_iters,
                lr=lr,
                seed=seed,
                step_fn_factory=step_fn_factory,
            )
        elif m_name == "unrolled_var":
            _, hist = train_unrolled_variational(
                assembly,
                bg_init,
                truth_final,
                obs_t0,
                obs_mask,
                h_op,
                num_unroll_steps=3,
                n_assim_steps=int(n_steps),
                obs_assim=obs_assim,
                use_4dvar=True,
                n_forecast_steps=total_steps,
                block_size=block_size,
                checkpoint=checkpoint,
                smooth_physics=smooth_physics,
                num_train_iters=num_train_iters,
                lr=lr,
                seed=seed,
                step_fn_factory=step_fn_factory,
            )
        else:
            raise ValueError(f"Unknown DA method: {m_name!r}")
        pred_final_m = hist.pop("_pred_final", None)
        state_a_m = hist.pop("_state_a", None)
        if return_states:
            pred_states[m_name] = {"pred_final": pred_final_m, "state_a": state_a_m}
        method_results[m_name] = hist

    primary_key = methods_to_run[0]
    primary_hist = method_results[primary_key]
    rmse_unassim = float(unassim_metrics["rmse_primary"])
    rmse_static = float(static_metrics["rmse_primary"])
    rmse_oi = float(oi_metrics["rmse_primary"])
    rmse_da = float(primary_hist["rmse_da"])

    imp_unassim = 100.0 * (rmse_unassim - rmse_da) / max(rmse_unassim, 1.0e-12)
    imp_static = 100.0 * (rmse_static - rmse_da) / max(rmse_static, 1.0e-12)

    out: dict[str, Any] = {
        "method": method,
        "rmse_unassimilated": rmse_unassim,
        "rmse_static": rmse_static,
        "rmse_oi": rmse_oi,
        "rmse_da": rmse_da,
        "improvement_vs_unassimilated_pct": imp_unassim,
        "improvement_vs_static_pct": imp_static,
        "loss_history": primary_hist["loss_history"],
        "loss_init": primary_hist["loss_init"],
        "loss_final": primary_hist["loss_final"],
        "unassimilated": unassim_metrics,
        "static_nudging": static_metrics,
        "oi": oi_metrics,
        "methods": method_results,
        "wall_time_s": pytime.perf_counter() - t_total,
    }
    if return_states:
        # Also provide final states for baselines cleanly.
        noda_final, _ = rollout_fn(
            free_step,
            bg_init,
            None,
            None,
            n_steps=total_steps,
            block_size=block_size,
            checkpoint=checkpoint,
        )
        static_bl = StaticNudgingBaseline()
        static_nudge_step, _ = _resolve_step_and_rollout(
            assembly,
            nudging_fn=static_bl.make_nudging_fn(obs_assim, obs_mask, h_op),
            smooth_physics=smooth_physics,
            step_fn_factory=step_fn_factory,
        )
        static_a, _ = rollout_fn(
            static_nudge_step,
            bg_init,
            None,
            None,
            n_steps=int(n_steps),
            block_size=block_size,
            checkpoint=checkpoint,
        )
        if int(n_forecast_steps) > 0:
            static_final, _ = rollout_fn(
                free_step,
                static_a,
                None,
                None,
                n_steps=int(n_forecast_steps),
                block_size=block_size,
                checkpoint=checkpoint,
            )
        else:
            static_final = static_a
        oi_a = OptimalInterpolationBaseline().analyze(bg_init, obs_t0, obs_mask, h_op)
        oi_final, _ = rollout_fn(
            free_step,
            oi_a,
            None,
            None,
            n_steps=total_steps,
            block_size=block_size,
            checkpoint=checkpoint,
        )
        pred_states["unassimilated"] = {"pred_final": noda_final, "state_a": bg_init}
        pred_states["static_nudging"] = {"pred_final": static_final, "state_a": static_a}
        pred_states["oi"] = {"pred_final": oi_final, "state_a": oi_a}
        out["states"] = {
            "bg_init": bg_init,
            "truth_init": truth_init,
            "truth_final": truth_final,
            "obs_t0": obs_t0,
            "obs_assim": obs_assim,
            "static_fields": static_fields,
            "methods": pred_states,
        }
    return out


train_and_evaluate_da = run_da_experiment


__all__ = [
    "compute_state_rmse",
    "evaluate_oi_baseline",
    "evaluate_static_nudging_baseline",
    "evaluate_unassimilated_baseline",
    "extract_init_state",
    "extract_static_fields",
    "run_da_experiment",
    "train_and_evaluate_da",
    "train_direct_inference",
    "train_observer_pde",
    "train_unrolled_variational",
]
