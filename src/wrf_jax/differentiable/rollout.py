"""Pure-JAX differentiable WRF-JAX stepper and 2-level nested jax.checkpoint rollout engine."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
import os
from typing import Any

os.environ.setdefault("WRF_PY_EXECUTABLE_CACHE", "0")
os.environ.setdefault("WRF_PY_FUSED_RK_TENDENCY", "0")

import jax
import jax.numpy as jnp

from wrf_jax.core.conversion import fields_to_model_state
from wrf_jax.core.direct_step import build_direct_step_plan, run_direct_step
from wrf_jax.core.state import ModelState
from wrf_jax.differentiable.smooth_physics import (
    get_smooth_temperature,
    smooth_physics_context,
)


_MOIST_SPECIES_CHANNELS: tuple[tuple[str, int], ...] = (
    ("qvapor", 1),
    ("qcloud", 2),
    ("qrain", 3),
    ("qice", 4),
    ("qsnow", 5),
    ("qgraup", 6),
)

_DRY_BASE_NAMES: tuple[str, ...] = ("u", "v", "w", "t", "ph", "mu")


def _num_moist_from_fields(fields: Mapping[str, Any]) -> int:
    moist = fields.get("moist")
    if moist is None:
        return 2
    return int(jnp.asarray(moist).shape[-1])


def _num_scalar_from_fields(fields: Mapping[str, Any]) -> int:
    scalar = fields.get("scalar")
    if scalar is None:
        return 0
    return int(jnp.asarray(scalar).shape[-1])


def _zero_width_species_like(fields: Mapping[str, Any]) -> jax.Array:
    source = fields.get("moist", fields.get("scalar", fields.get("t_2")))
    arr = jnp.asarray(source)
    if arr.ndim >= 4:
        return jnp.zeros(arr.shape[:-1] + (0,), dtype=arr.dtype)
    return jnp.zeros(arr.shape + (0,), dtype=arr.dtype)


def _refresh_dry_aliases(fields: dict[str, Any], *, sync_time_level_1: bool = False) -> None:
    for base in _DRY_BASE_NAMES:
        k2 = f"{base}_2"
        if k2 in fields:
            val = fields[k2]
            fields[base] = val
            if sync_time_level_1 and f"{base}_1" in fields:
                fields[f"{base}_1"] = val


def _sync_moist_to_species(fields: dict[str, Any]) -> None:
    if "moist" not in fields:
        return
    moist = jnp.asarray(fields["moist"])
    if moist.ndim != 4:
        return
    n_ch = moist.shape[-1]
    for name, ch in _MOIST_SPECIES_CHANNELS:
        if ch < n_ch:
            fields[name] = moist[..., ch]


def _seed_step_scratch(fields: dict[str, Any]) -> None:
    shape_sources = (
        ("ru_tendf", "u_2"),
        ("rv_tendf", "v_2"),
        ("rw_tendf", "w_2"),
        ("ph_tendf", "ph_2"),
        ("t_tendf", "t_2"),
        ("tke_tend", "t_2"),
        ("mu_tendf", "mu_2"),
        ("moist_tend", "moist"),
        ("scalar_tend", "scalar"),
    )
    for name, source_name in shape_sources:
        if name not in fields and source_name in fields:
            fields[name] = jnp.zeros_like(jnp.asarray(fields[source_name]))
    for name, source_name in (("chem_tend", "chem"), ("tracer_tend", "tracer")):
        if name not in fields:
            if source_name in fields:
                fields[name] = jnp.zeros_like(jnp.asarray(fields[source_name]))
            else:
                fields[name] = _zero_width_species_like(fields)
    for name in ("chem", "tracer"):
        if name not in fields:
            fields[name] = _zero_width_species_like(fields)
    if "moist_old" not in fields and "moist" in fields:
        fields["moist_old"] = jnp.asarray(fields["moist"])


def _apply_tendency_increment(
    out_fields: dict[str, Any],
    dt_seconds: float,
    *,
    du: Any = None,
    dv: Any = None,
    dth: Any = None,
    dqv: Any = None,
    hydrometeor_tends: Mapping[str, Any] | None = None,
) -> None:
    """Apply Lie-Trotter operator-split tendency increments onto post-step fields."""
    if du is not None and "u_2" in out_fields:
        u2 = jnp.asarray(out_fields["u_2"])
        out_fields["u_2"] = u2 + jnp.asarray(dt_seconds, dtype=u2.dtype) * jnp.asarray(du, dtype=u2.dtype)
    if dv is not None and "v_2" in out_fields:
        v2 = jnp.asarray(out_fields["v_2"])
        out_fields["v_2"] = v2 + jnp.asarray(dt_seconds, dtype=v2.dtype) * jnp.asarray(dv, dtype=v2.dtype)
    if dth is not None and "t_2" in out_fields:
        t2 = jnp.asarray(out_fields["t_2"])
        out_fields["t_2"] = t2 + jnp.asarray(dt_seconds, dtype=t2.dtype) * jnp.asarray(dth, dtype=t2.dtype)

    if "moist" in out_fields:
        moist = jnp.asarray(out_fields["moist"])
        moist_updated = False
        if dqv is not None and moist.ndim == 4 and moist.shape[-1] > 1:
            qv_new = moist[..., 1] + jnp.asarray(dt_seconds, dtype=moist.dtype) * jnp.asarray(dqv, dtype=moist.dtype)
            moist = moist.at[..., 1].set(qv_new)
            moist_updated = True
        if hydrometeor_tends:
            for species_name, ch in _MOIST_SPECIES_CHANNELS:
                if ch == 1 or species_name not in hydrometeor_tends:
                    continue
                tend = hydrometeor_tends[species_name]
                if tend is not None and moist.ndim == 4 and moist.shape[-1] > ch:
                    val_new = moist[..., ch] + jnp.asarray(dt_seconds, dtype=moist.dtype) * jnp.asarray(tend, dtype=moist.dtype)
                    moist = moist.at[..., ch].set(val_new)
                    moist_updated = True
        if moist_updated:
            out_fields["moist"] = moist
    elif dqv is not None and "qvapor" in out_fields:
        qv = jnp.asarray(out_fields["qvapor"])
        out_fields["qvapor"] = qv + jnp.asarray(dt_seconds, dtype=qv.dtype) * jnp.asarray(dqv, dtype=qv.dtype)


def _unpack_neural_tendencies(
    res: Any,
) -> tuple[Any, Any, Any, Any]:
    if isinstance(res, Mapping):
        du = res.get("du", res.get("u", res.get("ruphten")))
        dv = res.get("dv", res.get("v", res.get("rvphten")))
        dth = res.get("dt", res.get("dth", res.get("t", res.get("rthphten"))))
        dqv = res.get("dqv", res.get("qvapor", res.get("rqvphten")))
        return du, dv, dth, dqv
    if isinstance(res, (tuple, list)) and len(res) == 4:
        return res[0], res[1], res[2], res[3]
    raise TypeError(
        "neural_physics_fn must return a 4-tuple (du, dv, dt, dqv) or a dict of tendencies"
    )


def _unpack_nudging_tendencies(
    res: Any,
) -> tuple[Any, Any, Any, Any, dict[str, Any], dict[str, Any]]:
    recorded: dict[str, Any] = {}
    hydro: dict[str, Any] = {}
    if isinstance(res, Mapping):
        du = res.get("rundgdten", res.get("du"))
        dv = res.get("rvndgdten", res.get("dv"))
        dth = res.get("rthndgdten", res.get("dt", res.get("dth")))
        dqv = res.get("rqvndgdten", res.get("dqv"))
        for key, val in (
            ("rundgdten", du),
            ("rvndgdten", dv),
            ("rthndgdten", dth),
            ("rqvndgdten", dqv),
        ):
            if val is not None:
                recorded[key] = val
        for species, aliases in (
            ("qcloud", ("rqcndgdten", "rqcloudndgdten", "qcloud", "dqc")),
            ("qrain", ("rqrndgdten", "rqrainndgdten", "qrain", "dqr")),
            ("qice", ("rqindgdten", "rqicendgdten", "qice", "dqi")),
            ("qsnow", ("rqsndgdten", "rqsnowndgdten", "qsnow", "dqs")),
            ("qgraup", ("rqgndgdten", "rqgraupndgdten", "qgraup", "dqg")),
        ):
            for alias in aliases:
                if alias in res and res[alias] is not None:
                    hydro[species] = res[alias]
                    break
        return du, dv, dth, dqv, hydro, recorded
    if isinstance(res, (tuple, list)) and len(res) == 4:
        du, dv, dth, dqv = res
        recorded = {
            "rundgdten": du,
            "rvndgdten": dv,
            "rthndgdten": dth,
            "rqvndgdten": dqv,
        }
        return du, dv, dth, dqv, hydro, recorded
    raise TypeError(
        "nudging_fn must return a dict with rundgdten/rvndgdten/rthndgdten/rqvndgdten "
        "or a 4-tuple (rundgdten, rvndgdten, rthndgdten, rqvndgdten)"
    )


_PROGNOSTIC_STATE_NAMES: tuple[str, ...] = (
    "u_1", "u_2", "v_1", "v_2", "w_1", "w_2",
    "t_1", "t_2", "ph_1", "ph_2", "mu_1", "mu_2",
    "p", "pb", "phb", "al", "alt", "rho", "psfc", "p_hyd",
    "moist", "qvapor", "qcloud", "qrain", "qice", "qsnow", "qgraup",
    # Thompson's prognostic number concentrations (ice, rain): without them the
    # step would restart every column from the case's initial Ni/Nr.
    "scalar",
)


def init_state_from_assembly(assembly: Any) -> ModelState:
    """Extract a compact pure-JAX ``ModelState`` PyTree of prognostic fields from a ``RuntimeAssembly``."""
    names = [name for name in _PROGNOSTIC_STATE_NAMES if name in assembly.fields]
    if not names:
        return fields_to_model_state(assembly.fields, assembly.grid, dynamic_only=True)
    return fields_to_model_state(assembly.fields, assembly.grid, array_names=names)


def make_differentiable_step(
    assembly: Any,
    smooth_physics: bool = True,
    neural_physics_fn: Callable[..., Any] | None = None,
    nudging_fn: Callable[..., Any] | None = None,
    smooth_temperature: float | None = None,
) -> Callable[[ModelState, Any, Any], ModelState]:
    """Build a pure-JAX, ``jax.grad``-compatible single-step function ``(state, params, forcing) -> next_state``.

    Uses ``build_direct_step_plan`` + ``run_direct_step`` directly without ``donate_argnums``
    or host-staged executable cache side effects, preserving the caller's exact ``ModelState``
    PyTree structure (``state.array_names``).
    """
    compiled_grid = copy.copy(assembly.grid)
    config_flags = assembly.config_flags
    base_fields = dict(assembly.fields)

    plan = build_direct_step_plan(
        grid=compiled_grid,
        config_flags=config_flags,
        callbacks=assembly.callbacks,
        num_moist=_num_moist_from_fields(base_fields),
        num_scalar=_num_scalar_from_fields(base_fields),
    )

    dt_seconds = float(
        getattr(
            compiled_grid,
            "dt",
            getattr(getattr(assembly, "case", None), "config", None).time_step
            if getattr(getattr(assembly, "case", None), "config", None) is not None
            else 60.0,
        )
    )
    boundary_interval_seconds = int(
        getattr(
            config_flags,
            "boundary_interval_seconds",
            getattr(
                getattr(getattr(assembly, "case", None), "config", None),
                "boundary_interval_seconds",
                0,
            ),
        )
    )

    def step_fn(state: ModelState, params: Any = None, forcing: Any = None) -> ModelState:
        fields = dict(base_fields)
        fields.update(state.as_dict())
        if isinstance(forcing, Mapping):
            fields.update(forcing)

        # Synchronize model clock fields from explicit JAX TimeState.
        fields["itimestep"] = state.time.itimestep
        fields["elapsed_seconds"] = state.time.elapsed_seconds
        fields["curr_secs"] = state.time.elapsed_seconds
        fields["curr_secs2"] = state.time.elapsed_seconds
        fields["dtbc"] = state.time.dtbc

        _refresh_dry_aliases(fields, sync_time_level_1=False)
        _sync_moist_to_species(fields)
        _seed_step_scratch(fields)

        # Evaluate neural physics residual and/or observer-PDE nudging on pre-step state.
        neural_tends: tuple[Any, Any, Any, Any] | None = None
        if neural_physics_fn is not None and params is not None:
            u_in = fields["u_2"]
            v_in = fields["v_2"]
            t_in = fields["t_2"]
            if "moist" in fields and jnp.asarray(fields["moist"]).ndim == 4:
                qv_in = fields["moist"][..., 1]
            else:
                qv_in = fields["qvapor"]
            p_in = fields.get("p", fields.get("pb", jnp.zeros_like(t_in)))
            neural_tends = _unpack_neural_tendencies(
                neural_physics_fn(params, u_in, v_in, t_in, qv_in, p_in)
            )

        nudging_tends: tuple[Any, Any, Any, Any, dict[str, Any], dict[str, Any]] | None = None
        if nudging_fn is not None:
            nudging_tends = _unpack_nudging_tendencies(nudging_fn(state, params, forcing))

        # Execute pure-JAX WRF RK3 dynamical core + configured physics.
        active_temp = (
            get_smooth_temperature()
            if smooth_temperature is None
            else float(smooth_temperature)
        )
        with smooth_physics_context(bool(smooth_physics), temperature=active_temp):
            result = run_direct_step(
                plan=plan,
                grid=compiled_grid,
                config_flags=config_flags,
                fields=fields,
                moist=fields["moist"],
                scalar=fields.get("scalar"),
            )

        out_fields = dict(fields)
        out_fields.update(result.fields)

        # Operator-split coupling for neural physics residual and observer-PDE nudging.
        if neural_tends is not None:
            du, dv, dth, dqv = neural_tends
            _apply_tendency_increment(
                out_fields,
                dt_seconds,
                du=du,
                dv=dv,
                dth=dth,
                dqv=dqv,
            )

        if nudging_tends is not None:
            du_n, dv_n, dth_n, dqv_n, hydro_n, recorded_n = nudging_tends
            out_fields.update(recorded_n)
            _apply_tendency_increment(
                out_fields,
                dt_seconds,
                du=du_n,
                dv=dv_n,
                dth=dth_n,
                dqv=dqv_n,
                hydrometeor_tends=hydro_n,
            )

        _refresh_dry_aliases(out_fields, sync_time_level_1=True)
        _sync_moist_to_species(out_fields)

        next_time = state.time.advance(dt_seconds, boundary_interval_seconds)
        next_arrays = []
        for name, tmpl in zip(state.array_names, state.arrays):
            val = jnp.asarray(out_fields.get(name, fields[name]))
            tmpl_arr = jnp.asarray(tmpl)
            if val.shape != tmpl_arr.shape and val.ndim == tmpl_arr.ndim:
                if all(o >= t for o, t in zip(val.shape, tmpl_arr.shape)):
                    val = val[tuple(slice(0, t) for t in tmpl_arr.shape)]
            if val.dtype != tmpl_arr.dtype:
                val = val.astype(tmpl_arr.dtype)
            next_arrays.append(val)
        return ModelState(
            array_names=state.array_names,
            arrays=tuple(next_arrays),
            time=next_time,
        )

    step_fn._wrf_direct_step = True  # type: ignore[attr-defined]
    return step_fn


def _normalize_forcing_seq(forcing_seq: Any, n_steps: int) -> Any:
    if forcing_seq is None:
        return None
    if isinstance(forcing_seq, (list, tuple)):
        if len(forcing_seq) != n_steps:
            raise ValueError(
                f"forcing_seq sequence length ({len(forcing_seq)}) must equal n_steps ({n_steps})"
            )
        if n_steps == 0 or all(item is None for item in forcing_seq):
            return None
        return jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs, axis=0),
            *forcing_seq,
        )
    leaves = jax.tree_util.tree_leaves(forcing_seq)
    for leaf in leaves:
        arr = jnp.asarray(leaf)
        if arr.ndim == 0 or arr.shape[0] != n_steps:
            raise ValueError(
                f"forcing_seq leaf shape {arr.shape} must have leading axis n_steps={n_steps}"
            )
    return forcing_seq


def differentiable_rollout(
    step_fn: Callable[[ModelState, Any, Any], ModelState],
    init_state: ModelState,
    params: Any,
    forcing_seq: Any,
    n_steps: int,
    block_size: int = 10,
    checkpoint: bool = True,
) -> tuple[ModelState, ModelState]:
    """Run an ``n_steps`` differentiable rollout using 2-level nested ``jax.lax.scan`` + ``jax.checkpoint``.

    Parameters
    ----------
    step_fn:
        Pure-JAX step function ``(state, params, forcing) -> next_state``.
    init_state:
        Initial ``ModelState`` PyTree.
    params:
        Trainable parameter PyTree (or ``None``), threaded explicitly through
        checkpoint boundaries for clean reverse-mode AD.
    forcing_seq:
        ``None``, a Python sequence of length ``n_steps``, or a PyTree whose
        leaves have leading dimension ``n_steps``.
    n_steps:
        Total number of integration steps (>= 0).
    block_size:
        Number of steps per outer checkpointed block (> 0). Need not divide ``n_steps``.
    checkpoint:
        When ``True``, applies 2-level ``jax.checkpoint(..., policy=jax.checkpoint_policies.nothing_saveable)``
        so peak reverse-mode memory scales sub-linearly with ``n_steps``.

    Returns
    -------
    (final_state, trajectory_snapshots):
        ``final_state`` is the ``ModelState`` after ``n_steps``, and
        ``trajectory_snapshots`` is a ``ModelState`` PyTree whose leaves have
        leading axis ``n_steps``.
    """
    n_steps_int = int(n_steps)
    block_size_int = int(block_size)
    if n_steps_int < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps_int}")
    if block_size_int <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size_int}")

    if n_steps_int == 0:
        empty_snaps = jax.tree_util.tree_map(
            lambda x: jnp.empty((0,) + jnp.asarray(x).shape, dtype=jnp.asarray(x).dtype),
            init_state,
        )
        return init_state, empty_snaps

    forcing_tree = _normalize_forcing_seq(forcing_seq, n_steps_int)
    remat_policy = jax.checkpoint_policies.nothing_saveable

    def _single_step(carry: ModelState, p: Any, f: Any) -> ModelState:
        return step_fn(carry, p, f)

    inner_step = (
        jax.checkpoint(_single_step, policy=remat_policy)
        if (checkpoint and block_size_int > 1)
        else _single_step
    )

    if getattr(step_fn, "_wrf_direct_step", False):
        # WRF-JAX's run_direct_step traces ~19.6k equations on JAX 0.11.1; wrapping it in
        # jax.lax.scan forces monolithic XLA inlining (>180s compile). Using a 2-level nested
        # Python block loop with jax.checkpoint(nothing_saveable) preserves genuine
        # rematerialization while dispatching WRF-JAX's cached per-kernel JITs cleanly.
        def _slice_forcing(idx: int) -> Any:
            if forcing_tree is None:
                return None
            return jax.tree_util.tree_map(lambda x: x[idx], forcing_tree)

        def _make_block_runner(blk_len: int) -> Callable[[ModelState, Any, list[Any]], tuple[ModelState, list[ModelState]]]:
            def _run_py_block(
                carry: ModelState,
                p: Any,
                blk_forcings: list[Any],
            ) -> tuple[ModelState, list[ModelState]]:
                cur = carry
                snaps: list[ModelState] = []
                for k in range(blk_len):
                    cur = inner_step(cur, p, blk_forcings[k])
                    snaps.append(cur)
                return cur, snaps

            return (
                jax.checkpoint(_run_py_block, policy=remat_policy)
                if checkpoint
                else _run_py_block
            )

        state = init_state
        all_snaps: list[ModelState] = []
        full_runner = _make_block_runner(block_size_int)
        step_idx = 0
        while step_idx < n_steps_int:
            chunk = min(block_size_int, n_steps_int - step_idx)
            runner = full_runner if chunk == block_size_int else _make_block_runner(chunk)
            blk_f = [_slice_forcing(step_idx + k) for k in range(chunk)]
            state, chunk_snaps = runner(state, params, blk_f)
            all_snaps.extend(chunk_snaps)
            step_idx += chunk

        trajectory_snapshots = jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs, axis=0),
            *all_snaps,
        )
        return state, trajectory_snapshots

    n_full_blocks = n_steps_int // block_size_int
    remainder = n_steps_int % block_size_int
    n_full_steps = n_full_blocks * block_size_int

    state = init_state
    full_snaps: ModelState | None = None
    rem_snaps: ModelState | None = None

    if n_full_blocks > 0:
        def _run_block(
            carry: ModelState,
            p: Any,
            block_forcing: Any,
        ) -> tuple[ModelState, ModelState]:
            def _inner_body(
                inner_carry: ModelState,
                step_forcing: Any,
            ) -> tuple[ModelState, ModelState]:
                nxt = inner_step(inner_carry, p, step_forcing)
                return nxt, nxt

            return jax.lax.scan(
                _inner_body,
                carry,
                block_forcing,
                length=block_size_int,
            )

        block_fn = (
            jax.checkpoint(_run_block, policy=remat_policy)
            if checkpoint
            else _run_block
        )

        if forcing_tree is None:
            outer_forcing = None
        else:
            outer_forcing = jax.tree_util.tree_map(
                lambda x: x[:n_full_steps].reshape((n_full_blocks, block_size_int) + x.shape[1:]),
                forcing_tree,
            )

        def _outer_body(
            outer_carry: ModelState,
            blk_forcing: Any,
        ) -> tuple[ModelState, ModelState]:
            return block_fn(outer_carry, params, blk_forcing)

        state, block_snaps = jax.lax.scan(
            _outer_body,
            state,
            outer_forcing,
            length=n_full_blocks,
        )
        full_snaps = jax.tree_util.tree_map(
            lambda x: x.reshape((n_full_steps,) + x.shape[2:]),
            block_snaps,
        )

    if remainder > 0:
        def _run_remainder(
            carry: ModelState,
            p: Any,
            rem_forcing_in: Any,
        ) -> tuple[ModelState, ModelState]:
            def _rem_body(
                inner_carry: ModelState,
                step_forcing: Any,
            ) -> tuple[ModelState, ModelState]:
                nxt = inner_step(inner_carry, p, step_forcing)
                return nxt, nxt

            return jax.lax.scan(
                _rem_body,
                carry,
                rem_forcing_in,
                length=remainder,
            )

        rem_fn = (
            jax.checkpoint(_run_remainder, policy=remat_policy)
            if checkpoint
            else _run_remainder
        )

        if forcing_tree is None:
            rem_forcing = None
        else:
            rem_forcing = jax.tree_util.tree_map(
                lambda x: x[n_full_steps:],
                forcing_tree,
            )

        state, rem_snaps = rem_fn(state, params, rem_forcing)

    if full_snaps is not None and rem_snaps is not None:
        trajectory_snapshots = jax.tree_util.tree_map(
            lambda a, b: jnp.concatenate([a, b], axis=0),
            full_snaps,
            rem_snaps,
        )
    elif full_snaps is not None:
        trajectory_snapshots = full_snaps
    else:
        assert rem_snaps is not None
        trajectory_snapshots = rem_snaps

    return state, trajectory_snapshots


__all__ = [
    "differentiable_rollout",
    "init_state_from_assembly",
    "make_differentiable_step",
]
