"""Multi-GPU jax.sharding support for WRF-JAX rollouts and differentiable DA.

Provides clean, public JAX 0.11.1 sharding utilities (Mesh, NamedSharding,
PartitionSpec, shard_map, and lax.pmean) supporting:
- 1D domain row-parallel ("row") and 2D ensemble x domain ("batch", "row") meshes
- Heterogeneous ModelState / TimeState / dict PyTrees with WRF (x, y) and
  (x, z, y[, s]) axis conventions
- Graceful handling of non-divisible grid dimensions (replication by default,
  optional strict validation, and edge-padding/unpadding helpers)
- Differentiable sharded rollouts with jax.lax.scan + jax.checkpoint and
  optional shard_map + halo_exchange
- Multi-GPU value_and_grad with jax.lax.pmean gradient synchronization across
  the "batch" axis
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, is_dataclass, replace
import inspect
import math
import os
from typing import Any, Callable, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

StateT = TypeVar("StateT")

_VALID_MODES = ("row", "batch_row")


def init_distributed_if_needed(
    *,
    env: Any | None = None,
    initializer: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Initialize ``jax.distributed`` from QZ/Slurm/JAX env vars BEFORE ``jax.devices()``.

    Supports QZ multi-node env vars (``MASTER_ADDR``, ``MASTER_PORT``, ``WORLD_SIZE``,
    ``RANK``) as well as ``JAX_COORDINATOR_ADDRESS``, ``JAX_NUM_PROCESSES``,
    ``JAX_PROCESS_ID``, and Slurm equivalents. Safe no-op for single-process runs.
    """
    env_map = os.environ if env is None else env

    def _first_int(*keys: str, default: int) -> int:
        for k in keys:
            raw = str(env_map.get(k, "")).strip()
            if raw:
                try:
                    return int(raw)
                except ValueError:
                    continue
        return default

    num_processes = _first_int("JAX_NUM_PROCESSES", "WORLD_SIZE", "NNODES", "SLURM_NTASKS", default=1)
    process_id = _first_int("JAX_PROCESS_ID", "RANK", "NODE_RANK", "SLURM_PROCID", default=0)

    coord = str(env_map.get("JAX_COORDINATOR_ADDRESS", "")).strip()
    if not coord:
        master_addr = str(env_map.get("MASTER_ADDR", "")).strip()
        master_port = str(env_map.get("MASTER_PORT", "23456")).strip() or "23456"
        if master_addr:
            coord = master_addr if ":" in master_addr else f"{master_addr}:{master_port}"

    if num_processes <= 1 or not coord:
        return {
            "initialized": False,
            "num_processes": num_processes,
            "process_id": process_id,
            "coordinator_address": coord or None,
        }

    is_init_fn = getattr(jax.distributed, "is_initialized", None)
    if callable(is_init_fn) and is_init_fn():
        return {
            "initialized": True,
            "already_initialized": True,
            "num_processes": num_processes,
            "process_id": process_id,
            "coordinator_address": coord,
        }

    init_fn = initializer if initializer is not None else jax.distributed.initialize
    init_fn(
        coordinator_address=coord,
        num_processes=num_processes,
        process_id=process_id,
    )
    return {
        "initialized": True,
        "already_initialized": False,
        "num_processes": num_processes,
        "process_id": process_id,
        "coordinator_address": coord,
    }


def _get_shard_map() -> Callable:
    """Return top-level jax.shard_map with fallback to jax.experimental.shard_map."""
    smap = getattr(jax, "shard_map", None)
    if smap is not None:
        return smap
    from jax.experimental.shard_map import shard_map as exp_shard_map

    return exp_shard_map


def _shard_map_check_kwargs(smap: Callable) -> dict[str, bool]:
    """Return version-compatible check keyword argument for shard_map."""
    try:
        params = inspect.signature(smap).parameters
    except (TypeError, ValueError):
        return {}
    if "check_vma" in params:
        return {"check_vma": False}
    if "check_rep" in params:
        return {"check_rep": False}
    return {}


def _is_array_like(value: Any) -> bool:
    """Return True if value is a JAX/NumPy array or numeric scalar leaf."""
    if value is None or isinstance(value, (bool, str, bytes)):
        return False
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return True
    return isinstance(value, (int, float, complex, np.number))


def _is_tracer(value: Any) -> bool:
    """Return True if value is a JAX tracer without importing private APIs."""
    return hasattr(value, "aval") and not hasattr(value, "addressable_shards")


def _validate_mode(mode: str) -> str:
    if mode not in _VALID_MODES:
        raise ValueError(
            f"Unsupported sharding mode {mode!r}; expected one of {_VALID_MODES}."
        )
    return mode


def _infer_row_axis(ndim: int, mode: str) -> int | None:
    """Return the WRF-JAX south_north ('y') row axis index for a given rank and mode.

    WRF-JAX axis conventions:
      - mode='row':
        * 0D / 1D (scalars, TimeState, znu/znw): None (replicated)
        * 2D (x, y): axis 1
        * 3D+ (x, z, y[, s]): axis 2
      - mode='batch_row':
        * 0D / 1D / 2D (scalars, batched TimeState (B,), batched 1D (B, z)): None
        * 3D (B, x, y): axis 2
        * 4D+ (B, x, z, y[, s]): axis 3
    """
    if mode == "row":
        if ndim == 2:
            return 1
        if ndim >= 3:
            return 2
        return None
    if mode == "batch_row":
        if ndim == 3:
            return 2
        if ndim >= 4:
            return 3
        return None
    raise ValueError(f"Unsupported sharding mode {mode!r}.")


def _trim_partition_spec(axes: list[str | None]) -> PartitionSpec:
    """Strip trailing None entries to produce a canonical PartitionSpec."""
    trimmed = list(axes)
    while trimmed and trimmed[-1] is None:
        trimmed.pop()
    return PartitionSpec(*trimmed)


def _mesh_axis_sizes(mesh: Mesh) -> tuple[bool, int, bool, int]:
    """Return (has_batch, batch_shards, has_row, row_shards) for a Mesh."""
    shape_map = dict(mesh.shape)
    has_batch = "batch" in shape_map
    batch_shards = int(shape_map.get("batch", 1))
    has_row = "row" in shape_map
    row_shards = int(shape_map.get("row", 1))
    return has_batch, batch_shards, has_row, row_shards


@dataclass(frozen=True)
class PaddingMetadata:
    """Per-leaf metadata recording edge padding applied along the 'row' axis."""

    mode: str
    row_shards: int
    leaf_specs: tuple[tuple[int | None, int, int], ...]
    treedef: Any

    @property
    def has_padding(self) -> bool:
        return any(padded > orig for _, orig, padded in self.leaf_specs)


def create_mesh(
    num_devices: int | None = None,
    mesh_shape: tuple[int, ...] | None = None,
) -> Mesh:
    """Create a 1D ('row',) or 2D ('batch', 'row') jax.sharding.Mesh.

    Uses jax.devices() directly (never core/devices.py::configured_devices())
    so virtual CPU devices via --xla_force_host_platform_device_count work
    identically to physical multi-GPU clusters.
    """
    all_devices = list(jax.devices())
    available = len(all_devices)
    if available < 1:
        raise ValueError("No JAX devices available to construct a sharding mesh.")

    if mesh_shape is not None:
        shape_tuple = tuple(int(dim) for dim in mesh_shape)
        if len(shape_tuple) not in (1, 2):
            raise ValueError(
                f"mesh_shape must have length 1 or 2, got {shape_tuple!r}."
            )
        if any(dim <= 0 for dim in shape_tuple):
            raise ValueError(
                f"All mesh_shape dimensions must be positive, got {shape_tuple!r}."
            )
        expected = math.prod(shape_tuple)
        if num_devices is not None:
            num_devices_i = int(num_devices)
            if num_devices_i != expected:
                raise ValueError(
                    f"num_devices={num_devices_i} does not match product of "
                    f"mesh_shape={shape_tuple} ({expected})."
                )
        if expected > available:
            raise ValueError(
                f"Requested mesh_shape={shape_tuple} requires {expected} devices, "
                f"but only {available} JAX devices are available."
            )
        selected = np.asarray(all_devices[:expected], dtype=object).reshape(shape_tuple)
        axis_names = ("row",) if len(shape_tuple) == 1 else ("batch", "row")
        return Mesh(selected, axis_names=axis_names)

    if num_devices is None:
        count = available
    else:
        count = int(num_devices)
        if count < 1 or count > available:
            raise ValueError(
                f"num_devices must be in [1, {available}], got {count}."
            )
    selected = np.asarray(all_devices[:count], dtype=object)
    return Mesh(selected, axis_names=("row",))


def make_state_specs(
    state: StateT,
    mesh: Mesh,
    mode: str = "row",
    *,
    strict: bool = False,
) -> Any:
    """Build a PyTree of PartitionSpec matching state for the given mesh and mode.

    Handles both 1D ('row',) and 2D ('batch', 'row') meshes gracefully:
    - mode='batch_row' on a 1D ('row',) mesh replicates the batch axis and
      shards the row axis where divisible.
    - mode='row' on a 2D ('batch', 'row') mesh such as (8, 1) replicates
      when row_shards == 1 and shards the row axis when row_shards > 1.
    - Leaves whose row dimension is not divisible by row_shards are replicated
      along 'row' unless strict=True, in which case a ValueError is raised.
    """
    _validate_mode(mode)
    has_batch, batch_shards, has_row, row_shards = _mesh_axis_sizes(mesh)

    def _leaf_spec(leaf: Any) -> PartitionSpec | None:
        if not _is_array_like(leaf):
            return None
        shape = tuple(int(s) for s in np.shape(leaf))
        ndim = len(shape)
        if ndim == 0:
            return PartitionSpec()

        axes: list[str | None] = [None] * ndim

        if mode == "batch_row" and has_batch and batch_shards > 1:
            if shape[0] % batch_shards == 0:
                axes[0] = "batch"
            elif strict:
                raise ValueError(
                    f"Batch dimension {shape[0]} for leaf shape {shape} is not "
                    f"divisible by batch sharding dimension {batch_shards}."
                )

        row_axis = _infer_row_axis(ndim, mode)
        if row_axis is not None and has_row and row_shards > 1:
            dim_size = shape[row_axis]
            if dim_size % row_shards == 0:
                axes[row_axis] = "row"
            elif strict:
                raise ValueError(
                    f"Leaf shape {shape} at row axis {row_axis} (size {dim_size}) "
                    f"is not divisible by sharding dimension {row_shards} along 'row'."
                )

        return _trim_partition_spec(axes)

    return jax.tree_util.tree_map(_leaf_spec, state)


def pad_state_for_mesh(
    state: StateT,
    mesh: Mesh,
    mode: str = "row",
) -> tuple[StateT, PaddingMetadata]:
    """Edge-pad array leaves along the WRF row axis to multiples of row_shards.

    Matches TiledStateLayout's jnp.pad(..., mode='edge') convention so
    staggered fields (e.g. v_2 with ny+1) and odd grids can be evenly sharded
    and cleanly unpadded back to their exact original shapes.
    """
    _validate_mode(mode)
    _, _, has_row, row_shards = _mesh_axis_sizes(mesh)
    leaves, treedef = jax.tree_util.tree_flatten(state)

    padded_leaves: list[Any] = []
    meta_entries: list[tuple[int | None, int, int]] = []

    for leaf in leaves:
        if not _is_array_like(leaf):
            padded_leaves.append(leaf)
            meta_entries.append((None, 0, 0))
            continue

        arr = leaf if _is_tracer(leaf) else jnp.asarray(leaf)
        row_axis = _infer_row_axis(arr.ndim, mode)
        if row_axis is None or not has_row or row_shards <= 1:
            padded_leaves.append(arr)
            meta_entries.append((None, 0, 0))
            continue

        orig_size = int(arr.shape[row_axis])
        rem = orig_size % row_shards
        if rem == 0:
            padded_leaves.append(arr)
            meta_entries.append((row_axis, orig_size, orig_size))
            continue

        pad_after = row_shards - rem
        padded_size = orig_size + pad_after
        pad_width = [(0, 0)] * arr.ndim
        pad_width[row_axis] = (0, pad_after)
        padded_arr = jnp.pad(arr, pad_width, mode="edge")
        padded_leaves.append(padded_arr)
        meta_entries.append((row_axis, orig_size, padded_size))

    padded_state = jax.tree_util.tree_unflatten(treedef, padded_leaves)
    metadata = PaddingMetadata(
        mode=mode,
        row_shards=row_shards,
        leaf_specs=tuple(meta_entries),
        treedef=treedef,
    )
    return padded_state, metadata


def unpad_state(state: StateT, padding: PaddingMetadata) -> StateT:
    """Slice away edge padding added by pad_state_for_mesh.

    Supports both unstacked states and trajectory PyTrees whose leaves have one
    extra leading time axis (n_steps, ...).
    """
    if not padding.has_padding:
        return state

    leaves, treedef = jax.tree_util.tree_flatten(state)
    if len(leaves) != len(padding.leaf_specs):
        raise ValueError(
            f"State leaf count ({len(leaves)}) does not match PaddingMetadata "
            f"leaf count ({len(padding.leaf_specs)})."
        )

    unpadded_leaves: list[Any] = []
    for leaf, (row_axis, orig_size, padded_size) in zip(
        leaves, padding.leaf_specs, strict=True
    ):
        if row_axis is None or padded_size <= orig_size or not _is_array_like(leaf):
            unpadded_leaves.append(leaf)
            continue

        target_axis = row_axis
        if leaf.shape[target_axis] != padded_size:
            # Handle trajectory leaves with a leading time dimension (n_steps, ...).
            if target_axis + 1 < leaf.ndim and leaf.shape[target_axis + 1] == padded_size:
                target_axis = target_axis + 1
            else:
                raise ValueError(
                    f"Cannot unpad leaf of shape {leaf.shape}: expected padded "
                    f"size {padded_size} along axis {row_axis} (or {row_axis + 1})."
                )
        slicer = [slice(None)] * leaf.ndim
        slicer[target_axis] = slice(0, orig_size)
        unpadded_leaves.append(leaf[tuple(slicer)])

    return jax.tree_util.tree_unflatten(treedef, unpadded_leaves)


def _apply_sharding_tree(tree: StateT, mesh: Mesh, spec_tree: Any) -> StateT:
    """Place concrete leaves with jax.device_put or constrain tracers with NamedSharding."""

    def _place(leaf: Any, spec: PartitionSpec | None) -> Any:
        if spec is None or not _is_array_like(leaf):
            return leaf
        sharding = NamedSharding(mesh, spec)
        if _is_tracer(leaf):
            return jax.lax.with_sharding_constraint(leaf, sharding)
        if not sharding.is_fully_addressable and getattr(leaf, "is_fully_addressable", True):
            # Each controller reads the same original WRF case. Transfer just the
            # slices this controller owns, including any replicated fields.
            host_leaf = np.asarray(leaf)
            return jax.make_array_from_callback(host_leaf.shape, sharding, host_leaf.__getitem__)
        return jax.device_put(jnp.asarray(leaf), sharding)

    return jax.tree_util.tree_map(_place, tree, spec_tree)


def _constrain_sharding_tree(tree: StateT, mesh: Mesh, spec_tree: Any) -> StateT:
    """Apply jax.lax.with_sharding_constraint to all array leaves."""

    def _constrain(leaf: Any, spec: PartitionSpec | None) -> Any:
        if spec is None or not _is_array_like(leaf):
            return leaf
        return jax.lax.with_sharding_constraint(leaf, NamedSharding(mesh, spec))

    return jax.tree_util.tree_map(_constrain, tree, spec_tree)


def shard_state(
    state: StateT,
    mesh: Mesh,
    mode: str = "row",
    *,
    pad_non_divisible: bool = False,
    strict: bool = False,
) -> StateT:
    """Shard a ModelState, dict, or arbitrary PyTree onto a jax.sharding.Mesh.

    Args:
        state: State PyTree (ModelState, WRFState, dict, tuple, dataclass).
        mesh: Target jax.sharding.Mesh (1D ('row',) or 2D ('batch', 'row')).
        mode: 'row' for single-member domain parallelism or 'batch_row' for
            ensemble/batch x domain parallelism.
        pad_non_divisible: If True, edge-pad leaves whose row dimension is not
            divisible by row_shards before sharding.
        strict: If True (and pad_non_divisible is False), raise ValueError when
            any spatial leaf's row dimension is not divisible by row_shards.

    Returns:
        State PyTree with identical structure whose array leaves carry
        NamedSharding(mesh, PartitionSpec(...)).
    """
    _validate_mode(mode)
    work_state = state
    if pad_non_divisible:
        work_state, _ = pad_state_for_mesh(state, mesh, mode=mode)
    spec_tree = make_state_specs(work_state, mesh, mode=mode, strict=strict)
    return _apply_sharding_tree(work_state, mesh, spec_tree)


def shard_assembly(
    assembly: Any,
    mesh: Mesh,
    mode: str = "row",
) -> Any:
    """Place ``assembly.fields`` (base state arrays) onto ``mesh`` alongside ``init_state``.

    Static WRF base fields (``pb``, ``phb``, ``mub``, ``mapfac_*``, etc.) have no
    leading batch axis even in ``batch_row`` mode, so they are row-sharded/replicated
    using ``mode="row"`` onto ``mesh``.
    """
    _validate_mode(mode)
    if isinstance(assembly, dict):
        return shard_state(assembly, mesh, mode="row")
    if not hasattr(assembly, "fields"):
        return assembly
    sharded_fields = shard_state(dict(assembly.fields), mesh, mode="row")
    if is_dataclass(assembly):
        return replace(assembly, fields=sharded_fields)
    out = copy.copy(assembly)
    out.fields = sharded_fields
    return out


def _make_step_adapter(step_fn: Callable) -> Callable[[Any, Any, Any], Any]:
    """Adapt 1-arg, 2-arg, or 3-arg step_fn to a uniform (state, params, forcing) call."""
    try:
        sig = inspect.signature(step_fn)
        params = list(sig.parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        pos_params = [
            p
            for p in params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        arity = None if has_varargs else len(pos_params)
    except (TypeError, ValueError):
        arity = 3

    if arity == 1:
        return lambda st, prm, frc: step_fn(st)
    if arity == 2:
        return lambda st, prm, frc: step_fn(st, prm)
    return lambda st, prm, frc: step_fn(st, prm, frc)


def _scan_rollout(
    step_adapter: Callable[[Any, Any, Any], Any],
    init_state: StateT,
    params: Any,
    forcing_seq: Any,
    n_steps: int,
    block_size: int,
    checkpoint: bool,
) -> tuple[StateT, StateT]:
    """Differentiable scan rollout with optional 2-level jax.checkpoint remat."""
    steps = int(n_steps)
    if steps < 0:
        raise ValueError(f"n_steps must be non-negative, got {steps}.")
    if steps == 0:
        empty_traj = jax.tree_util.tree_map(
            lambda x: jnp.zeros((0,) + tuple(x.shape), dtype=x.dtype)
            if _is_array_like(x)
            else x,
            init_state,
        )
        return init_state, empty_traj

    def _single_step(carry: StateT, forcing_t: Any) -> tuple[StateT, StateT]:
        nxt = step_adapter(carry, params, forcing_t)
        return nxt, nxt

    if not checkpoint:
        return jax.lax.scan(_single_step, init_state, forcing_seq, length=steps)

    policy = jax.checkpoint_policies.nothing_saveable
    eff_block = max(1, min(int(block_size), steps))

    if eff_block == 1 or steps <= eff_block:
        remat_step = jax.checkpoint(_single_step, policy=policy)
        return jax.lax.scan(remat_step, init_state, forcing_seq, length=steps)

    num_blocks = steps // eff_block
    rem_steps = steps % eff_block
    main_steps = num_blocks * eff_block

    def _run_block(carry: StateT, block_forcing: Any) -> tuple[StateT, StateT]:
        return jax.lax.scan(_single_step, carry, block_forcing, length=eff_block)

    remat_block = jax.checkpoint(_run_block, policy=policy)

    if forcing_seq is None:
        block_xs = None
        tail_xs = None
    else:
        block_xs = jax.tree_util.tree_map(
            lambda x: x[:main_steps].reshape((num_blocks, eff_block) + x.shape[1:])
            if _is_array_like(x)
            else x,
            forcing_seq,
        )
        tail_xs = jax.tree_util.tree_map(
            lambda x: x[main_steps:] if _is_array_like(x) else x,
            forcing_seq,
        )

    state_after_blocks, block_trajs = jax.lax.scan(
        remat_block, init_state, block_xs, length=num_blocks
    )
    main_traj = jax.tree_util.tree_map(
        lambda x: x.reshape((main_steps,) + x.shape[2:])
        if _is_array_like(x)
        else x,
        block_trajs,
    )

    if rem_steps == 0:
        return state_after_blocks, main_traj

    remat_tail_step = jax.checkpoint(_single_step, policy=policy)
    final_state, tail_traj = jax.lax.scan(
        remat_tail_step, state_after_blocks, tail_xs, length=rem_steps
    )
    full_traj = jax.tree_util.tree_map(
        lambda a, b: jnp.concatenate([a, b], axis=0) if _is_array_like(a) else a,
        main_traj,
        tail_traj,
    )
    return final_state, full_traj


def _infer_batch_size(state: Any) -> int | None:
    """Infer leading batch dimension size from the first non-scalar array leaf."""
    for leaf in jax.tree_util.tree_leaves(state):
        if _is_array_like(leaf) and np.ndim(leaf) >= 1:
            return int(np.shape(leaf)[0])
    return None


def _forcing_is_batched(forcing_seq: Any, batch_size: int | None, n_steps: int) -> bool:
    """Detect whether forcing_seq has shape (B, n_steps, ...) vs shared (n_steps, ...)."""
    if forcing_seq is None or batch_size is None:
        return False
    for leaf in jax.tree_util.tree_leaves(forcing_seq):
        if _is_array_like(leaf):
            shape = np.shape(leaf)
            if len(shape) >= 2 and int(shape[0]) == batch_size and int(shape[1]) == n_steps:
                return True
            return False
    return False


def make_sharded_rollout(
    step_fn: Callable,
    mesh: Mesh,
    mode: str = "row",
    *,
    block_size: int = 10,
    checkpoint: bool = True,
    halo_width: int = 0,
    use_shard_map: bool = False,
) -> Callable:
    """Wrap a WRF-JAX step function into a sharded, differentiable rollout.

    Supports both GSPMD NamedSharding (default, exact 1-vs-N parity and full
    compatibility with jax.value_and_grad(..., allow_int=True)) and explicit
    jax.shard_map with wrf_jax.core.halo_exchange.{exchange_halos, crop_halo}
    when use_shard_map=True or halo_width > 0.

    Returns:
        sharded_rollout(init_state, params=None, forcing_seq=None, n_steps=1,
                        block_size=None, checkpoint=None) -> (final_state, trajectory)
    """
    _validate_mode(mode)
    step_adapter = _make_step_adapter(step_fn)
    default_block_size = int(block_size)
    default_checkpoint = bool(checkpoint)
    halo_w = int(halo_width)
    if halo_w < 0:
        raise ValueError(f"halo_width must be non-negative, got {halo_w}.")
    use_smap = bool(use_shard_map) or (halo_w > 0)
    _, _, has_row, row_shards = _mesh_axis_sizes(mesh)

    def sharded_rollout(
        init_state: StateT,
        params: Any = None,
        forcing_seq: Any = None,
        n_steps: int = 1,
        block_size: int | None = None,
        checkpoint: bool | None = None,
    ) -> tuple[StateT, StateT]:
        eff_steps = int(n_steps)
        eff_block = default_block_size if block_size is None else int(block_size)
        eff_ckpt = default_checkpoint if checkpoint is None else bool(checkpoint)

        if use_smap:
            return _run_shard_map_rollout(
                init_state=init_state,
                params=params,
                forcing_seq=forcing_seq,
                n_steps=eff_steps,
                block_size=eff_block,
                checkpoint=eff_ckpt,
            )

        spec_tree = make_state_specs(init_state, mesh, mode=mode, strict=False)
        constrained_init = _constrain_sharding_tree(init_state, mesh, spec_tree)
        is_wrf_direct = bool(getattr(step_fn, "_wrf_direct_step", False))

        if mode == "row":
            if is_wrf_direct:
                from wrf_jax.differentiable.rollout import differentiable_rollout

                final_state, trajectory = differentiable_rollout(
                    step_fn,
                    constrained_init,
                    params,
                    forcing_seq,
                    n_steps=eff_steps,
                    block_size=eff_block,
                    checkpoint=eff_ckpt,
                )
            else:
                final_state, trajectory = _scan_rollout(
                    step_adapter,
                    constrained_init,
                    params,
                    forcing_seq,
                    eff_steps,
                    eff_block,
                    eff_ckpt,
                )
            final_state = _constrain_sharding_tree(final_state, mesh, spec_tree)
            return final_state, trajectory

        # mode == "batch_row": vmap single-member rollout across leading batch axis 0
        batch_size = _infer_batch_size(constrained_init)
        batched_forcing = _forcing_is_batched(forcing_seq, batch_size, eff_steps)
        forcing_in_axis = 0 if batched_forcing else None

        def _member_rollout(member_state: Any, member_forcing: Any) -> tuple[Any, Any]:
            if is_wrf_direct:
                from wrf_jax.differentiable.rollout import differentiable_rollout

                return differentiable_rollout(
                    step_fn,
                    member_state,
                    params,
                    member_forcing,
                    n_steps=eff_steps,
                    block_size=eff_block,
                    checkpoint=eff_ckpt,
                )
            return _scan_rollout(
                step_adapter,
                member_state,
                params,
                member_forcing,
                eff_steps,
                eff_block,
                eff_ckpt,
            )

        final_state, trajectory = jax.vmap(
            _member_rollout, in_axes=(0, forcing_in_axis)
        )(constrained_init, forcing_seq)
        final_state = _constrain_sharding_tree(final_state, mesh, spec_tree)
        return final_state, trajectory

    def _run_shard_map_rollout(
        init_state: StateT,
        params: Any,
        forcing_seq: Any,
        n_steps: int,
        block_size: int,
        checkpoint: bool,
    ) -> tuple[StateT, StateT]:
        smap = _get_shard_map()
        work_state, pad_meta = pad_state_for_mesh(init_state, mesh, mode=mode)
        spec_tree = make_state_specs(work_state, mesh, mode=mode, strict=False)
        leaves_spec, state_treedef = jax.tree_util.tree_flatten(spec_tree)

        # Determine which leaves are sharded along "row" for halo exchange.
        row_axes: list[int | None] = []
        for leaf, pspec in zip(
            jax.tree_util.tree_leaves(work_state), leaves_spec, strict=True
        ):
            if pspec is not None and "row" in tuple(pspec):
                row_axes.append(tuple(pspec).index("row"))
            else:
                row_axes.append(None)
        row_axes_tuple = tuple(row_axes)
        do_halo = halo_w > 0 and has_row and row_shards > 1 and any(
            ax is not None for ax in row_axes_tuple
        )

        if do_halo:
            from wrf_jax.core.halo_exchange import crop_halo, exchange_halos
        else:
            crop_halo = None
            exchange_halos = None

        # Build trajectory output PartitionSpecs (prepended None for time axis in row
        # mode, or inserted None at axis 1 for (B, n_steps, ...) in batch_row mode).
        def _traj_spec(pspec: PartitionSpec | None) -> PartitionSpec | None:
            if pspec is None:
                return None
            parts = list(pspec)
            if mode == "row":
                return _trim_partition_spec([None] + parts)
            # batch_row: vmap output has shape (B, n_steps, ...)
            if not parts:
                return PartitionSpec()
            return _trim_partition_spec([parts[0], None] + parts[1:])

        traj_spec_tree = jax.tree_util.tree_map(_traj_spec, spec_tree)

        param_spec_tree = jax.tree_util.tree_map(
            lambda x: PartitionSpec() if _is_array_like(x) else None, params
        )
        batch_size = _infer_batch_size(work_state) if mode == "batch_row" else None
        batched_forcing = (
            _forcing_is_batched(forcing_seq, batch_size, n_steps)
            if mode == "batch_row"
            else False
        )
        has_batch, batch_shards, _, _ = _mesh_axis_sizes(mesh)
        if forcing_seq is None:
            forcing_spec_tree = None
        elif batched_forcing and has_batch and batch_shards > 1:
            forcing_spec_tree = jax.tree_util.tree_map(
                lambda x: PartitionSpec("batch") if _is_array_like(x) else None,
                forcing_seq,
            )
        else:
            forcing_spec_tree = jax.tree_util.tree_map(
                lambda x: PartitionSpec() if _is_array_like(x) else None,
                forcing_seq,
            )

        def _halo_step_row(local_st: Any, local_prm: Any, local_frc: Any) -> Any:
            if not do_halo:
                return step_adapter(local_st, local_prm, local_frc)
            local_leaves = jax.tree_util.tree_leaves(local_st)
            halod_leaves = exchange_halos(
                tuple(local_leaves),
                axes=row_axes_tuple,
                width=halo_w,
                axis_name="row",
                shard_count=row_shards,
                periodic=False,
            )
            halod_st = jax.tree_util.tree_unflatten(state_treedef, halod_leaves)
            out_halod = step_adapter(halod_st, local_prm, local_frc)
            out_leaves = jax.tree_util.tree_leaves(out_halod)
            cropped = [
                crop_halo(leaf, axis=ax, width=halo_w) if ax is not None else leaf
                for leaf, ax in zip(out_leaves, row_axes_tuple, strict=True)
            ]
            return jax.tree_util.tree_unflatten(state_treedef, cropped)

        def _local_rollout_body(local_state: Any, local_params: Any, local_forcing: Any) -> tuple[Any, Any]:
            if mode == "row":
                return _scan_rollout(
                    _halo_step_row,
                    local_state,
                    local_params,
                    local_forcing,
                    n_steps,
                    block_size,
                    checkpoint,
                )

            # mode == "batch_row": run halo exchange on the local (B_local, ...) batch
            # along row_axes_tuple, then vmap single-member step_adapter across axis 0.
            def _batch_step(batch_st: Any, batch_prm: Any, batch_frc: Any) -> Any:
                if do_halo:
                    batch_leaves = jax.tree_util.tree_leaves(batch_st)
                    halod_leaves = exchange_halos(
                        tuple(batch_leaves),
                        axes=row_axes_tuple,
                        width=halo_w,
                        axis_name="row",
                        shard_count=row_shards,
                        periodic=False,
                    )
                    work_batch = jax.tree_util.tree_unflatten(state_treedef, halod_leaves)
                else:
                    work_batch = batch_st

                frc_axis = 0 if batched_forcing else None
                out_batch = jax.vmap(
                    lambda s_m, f_m: step_adapter(s_m, batch_prm, f_m),
                    in_axes=(0, frc_axis),
                )(work_batch, batch_frc)

                if do_halo:
                    out_leaves = jax.tree_util.tree_leaves(out_batch)
                    cropped = [
                        crop_halo(leaf, axis=ax, width=halo_w) if ax is not None else leaf
                        for leaf, ax in zip(out_leaves, row_axes_tuple, strict=True)
                    ]
                    return jax.tree_util.tree_unflatten(state_treedef, cropped)
                return out_batch

            # For batch_row scan, time is axis 0 of forcing_t; transpose (B, T, ...) -> (T, B, ...)
            scan_forcing = local_forcing
            if batched_forcing and local_forcing is not None:
                scan_forcing = jax.tree_util.tree_map(
                    lambda x: jnp.swapaxes(x, 0, 1) if _is_array_like(x) else x,
                    local_forcing,
                )
            fin_b, traj_tb = _scan_rollout(
                _batch_step,
                local_state,
                local_params,
                scan_forcing,
                n_steps,
                block_size,
                checkpoint,
            )
            # Transpose trajectory back from (T, B_local, ...) -> (B_local, T, ...)
            traj_bt = jax.tree_util.tree_map(
                lambda x: jnp.swapaxes(x, 0, 1) if _is_array_like(x) else x,
                traj_tb,
            )
            return fin_b, traj_bt

        mapped = smap(
            _local_rollout_body,
            mesh=mesh,
            in_specs=(spec_tree, param_spec_tree, forcing_spec_tree),
            out_specs=(spec_tree, traj_spec_tree),
            **_shard_map_check_kwargs(smap),
        )
        final_padded, traj_padded = mapped(work_state, params, forcing_seq)
        final_state = unpad_state(final_padded, pad_meta)
        trajectory = unpad_state(traj_padded, pad_meta)
        return final_state, trajectory

    return sharded_rollout


def _pmean_inexact_tree(tree: Any, axis_name: str) -> Any:
    """Apply jax.lax.pmean to floating/complex leaves, preserving int/float0 leaves."""

    def _sync(leaf: Any) -> Any:
        if not _is_array_like(leaf):
            return leaf
        if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.inexact):
            return jax.lax.pmean(leaf, axis_name=axis_name)
        return leaf

    return jax.tree_util.tree_map(_sync, tree)


def make_sharded_value_and_grad(
    loss_fn: Callable,
    mesh: Mesh,
    mode: str = "batch_row",
    *,
    argnums: int | tuple[int, ...] = 0,
    has_aux: bool = False,
    allow_int: bool = True,
    use_shard_map: bool | None = None,
    jit_gspmd: bool = True,
) -> Callable:
    """Build a multi-GPU value_and_grad wrapper for differentiable DA / training.

    Expects loss_fn(params, state_batch, *extra_args) -> scalar_loss (or
    (scalar_loss, aux) when has_aux=True).

    - On data-parallel meshes (mode='batch_row' with row_shards == 1 and
      batch_shards > 1, or when use_shard_map=True): runs jax.value_and_grad
      inside jax.shard_map and synchronizes loss and gradients across the
      'batch' axis with jax.lax.pmean.
    - On hybrid ('batch', 'row') meshes with row_shards > 1 (e.g. (4, 2)) or
      1D ('row',) meshes: uses GSPMD NamedSharding constraints around
      jax.value_and_grad so stencils and reductions remain exact across devices.
    """
    _validate_mode(mode)
    has_batch, batch_shards, _, row_shards = _mesh_axis_sizes(mesh)
    vg_fn = jax.value_and_grad(
        loss_fn, argnums=argnums, has_aux=has_aux, allow_int=allow_int
    )

    should_use_smap = (
        bool(use_shard_map)
        if use_shard_map is not None
        else (mode == "batch_row" and has_batch and batch_shards > 1 and row_shards == 1)
    )

    if should_use_smap:
        smap = _get_shard_map()

        def sharded_vg_smap(params: Any, state_batch: Any, *extra_args: Any) -> Any:
            state_spec = make_state_specs(state_batch, mesh, mode=mode, strict=False)
            param_spec = jax.tree_util.tree_map(
                lambda x: PartitionSpec() if _is_array_like(x) else None, params
            )
            batch_size = _infer_batch_size(state_batch)
            extra_specs = tuple(
                jax.tree_util.tree_map(
                    lambda x: (
                        PartitionSpec("batch")
                        if (
                            _is_array_like(x)
                            and np.ndim(x) >= 1
                            and batch_size is not None
                            and int(np.shape(x)[0]) == batch_size
                            and batch_size % batch_shards == 0
                        )
                        else (PartitionSpec() if _is_array_like(x) else None)
                    ),
                    arg,
                )
                for arg in extra_args
            )

            def _local_vg(local_params: Any, local_state: Any, *local_extras: Any) -> Any:
                val, grads = vg_fn(local_params, local_state, *local_extras)
                if has_aux:
                    loss_val, aux = val
                    loss_val = _pmean_inexact_tree(loss_val, "batch")
                    grads = _pmean_inexact_tree(grads, "batch")
                    return (loss_val, aux), grads
                loss_val = _pmean_inexact_tree(val, "batch")
                grads = _pmean_inexact_tree(grads, "batch")
                return loss_val, grads

            grad_out_spec = (
                param_spec
                if argnums == 0
                else jax.eval_shape(
                    lambda p, s, *e: vg_fn(p, s, *e)[1],
                    params,
                    state_batch,
                    *extra_args,
                )
            )
            if argnums != 0:
                grad_out_spec = jax.tree_util.tree_map(
                    lambda x: PartitionSpec() if _is_array_like(x) else None,
                    grad_out_spec,
                )

            if has_aux:
                aux_shape = jax.eval_shape(
                    lambda p, s, *e: loss_fn(p, s, *e)[1],
                    params,
                    state_batch,
                    *extra_args,
                )
                aux_spec = jax.tree_util.tree_map(
                    lambda x: PartitionSpec() if _is_array_like(x) else None,
                    aux_shape,
                )
                out_specs = ((PartitionSpec(), aux_spec), grad_out_spec)
            else:
                out_specs = (PartitionSpec(), grad_out_spec)

            mapped = smap(
                _local_vg,
                mesh=mesh,
                in_specs=(param_spec, state_spec, *extra_specs),
                out_specs=out_specs,
                **_shard_map_check_kwargs(smap),
            )
            return mapped(params, state_batch, *extra_args)

        return sharded_vg_smap

    def sharded_vg_gspmd(params: Any, state_batch: Any, *extra_args: Any) -> Any:
        state_spec = make_state_specs(state_batch, mesh, mode=mode, strict=False)
        param_spec = jax.tree_util.tree_map(
            lambda x: PartitionSpec() if _is_array_like(x) else None, params
        )

        def _step_raw(p: Any, s: Any, *extras: Any) -> Any:
            p_c = _constrain_sharding_tree(p, mesh, param_spec)
            s_c = _constrain_sharding_tree(s, mesh, state_spec)
            return vg_fn(p_c, s_c, *extras)

        _step = jax.jit(_step_raw) if jit_gspmd else _step_raw
        return _step(params, state_batch, *extra_args)

    return sharded_vg_gspmd


__all__ = [
    "PaddingMetadata",
    "create_mesh",
    "init_distributed_if_needed",
    "make_sharded_rollout",
    "make_sharded_value_and_grad",
    "make_state_specs",
    "pad_state_for_mesh",
    "shard_assembly",
    "shard_state",
    "unpad_state",
]
