"""Multi-GPU jax.sharding and distributed rollout utilities for WRF-JAX."""

from __future__ import annotations

from wrf_jax.distributed.sharding import (
    PaddingMetadata,
    create_mesh,
    init_distributed_if_needed,
    make_sharded_rollout,
    make_sharded_value_and_grad,
    make_state_specs,
    pad_state_for_mesh,
    shard_assembly,
    shard_state,
    unpad_state,
)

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
