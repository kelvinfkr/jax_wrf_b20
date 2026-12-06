"""Differentiable WRF-JAX rollout, smooth-AD primitives, and neural physics residual."""

from __future__ import annotations

from wrf_jax.differentiable.rollout import (
    differentiable_rollout,
    init_state_from_assembly,
    make_differentiable_step,
)
from wrf_jax.differentiable.smooth_physics import (
    NeuralPhysicsResidual,
    annealed_sigmoid,
    get_smooth_temperature,
    is_smooth_physics_enabled,
    smooth_abs,
    smooth_clip,
    smooth_physics_context,
    smooth_physics_enabled,
    smooth_pos,
    smooth_where,
    straight_through_where,
)

__all__ = [
    "NeuralPhysicsResidual",
    "annealed_sigmoid",
    "differentiable_rollout",
    "get_smooth_temperature",
    "init_state_from_assembly",
    "is_smooth_physics_enabled",
    "make_differentiable_step",
    "smooth_abs",
    "smooth_clip",
    "smooth_physics_context",
    "smooth_physics_enabled",
    "smooth_pos",
    "smooth_where",
    "straight_through_where",
]
