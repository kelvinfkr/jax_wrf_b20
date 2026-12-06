"""Exact power-of-two rescaling of tangent-linear and adjoint steps.

A tangent-linear step ``dx -> M'(x) dx`` and an adjoint step ``g -> M'(x)^T g`` are
linear in their direction, so for any ``s > 0``

    M'(x) dx = s * M'(x) (dx / s).

With ``s`` a power of two, dividing and multiplying by ``s`` only changes the binary
exponent of every float and is exact (barring underflow). The result is bit-for-bit
the unscaled one whenever the unscaled one is finite.

Why it is needed. Inside one model step the tangent passes through derivatives that
are very large but finite, for example the size-distribution slope of Thompson
microphysics, ``(n / q) ** (1/3)``, at grid cells where the mass ``q`` sits near its
floor. In float32 (largest value about 3.4e38) a large incoming tangent times such a
derivative overflows to ``inf``, and ``inf - inf`` or ``0 * inf`` later turns it into
``NaN``. The overflow is a property of the direction's scale, not of the derivative:
the same step with the direction scaled down by 1e-6 is finite (see
``scripts/verification/stage_tangent_probe.py``). Rescaling every step's direction to
a fixed, modest size removes the dependence on scale.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp

#: Exponent of the largest absolute entry of the rescaled direction: entries are at
#: most ``2**TARGET_EXPONENT``. Small enough that the largest in-step amplification
#: measured on the conus suite (about 1e9 from a unit direction) stays far below the
#: float32 limit; large enough that float32 underflow (2**-126) is far below any
#: entry that matters.
TARGET_EXPONENT = -20


def enabled() -> bool:
    """Rescaling is on unless ``WRF_JAX_TLAD_RESCALE=0`` (kept for ablation)."""
    return os.environ.get("WRF_JAX_TLAD_RESCALE", "1").strip().lower() not in {"0", "false", "no", "off"}


def _float_leaves(tree):
    return [x for x in jax.tree_util.tree_leaves(tree)
            if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) and x.size > 0]


def direction_exponent(tree, target: int = TARGET_EXPONENT) -> jax.Array:
    """Integer ``k`` such that ``tree * 2**-k`` has largest absolute entry in
    ``(2**(target-1), 2**target]``. ``k = 0`` for an all-zero or non-finite tree."""
    leaves = _float_leaves(tree)
    if not leaves:
        return jnp.zeros((), jnp.int32)
    amax = jnp.max(jnp.stack([jnp.max(jnp.abs(x)).astype(jnp.float32) for x in leaves]))
    ok = jnp.isfinite(amax) & (amax > 0)
    # frexp gives amax = m * 2**e with 0.5 <= m < 1, so amax <= 2**e exactly.
    _, e = jnp.frexp(jnp.where(ok, amax, jnp.float32(1.0)))
    return jnp.where(ok, e.astype(jnp.int32) - target, 0).astype(jnp.int32)


def _ldexp_tree(tree, k):
    return jax.tree_util.tree_map(
        lambda x: jnp.ldexp(x, k.astype(jnp.int32)).astype(x.dtype)
        if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
        tree,
    )


def rescaled(linear_map, direction, *args):
    """Apply ``linear_map(*args, direction)`` to a power-of-two rescaled direction and
    undo the scaling on the result. Exact; ``linear_map`` must be linear in ``direction``."""
    k = direction_exponent(direction)
    out = linear_map(*args, _ldexp_tree(direction, -k))
    return _ldexp_tree(out, k)


def rescale_tangent(tangent):
    """Wrap ``tangent(state, dx)`` so each call is rescaled (if enabled)."""
    if not enabled():
        return tangent

    def wrapped(state, dx):
        return rescaled(tangent, dx, state)

    return wrapped


def rescale_adjoint(adjoint):
    """Wrap ``adjoint(state, g)`` so each call is rescaled (if enabled)."""
    if not enabled():
        return adjoint

    def wrapped(state, g):
        return rescaled(adjoint, g, state)

    return wrapped
