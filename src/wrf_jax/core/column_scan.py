"""Execute the same pointwise vertical recurrence on CPU and CUDA."""

from __future__ import annotations

from contextlib import contextmanager
import os
from functools import partial
from typing import Any, Callable

import jax
from jax import lax
import jax.numpy as jnp


def _ordinary(body, initial, inputs, parameter, *, reverse=False):
    return lax.scan(
        lambda carry, xs: body(carry, xs, parameter), initial, inputs, reverse=reverse
    )


def _result_shapes(body, initial, inputs, parameter):
    layer = tuple(jax.ShapeDtypeStruct(x.shape[1:], x.dtype) for x in inputs)
    return jax.eval_shape(body, initial, layer, parameter)


def _column_kernel(body, initial, inputs, parameter, *, interpret=False, reverse=False):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt
    from wrf_jax.core.real_arithmetic import register_column_lowerings

    register_column_lowerings()

    block = 128
    leaves = jax.tree.leaves(initial)
    shape = leaves[0].shape
    levels, columns = inputs[0].shape[0], leaves[0].size
    width = shape[-1] if shape else 1
    rows = columns // width
    # Keep the model's row/level/inner-column layout across the custom call.
    # Flattening all columns behind the level axis forces whole-field copies.
    flat_inputs = tuple(
        x if x.ndim == 1 else jnp.swapaxes(x.reshape(levels, rows, width), 0, 1) for x in inputs
    )

    def kernel(initial_refs, input_refs, parameter_ref, last_refs, values_refs):
        indices = pl.program_id(0) * block + jnp.arange(block)
        mask = indices < columns
        row, inner = indices // width, indices % width
        carry = jax.tree.map(lambda ref: plt.load(ref.at[indices], mask=mask, other=0), initial_refs)
        value_parameter = jax.tree.map(lambda ref: ref[()] if ref.ndim == 0 else ref, parameter_ref)

        def layer(iteration, previous):
            k = levels - 1 - iteration if reverse else iteration
            xs = tuple(
                ref[k] if ref.ndim == 1 else plt.load(ref.at[row, k, inner], mask=mask, other=0)
                for ref in input_refs
            )
            current, value = body(previous, xs, value_parameter)
            jax.tree.map(lambda ref, x: plt.store(ref.at[row, k, inner], x, mask=mask), values_refs, value)
            return current

        last = lax.fori_loop(0, levels, layer, carry)
        jax.tree.map(lambda ref, x: plt.store(ref.at[indices], x, mask=mask), last_refs, last)

    last_shape = jax.tree.map(lambda x: jax.ShapeDtypeStruct((columns,), x.dtype), initial)
    _, history = _result_shapes(body, initial, inputs, parameter)
    history_shape = jax.tree.map(lambda x: jax.ShapeDtypeStruct((rows, levels, width), x.dtype), history)
    last, values = pl.pallas_call(
        kernel,
        out_shape=(last_shape, history_shape),
        grid=((columns + block - 1) // block,),
        interpret=interpret,
        compiler_params=plt.CompilerParams(num_warps=4),
    )(jax.tree.map(lambda x: x.reshape(-1), initial), flat_inputs, parameter)
    return (
        jax.tree.map(lambda x: x.reshape(shape), last),
        jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1).reshape((levels, *shape)), values),
    )


@partial(jax.custom_jvp, nondiff_argnums=(0, 4))
def _dispatch(body, initial, inputs, parameter, reverse):
    return lax.platform_dependent(
        initial,
        inputs,
        parameter,
        cuda=partial(_column_kernel, body, reverse=reverse),
        default=partial(_ordinary, body, reverse=reverse),
    )


@_dispatch.defjvp
def _dispatch_jvp(body, reverse, primals, tangents):
    # Differentiate the shared recurrence, not a separate scientific formula. The primal
    # comes from the same plain lax.scan evaluation as the tangent: calling the Pallas
    # kernel here as well made reverse mode pathologically slow on GPU (MYJ PBL adjoint
    # step > 40 min vs 0.04 s; results/adjoint_bisect_a100) and blocked forward-over-
    # reverse. Forward-only programs still use the kernel.
    return jax.jvp(partial(_ordinary, body, reverse=reverse), primals, tangents)


# ---------------------------------------------------------------------------------------------
# Derivatives of column scans inside the column kernel.
#
# By default a column scan is differentiated as an ordinary lax.scan (see _dispatch_jvp): on a
# GPU every level of every scan then becomes its own sequence of kernel launches, and the
# vertical recurrences of the dynamics, PBL, cumulus, microphysics and radiation are the bulk of
# a tangent-linear or adjoint step. Inside an operator that is only ever a tangent-linear map
# (``derivative_kernels("tangent")``) or only ever an adjoint (``"adjoint"``) the derivative can
# instead run in the same one-kernel-per-scan form as the forward model:
#
# * tangent: the body becomes ``jvp(body)``, carrying (state, tangent) through the levels;
# * adjoint: the forward kernel also stores each level's incoming carry, and the cotangent is
#   pulled back level by level, in the opposite order, by a second column scan whose body is
#   ``vjp(body)`` at the stored carry.
#
# Both are the derivative of the same body, so they agree with the lax.scan derivative up to
# floating-point reassociation (tested in interpret mode on CPU). The modes are only consulted at
# trace time. A tangent-mode program must not be transposed and an adjoint-mode program must not
# be differentiated again; the default mode keeps forward-over-reverse available.

_KERNEL_MODE = ["off"]
_INTERPRET = [False]  # tests: run the kernel path through the Pallas interpreter on CPU


@contextmanager
def derivative_kernels(mode: str):
    """Trace column-scan derivatives as column kernels: ``"tangent"``, ``"adjoint"`` or ``"off"``."""
    if mode not in ("tangent", "adjoint", "off"):
        raise ValueError(f"unknown derivative kernel mode {mode!r}")
    previous = _KERNEL_MODE[0]
    _KERNEL_MODE[0] = mode
    try:
        yield
    finally:
        _KERNEL_MODE[0] = previous


# Whether pure tangent-linear and adjoint operators (the benchmark's per-step operators and the
# rescaled 4D-Var windows) trace their column scans as column kernels. Environment override:
# WRF_JAX_COLUMN_DERIVATIVE_KERNELS=0/1.
COLUMN_DERIVATIVE_KERNELS_DEFAULT = False


def column_derivative_kernels_enabled() -> bool:
    value = os.environ.get("WRF_JAX_COLUMN_DERIVATIVE_KERNELS")
    if value is None:
        return COLUMN_DERIVATIVE_KERNELS_DEFAULT
    return value.strip().lower() in {"1", "true", "yes", "on"}


def operator_kernels(mode: str):
    """``derivative_kernels(mode)`` if column derivative kernels are enabled, else ``"off"``.

    For operators that are only ever a tangent-linear map (``"tangent"``) or only ever an adjoint
    (``"adjoint"``): never for a program that is transposed or differentiated again.
    """
    return derivative_kernels(mode if column_derivative_kernels_enabled() else "off")


def _floating(x) -> bool:
    return jnp.issubdtype(jnp.result_type(x), jnp.floating)


def _platform_scan(body, initial, inputs, parameter, *, reverse):
    """Column kernel on CUDA (or in the Pallas interpreter for tests), ordinary scan elsewhere."""
    if _INTERPRET[0]:
        return _column_kernel(body, initial, inputs, parameter, interpret=True, reverse=reverse)
    return lax.platform_dependent(
        initial,
        inputs,
        parameter,
        cuda=partial(_column_kernel, body, reverse=reverse),
        default=partial(_ordinary, body, reverse=reverse),
    )


def _zero_tangent(x):
    x = jnp.asarray(x)
    return jnp.zeros(x.shape, jax.dtypes.float0) if not _floating(x) else jnp.zeros_like(x)


# ---------------------------------------------------------------- tangent


@partial(jax.custom_jvp, nondiff_argnums=(0, 4))
def _dispatch_tangent(body, initial, inputs, parameter, reverse):
    return _platform_scan(body, initial, inputs, parameter, reverse=reverse)


@_dispatch_tangent.defjvp
def _dispatch_tangent_jvp(body, reverse, primals, tangents):
    initial, inputs, parameter = primals
    t_initial, t_inputs, t_parameter = tangents
    carry_leaves, carry_tree = jax.tree.flatten(initial)
    t_carry_leaves = jax.tree.leaves(t_initial)
    carry_float = [_floating(x) for x in carry_leaves]
    input_float = [_floating(x) for x in inputs]
    n_inputs = len(inputs)

    def tangent_body(carry_pair, layer, parameter_values):
        carry, t_carry = carry_pair
        xs, t_xs = layer[:n_inputs], layer[n_inputs:]
        it = iter(t_carry)
        t_carry_full = jax.tree.unflatten(
            carry_tree, [next(it) if f else _zero_tangent(x)
                         for x, f in zip(jax.tree.leaves(carry), carry_float)])
        it = iter(t_xs)
        t_xs_full = tuple(next(it) if f else _zero_tangent(x) for x, f in zip(xs, input_float))
        (current, value), (t_current, t_value) = jax.jvp(
            lambda c, x: body(c, x, parameter_values), (carry, tuple(xs)), (t_carry_full, t_xs_full))
        t_current = tuple(t for t, x in zip(jax.tree.leaves(t_current), jax.tree.leaves(current))
                          if _floating(x))
        t_value = tuple(t for t, x in zip(jax.tree.leaves(t_value), jax.tree.leaves(value)) if _floating(x))
        return (current, t_current), (value, t_value)

    t_carry0 = tuple(t for t, f in zip(t_carry_leaves, carry_float) if f)
    t_inputs0 = tuple(t for t, f in zip(t_inputs, input_float) if f)
    (current, t_current), (history, t_history) = _platform_scan(
        tangent_body, (initial, t_carry0), (*inputs, *t_inputs0), parameter, reverse=reverse)
    it = iter(t_current)
    t_current_full = jax.tree.unflatten(
        carry_tree, [next(it) if f else _zero_tangent(x) for x, f in zip(carry_leaves, carry_float)])
    history_leaves, history_tree = jax.tree.flatten(history)
    it = iter(t_history)
    t_history_full = jax.tree.unflatten(
        history_tree, [next(it) if _floating(x) else _zero_tangent(x) for x in history_leaves])
    return (current, history), (t_current_full, t_history_full)


# ---------------------------------------------------------------- adjoint


@partial(jax.custom_vjp, nondiff_argnums=(0, 4))
def _dispatch_adjoint(body, initial, inputs, parameter, reverse):
    return _platform_scan(body, initial, inputs, parameter, reverse=reverse)


def _dispatch_adjoint_fwd(body, initial, inputs, parameter, reverse):
    def recording_body(carry, layer, parameter_values):
        current, value = body(carry, layer, parameter_values)
        return current, (value, carry)

    current, (history, carries) = _platform_scan(recording_body, initial, inputs, parameter, reverse=reverse)
    return (current, history), (carries, inputs, parameter)


def _dispatch_adjoint_bwd(body, reverse, residuals, cotangents):
    carries, inputs, parameter = residuals
    ct_current, ct_history = cotangents
    carry_leaves, carry_tree = jax.tree.flatten(carries)  # (levels, *columns) per carry leaf
    carry_float = [_floating(x) for x in carry_leaves]
    column_shape = carry_leaves[0].shape[1:]
    levels = carry_leaves[0].shape[0]
    input_float = [_floating(x) for x in inputs]
    per_level = [jnp.ndim(x) == 1 for x in inputs]
    # Per-level scalars are broadcast to columns so that their cotangent stays column-local; the
    # column sum is taken outside the kernel.
    inputs_columns = tuple(jnp.broadcast_to(x.reshape((levels,) + (1,) * len(column_shape)),
                                            (levels, *column_shape)) if pl_ else x
                           for x, pl_ in zip(inputs, per_level))
    history_probe = jax.eval_shape(
        lambda c, x: body(c, x, parameter)[1],
        jax.tree.unflatten(carry_tree, [jax.ShapeDtypeStruct(x.shape[1:], x.dtype) for x in carry_leaves]),
        tuple(jax.ShapeDtypeStruct(x.shape[1:], x.dtype) for x in inputs_columns))
    history_float = [_floating(x) for x in jax.tree.leaves(history_probe)]
    history_tree = jax.tree.structure(history_probe)
    ct_history_float = tuple(c for c, f in zip(jax.tree.leaves(ct_history), history_float) if f)
    ct_current_float = tuple(c for c, f in zip(jax.tree.leaves(ct_current), carry_float) if f)
    n_carry, n_inputs = len(carry_leaves), len(inputs)

    def cotangent_body(ct_carry, layer, parameter_values):
        carry_in = layer[:n_carry]
        xs = layer[n_carry:n_carry + n_inputs]
        ct_value = layer[n_carry + n_inputs:]

        def forward(carry_f, xs_f):
            it = iter(carry_f)
            carry = jax.tree.unflatten(carry_tree, [next(it) if f else x for x, f in zip(carry_in, carry_float)])
            it = iter(xs_f)
            xs_full = tuple(next(it) if f else x for x, f in zip(xs, input_float))
            current, value = body(carry, xs_full, parameter_values)
            current_f = tuple(x for x, f in zip(jax.tree.leaves(current), carry_float) if f)
            value_f = tuple(x for x, f in zip(jax.tree.leaves(value), history_float) if f)
            return current_f, value_f

        carry_f = tuple(x for x, f in zip(carry_in, carry_float) if f)
        xs_f = tuple(x for x, f in zip(xs, input_float) if f)
        _, pullback = jax.vjp(forward, carry_f, xs_f)
        ct_carry_in, ct_xs = pullback((tuple(ct_carry), tuple(ct_value)))
        return tuple(ct_carry_in), tuple(ct_xs)

    ct_initial_f, ct_inputs_f = _platform_scan(
        cotangent_body, ct_current_float, (*carry_leaves, *inputs_columns, *ct_history_float), parameter,
        reverse=not reverse)
    it = iter(ct_initial_f)
    ct_initial = jax.tree.unflatten(
        carry_tree, [next(it) if f else jnp.zeros(x.shape[1:], jax.dtypes.float0)
                     for x, f in zip(carry_leaves, carry_float)])
    it = iter(ct_inputs_f)
    ct_inputs = []
    for x, f, pl_ in zip(inputs, input_float, per_level):
        if not f:
            ct_inputs.append(jnp.zeros(jnp.shape(x), jax.dtypes.float0))
            continue
        c = next(it)
        ct_inputs.append(c.reshape(levels, -1).sum(axis=1).astype(x.dtype) if pl_ else c)
    ct_parameter = jax.tree.map(_zero_tangent, parameter)
    del history_tree
    return ct_initial, tuple(ct_inputs), ct_parameter


_dispatch_adjoint.defvjp(_dispatch_adjoint_fwd, _dispatch_adjoint_bwd)


def _parameter_is_constant(parameter) -> bool:
    return not any(isinstance(x, jax.core.Tracer) and _floating(x) for x in jax.tree.leaves(parameter))


def scan_columns(
    body: Callable,
    initial: Any,
    inputs: tuple[Any, ...],
    parameter: Any = None,
    *,
    reverse: bool = False,
) -> tuple[Any, Any]:
    """Scan levels of independent columns with optional read-only parameters.

    ``body(carry, layer_inputs, parameter)`` must have column-local numerical
    outputs: no cross-column arithmetic, stencils, or captured dynamic arrays.
    A tile-wide predicate may skip fully inactive work only if every column's
    result is independent of the other columns present in that tile. Parameter
    leaves may be scalars or one-dimensional lookup tables, indexed explicitly
    in the body; the tables must never be mutated.
    Carry keeps the structure, shapes and dtypes of ``initial``. Per-level
    output may have a different PyTree structure. All carry and output leaves
    share a column shape but may mix floating, integer and boolean dtypes.
    Inputs have shape ``(levels, *column_shape)`` or ``(levels,)`` for a
    per-level scalar shared by columns. CUDA keeps the recurrence
    inside one kernel; other devices and derivatives use the same body in scan.
    With reverse=True, visit levels from top to bottom while storing each
    history value at its input level, matching lax.scan(reverse=True).
    """
    # Under disable_jit, tracing a Pallas fori_loop unrolls every layer before
    # compiling the kernel. Debug the ordinary shared recurrence instead.
    from wrf_jax.core.elementwise import _PURE

    if jax.config.jax_disable_jit or _PURE[0]:  # pure_elementwise(): same recurrence, plain JAX
        return _ordinary(body, initial, inputs, parameter, reverse=reverse)
    initial = jax.tree.map(jnp.asarray, initial)
    leaves = jax.tree.leaves(initial)
    if not leaves or any(x.shape != leaves[0].shape for x in leaves):
        raise ValueError("column scan requires nonempty carry with matching leaf shapes")
    representative = leaves[0]
    inputs = tuple(jnp.asarray(value) for value in inputs)
    if not inputs:
        raise ValueError("column scan requires nonempty inputs")
    if any(
        x.ndim == 0 or x.shape[0] != inputs[0].shape[0] or x.shape[1:] not in ((), representative.shape)
        for x in inputs
    ):
        raise ValueError("column scan input layers must match the initial carry")
    if parameter is not None:
        parameter = jax.tree.map(jnp.asarray, parameter)
        if any(value.ndim > 1 for value in jax.tree.leaves(parameter)):
            raise ValueError("column scan parameters must be scalar or one-dimensional tables")
    if not representative.size or inputs[0].shape[0] == 0:
        return _ordinary(body, initial, inputs, parameter, reverse=reverse)
    current, history = _result_shapes(body, initial, inputs, parameter)
    if jax.tree.structure(current) != jax.tree.structure(initial):
        raise ValueError("column scan carry structure must remain unchanged")
    for before, after in zip(leaves, jax.tree.leaves(current), strict=True):
        if after.shape != before.shape or after.dtype != before.dtype:
            raise ValueError("column scan carry shape and dtype must remain unchanged")
    if any(x.shape != representative.shape for x in jax.tree.leaves(history)):
        raise ValueError("column scan history leaves must match the column shape")
    supported = (jnp.bool_, jnp.int32, jnp.uint32, jnp.int64, jnp.uint64, jnp.float32, jnp.float64)
    if any(x.dtype not in supported for x in (*inputs, *leaves, *jax.tree.leaves(history))):
        return _ordinary(body, initial, inputs, parameter, reverse=reverse)
    mode = _KERNEL_MODE[0]
    if mode == "tangent" and _parameter_is_constant(parameter):
        return _dispatch_tangent(body, initial, inputs, parameter, reverse)
    if mode == "adjoint" and _parameter_is_constant(parameter):
        return _dispatch_adjoint(body, initial, inputs, parameter, reverse)
    return _dispatch(body, initial, inputs, parameter, reverse)


def scan_vmapped_columns(body, initial, inputs, parameter=None):
    """Pack independent outer-vmap columns into the shared column scan.

    The body has the same contract as scan_columns. Mapped parameters use
    ordinary scan, since a batch of lookup tables is not a shared lookup table.
    This wrapper is useful inside existing scalar-column physics functions.
    """
    from jax.custom_batching import custom_vmap

    @custom_vmap
    def compute(initial, inputs, parameters):
        return scan_columns(body, initial, inputs, parameters)

    @compute.def_vmap
    def batch(size, mapped, initial, inputs, parameters):
        initial_mapped, inputs_mapped, parameters_mapped = mapped
        if any(jax.tree.leaves(parameters_mapped)):
            axes = jax.tree.map(lambda flag: 0 if flag else None, mapped)
            result = jax.vmap(partial(_ordinary, body), in_axes=axes)(
                initial, inputs, parameters,
            )
        else:
            def broadcast(value, is_mapped):
                return value if is_mapped else jnp.broadcast_to(value, (size, *value.shape))

            initial = jax.tree.map(broadcast, initial, initial_mapped)
            inputs = tuple(
                jnp.swapaxes(broadcast(value, flag), 0, 1)
                for value, flag in zip(inputs, inputs_mapped, strict=True)
            )
            current, history = scan_columns(body, initial, inputs, parameters)
            result = current, jax.tree.map(lambda value: jnp.swapaxes(value, 0, 1), history)
        return result, jax.tree.map(lambda _: True, result)

    @jax.custom_jvp
    def differentiable(initial, inputs, parameters):
        return compute(initial, inputs, parameters)

    @differentiable.defjvp
    def derivative(primals, tangents):
        primal = differentiable(*primals)
        _, tangent = jax.jvp(partial(_ordinary, body), primals, tangents)
        return primal, tangent

    initial = jax.tree.map(jnp.asarray, initial)
    inputs = tuple(jnp.asarray(value) for value in inputs)
    parameter = jax.tree.map(jnp.asarray, parameter)
    return differentiable(initial, inputs, parameter)
