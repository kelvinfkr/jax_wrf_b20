"""End-to-end differentiable Data Assimilation (Phase 2 / M3) for WRF-JAX.

Exports:
- F10: Differentiable observation operators (``observe_state_on_pressure_levels``,
  ``observe_radar_reflectivity_dbz``, ``observe_composite_reflectivity_dbz``).
- F12: Neural Nudging / Observer PDE (``NeuralObserverPDE``, ``StaticNudgingBaseline``,
  ``make_nudging_fn``, ``compute_mask_gate``, ``extract_da_features``).
- F13: Amortized Direct Inference & Unrolled Variational DA
  (``DirectInferenceDA``, ``UnrolledVariationalDA``).
- F14: End-to-end training & evaluation pipeline (``train_observer_pde``,
  ``train_direct_inference``, ``train_unrolled_variational``, ``run_da_experiment``,
  ``train_and_evaluate_da``).
"""

from __future__ import annotations

import jax as _jax

if not hasattr(_jax.core, "get_opaque_trace_state"):
    try:
        import jax.extend.core as _jax_extend_core

        if hasattr(_jax_extend_core, "get_opaque_trace_state"):
            _jax.core.get_opaque_trace_state = _jax_extend_core.get_opaque_trace_state  # type: ignore[attr-defined]
    except Exception:
        pass

from wrf_jax.da.direct_inference import (
    DirectInferenceDA,
    UnrolledVariationalDA,
)
from wrf_jax.da.obs_operators import (
    observe_composite_reflectivity_dbz,
    observe_radar_reflectivity_dbz,
    observe_state_on_pressure_levels,
)
from wrf_jax.da.observer_pde import (
    NeuralObserverPDE,
    StaticNudgingBaseline,
    compute_mask_gate,
    extract_da_features,
    make_nudging_fn,
)
from wrf_jax.da.oi import OptimalInterpolationBaseline
from wrf_jax.da.train_da import (
    compute_state_rmse,
    evaluate_oi_baseline,
    evaluate_static_nudging_baseline,
    evaluate_unassimilated_baseline,
    run_da_experiment,
    train_and_evaluate_da,
    train_direct_inference,
    train_observer_pde,
    train_unrolled_variational,
)

__all__ = [
    "DirectInferenceDA",
    "NeuralObserverPDE",
    "OptimalInterpolationBaseline",
    "StaticNudgingBaseline",
    "UnrolledVariationalDA",
    "compute_mask_gate",
    "compute_state_rmse",
    "evaluate_oi_baseline",
    "evaluate_static_nudging_baseline",
    "evaluate_unassimilated_baseline",
    "extract_da_features",
    "make_nudging_fn",
    "observe_composite_reflectivity_dbz",
    "observe_radar_reflectivity_dbz",
    "observe_state_on_pressure_levels",
    "run_da_experiment",
    "train_and_evaluate_da",
    "train_direct_inference",
    "train_observer_pde",
    "train_unrolled_variational",
]
