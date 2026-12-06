"""Recompute observation impact from a benchmark_real_cases completed_forecasts bundle."""

from __future__ import annotations

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import benchmark_real_cases as benchmark


def observation_impact(forward, step, h_op, bg, control, basis, radars, n_assim, n_forecast, lr):
    """Evaluate the same gradient by taking derivatives in each active control direction."""
    model_state = benchmark.ModelState
    initial, initial_tangent = jax.linearize(lambda z: benchmark._control_state(bg, z, basis).arrays, control)
    init = model_state(bg.array_names, initial, bg.time)
    final, tape = benchmark._rollout(forward, init, n_assim + n_forecast, tape=True)
    print(f"Held-out trajectory ready, {len(tape)} steps", flush=True)

    @jax.jit
    def advance(state, tangent):
        def value(arrays):
            return step(model_state(state.array_names, arrays, state.time)).arrays

        _, propagated = jax.jvp(value, (state.arrays,), (tangent,))
        return propagated

    @jax.jit
    def final_loss_tangent(tangent):
        def value(arrays):
            return benchmark._radar_loss(h_op(model_state(final.array_names, arrays, final.time)), radars[2])

        _, derivative = jax.jvp(value, (final.arrays,), (tangent,))
        return derivative

    active = np.argwhere(np.any(np.asarray(basis) != 0, axis=1))
    direction = np.zeros_like(np.asarray(control))
    zero = jnp.zeros_like(control)
    for i, (x, y) in enumerate(active, start=1):
        tangent = initial_tangent(zero.at[x, y].set(1))
        for state in tape:
            tangent = advance(state, tangent)
        value = float(final_loss_tangent(tangent))
        if not np.isfinite(value):
            raise FloatingPointError(f"Non-finite held-out tangent for rainwater index {(x, y)}")
        direction[x, y] = value
        if i == 1 or i % 25 == 0 or i == len(active):
            print(f"Computed held-out sensitivity for {i}/{len(active)} control cells", flush=True)

    tangent = initial_tangent(jnp.asarray(direction))
    impacts = []
    for analysis in (0, n_assim):
        if analysis:
            for state in tape[:analysis]:
                tangent = advance(state, tangent)
        state = tape[analysis]
        _, observation_tangent = jax.jvp(
            lambda arrays: h_op(model_state(state.array_names, arrays, state.time)), (state.arrays,), (tangent,)
        )
        radar = radars[len(impacts)]
        scale = 0.5 * lr / (benchmark.RADAR_ERROR_DBZ ** 2 * max(int(radar.mask.sum()), 1))
        impacts.append(jnp.where(radar.mask, scale * observation_tangent, jnp.nan))
    return direction, impacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=benchmark.CASES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--background-control", action="store_true",
                        help="Evaluate impact at the common initial rainwater control")
    parser.add_argument("--per-kernel-trajectory", action="store_true",
                        help="Recompute impact trajectory with the per-kernel WRF step")
    args = parser.parse_args()

    if args.checkpoint.resolve() == args.out_dir.resolve():
        parser.error("Use a separate output directory to preserve the forecast checkpoint")
    case = benchmark.CASES[args.case]
    stem = f"real_case_da_{args.case}"
    report_bytes = (args.checkpoint / f"{stem}.json").read_bytes()
    report = json.loads(report_bytes)
    if report["case"] != args.case or report["impact_status"] != "pending" or report["completed_seeds"] < 1:
        raise ValueError("Expected a matching completed_forecasts bundle with pending impact")
    if report["run_class"] not in {"smoke", "observed"}:
        raise ValueError("Unknown checkpoint input class")
    if report.get("adjoint_fragment_size"):
        raise ValueError("Use a checkpoint produced by the per-kernel derivative")
    mode = report.get("assimilation_integrator_execution", report["integrator_execution"])
    if args.per_kernel_trajectory:
        mode = "per_kernel"
    if mode not in {"per_kernel", "compiled_forward", "compiled_step"}:
        raise ValueError(f"Unknown integrator execution mode {mode}")

    forecast_path = args.checkpoint / f"{stem}.npz"
    with np.load(forecast_path, allow_pickle=False) as archive:
        maps = dict(archive)
    with np.load(args.checkpoint / f"ke_spectra_{args.case}.npz", allow_pickle=False) as archive:
        spectra = dict(archive)

    data_dir = args.data_root / case.subdir
    offline = report["run_class"] == "smoke"
    start = benchmark._time(report["assimilation_valid_times_utc"][0])
    n_assim, n_forecast, dt = report["assimilation_steps"], report["forecast_steps"], report["dt_s"]
    nominal = [benchmark._time(case.first_scan) + timedelta(minutes=m) for m in (0, 5, 15)]
    if not offline and benchmark._observed_times(case, data_dir, nominal, dt) != (start, n_assim, n_forecast):
        raise ValueError("Radar volume times differ from the checkpoint")
    cut = start + timedelta(seconds=n_assim * dt)
    verify = cut + timedelta(seconds=n_forecast * dt)
    if benchmark._iso(cut) != report["forecast_start_utc"] or benchmark._iso(verify) != report["forecast_valid_utc"]:
        raise ValueError("The checkpoint model clock is inconsistent")

    source, era5 = benchmark._background_ds(case, data_dir, start, offline)
    if era5 != report["initial_conditions"]:
        raise ValueError("ERA5 provenance differs from the checkpoint")
    nx, ny, nz = report["grid_shape"]
    directory = benchmark.build_case_from_era5(
        source, args.cases_dir / args.case, nx=nx, ny=ny, nz=nz,
        dx=report["dx_km"] * 1000, dt=dt, physics_mode=report["physics_mode"],
    )
    assembly = benchmark.assemble_runtime(directory)
    state = benchmark.init_state_from_assembly(assembly)
    static = benchmark.extract_static_fields(assembly)
    nx_array, _, ny_array, _ = state.as_dict()["moist"].shape
    lat, lon = benchmark.extract_lat_lon_2d(static, nx=nx_array, ny=ny_array)
    np.testing.assert_array_equal(lat, maps["lat_2d"])
    np.testing.assert_array_equal(lon, maps["lon_2d"])
    interior = np.zeros((nx_array, ny_array), dtype=bool)
    interior[5:nx - 5, 5:ny - 5] = True
    basis = benchmark._rain_basis(state, static, interior)
    radars = [benchmark._radar_scan(case, data_dir, stamp, lat, lon, interior, offline=offline)
              for stamp in nominal]
    if [radar.provenance for radar in radars[:2]] != report["radar_assimilated"]:
        raise ValueError("Assimilated radar provenance differs from the checkpoint")
    if radars[2].provenance != report["radar_held_out"]:
        raise ValueError("Held-out radar provenance differs from the checkpoint")
    for i, radar in enumerate(radars):
        sampled = benchmark.export_spatial_2d(jnp.where(radar.mask, radar.dbz, jnp.nan))
        np.testing.assert_array_equal(sampled, maps[f"obs_dbz_{i}"])

    seed = report["methods"]["unrolled_var"]["cycles"][0]["seed"]
    perturbation = np.random.default_rng(seed).uniform(0.75, 1.25)
    rain = state.as_dict()["moist"][..., 3]
    bg = benchmark._replace_rain(state, rain + benchmark.RAIN_SCALE * perturbation * basis)
    saved_control = maps["analysis_rain_control"].T
    if saved_control.shape != radars[0].dbz.shape or not np.isfinite(saved_control).all():
        raise ValueError("Invalid fitted control in the checkpoint")
    control = jnp.zeros_like(saved_control) if args.background_control else jnp.asarray(saved_control)

    step = benchmark.make_differentiable_step(assembly, smooth_physics=True)
    forward = step if mode == "per_kernel" else jax.jit(step)
    reference = "background" if args.background_control else "fitted"
    print(f"[{args.case}] Replaying seed {seed} impact using forward-mode AD at the {reference} control", flush=True)
    direction, influences = observation_impact(
        forward, step,
        lambda s: benchmark.observe_composite_reflectivity_dbz(s, static), bg, control, basis,
        radars, n_assim, n_forecast, report["optimizer_lr"],
    )
    if not np.isfinite(np.asarray(direction)).all():
        raise FloatingPointError("Non-finite held-out adjoint")
    maps["adjoint_initial_rain_control"] = benchmark.export_spatial_2d(direction)
    for i, influence in enumerate(influences):
        impact_map = benchmark.export_spatial_2d(influence)
        np.testing.assert_array_equal(np.isfinite(impact_map), np.isfinite(maps[f"obs_dbz_{i}"]))
        maps[f"obs_impact_dbz_{i}"] = impact_map

    report["impact_status"] = "complete"
    report["impact_resume"] = {
        "seed": seed,
        "reference": reference,
        "integrator_execution": mode,
        "gradient_mode": "forward_autodiff_basis",
        "source_commit": os.environ.get("MESODIFF_SOURCE_SHA"),
        "driver_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "checkpoint_report_sha256": sha256(report_bytes).hexdigest(),
        "checkpoint_forecast_maps_sha256": sha256(forecast_path.read_bytes()).hexdigest(),
    }
    benchmark._write_case(args.out_dir, report, maps, spectra)
    print(f"[{args.case}] Recovered observation impact written to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
