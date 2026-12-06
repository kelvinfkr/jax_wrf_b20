#!/usr/bin/env python3
"""WRF-ARW multi-GPU scaling on a deterministic synthetic atmospheric input.

Calls ``init_distributed_if_needed()`` BEFORE ``jax.devices()`` so 2-node 16-GPU QZ
jobs (``MASTER_ADDR``, ``MASTER_PORT``, ``WORLD_SIZE``, ``RANK``) initialize cleanly.
Shards both ``assembly.fields`` (``shard_assembly``) and ``init_state`` onto the
mesh, benchmarks ``forward`` and ``value_and_grad``, measures strong/weak scaling and
rematerialization memory regimes, and emits ``results/multigpu_scaling.{json,csv}``.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any

# Initialize distributed runtime BEFORE importing/querying jax.devices() when WORLD_SIZE > 1.
import jax
import jax.numpy as jnp
from jax.experimental import multihost_utils
import numpy as np

from wrf_jax.distributed.sharding import (
    create_mesh,
    init_distributed_if_needed,
    shard_assembly,
    shard_state,
)


def _max_across_hosts(value: Any) -> np.ndarray:
    local = np.asarray(value)
    if jax.process_count() == 1:
        return local
    return np.asarray(multihost_utils.process_allgather(local)).max(axis=0)


def _peak_mem_gb(devices: np.ndarray) -> float | None:
    local_peaks = []
    for device in devices.flat:
        if device.platform == "gpu" and device.process_index == jax.process_index():
            stats = device.memory_stats() or {}
            if "peak_bytes_in_use" in stats:
                local_peaks.append(stats["peak_bytes_in_use"])
    peak_bytes = int(_max_across_hosts(max(local_peaks, default=0)))
    return round(peak_bytes / (1024 ** 3), 4) if peak_bytes else None


def _detect_gpu_model(override: str | None) -> str:
    if override:
        return override
    dev = jax.devices()[0]
    kind = str(getattr(dev, "device_kind", str(dev)))
    upper = kind.upper()
    if "H200" in upper:
        return "H200-141G"
    if "L40S" in upper:
        return "L40S"
    if "4090" in upper:
        return "RTX-4090-48G"
    if jax.default_backend() == "cpu":
        return "CPU"
    return kind


def _run_benchmark_point(
    *,
    nx: int,
    ny: int,
    nz: int,
    dt: float,
    dx: float,
    n_steps: int,
    block_size: int,
    remat: bool,
    gpu_count: int,
    mesh_mode: str,
    scaling_mode: str,
    reference_grid_shape: tuple[int, int, int],
    reference_batch_size: int,
    gpu_model: str,
    nodes: int,
    physics_mode: str,
    run_grad: bool,
    n_repeats: int,
    cases_dir: Path,
) -> list[dict[str, Any]]:
    from wrf_jax.data.wrf_case_builder import build_case_from_era5, build_synthetic_era5_dataset
    from wrf_jax.differentiable.rollout import (
        differentiable_rollout,
        init_state_from_assembly,
        make_differentiable_step,
    )
    # Runtime module constants initialize the backend. Load them after all ranks connect.
    from wrf_jax.runtime import assemble_runtime

    row_shards = min(gpu_count, 2) if mesh_mode == "batch_row" else gpu_count
    batch_sz = reference_batch_size
    if mesh_mode == "batch_row":
        batch_shards = gpu_count // row_shards
        mesh_shape = (batch_shards, row_shards)
        if scaling_mode == "weak":
            batch_sz *= batch_shards
    else:
        mesh_shape = (row_shards,)
    if ny % row_shards or (mesh_mode == "batch_row" and batch_sz % batch_shards):
        raise ValueError(f"grid {(nx, ny, nz)} and batch {batch_sz} do not divide mesh {mesh_shape}")

    print(f"[multigpu_scaling] {scaling_mode} mesh={mesh_shape} grid={(nx, ny, nz)} batch={batch_sz}", flush=True)
    # Keep grid spacing and the input protocol fixed while extending a weak-scaling domain.
    half_latitude = max(5.0, ny * dx / 220_000.0 + 1.0)
    if half_latitude >= 45.0:
        raise ValueError("Synthetic domain extends too far in latitude; decrease --weak-ny or --dx")
    ds = build_synthetic_era5_dataset(
        start_time="2024-05-06T18:00:00",
        end_time="2024-05-07T00:00:00",
        lat_bounds=(37.0 - half_latitude, 37.0 + half_latitude),
        lon_bounds=(256.0, 268.0),
        n_lat=max(12, min(ny, 32)),
        n_lon=max(12, min(nx, 32)),
    )
    name = f"scale_{nx}x{ny}x{nz}_g{gpu_count}_{mesh_mode}_{scaling_mode}"
    case_path = cases_dir / f"rank{jax.process_index()}" / name
    case_dir = build_case_from_era5(
        ds,
        out_dir=str(case_path),
        nx=nx,
        # WRF stores a staggered/edge row after the mass grid. Size the
        # stored row dimension to split evenly without modifying the physics.
        ny=ny - 1,
        nz=nz,
        dx=dx,
        dt=dt,
        physics_mode=physics_mode,
    )
    assembly_raw = assemble_runtime(case_dir)
    init_raw = init_state_from_assembly(assembly_raw)

    mesh = create_mesh(num_devices=gpu_count, mesh_shape=mesh_shape)
    device_kinds = sorted({device.device_kind for device in mesh.devices.flat})
    assembly_sh = shard_assembly(assembly_raw, mesh, mode=mesh_mode)
    step_fn = make_differentiable_step(assembly_sh, smooth_physics=True)
    if mesh_mode == "batch_row":
        init_raw = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(jnp.asarray(x), (batch_sz,) + np.shape(x)),
            init_raw,
        )
    sh_state = shard_state(init_raw, mesh, mode=mesh_mode)
    temperature = sh_state.as_dict()["t_2"]
    partitions = temperature.sharding.devices_indices_map(temperature.shape)
    if len({repr(index) for index in partitions.values()}) != gpu_count:
        raise RuntimeError(f"The prognostic temperature does not partition across all {gpu_count} devices")

    def _single_rollout(state: Any, checkpoint: bool) -> Any:
        final, _ = differentiable_rollout(
            step_fn,
            state,
            None,
            None,
            n_steps=n_steps,
            block_size=block_size,
            checkpoint=checkpoint,
        )
        return final

    run_rollout = jax.vmap(_single_rollout, in_axes=(0, None)) if mesh_mode == "batch_row" else _single_rollout
    common = {
        "scaling_mode": scaling_mode,
        "gpu_model": gpu_model,
        "device_kind": device_kinds,
        "nodes": int(nodes),
        "backend": jax.default_backend(),
        "jax_version": jax.__version__,
        "source_commit": os.environ.get("MESODIFF_BENCHMARK_REVISION"),
        "job_name": os.environ.get("MESODIFF_JOB_NAME"),
        "physics_mode": physics_mode,
        "mesh_mode": mesh_mode,
        "topology": mesh_mode,
        "mesh_shape": list(mesh_shape),
        "gpu_count": int(gpu_count),
        "n_steps": int(n_steps),
        "block_size": int(block_size),
        "dt_s": dt,
        "dx_m": dx,
        "batch_size": int(batch_sz),
        "grid_shape": [nx, ny - 1, nz],
        "padded_temperature_shape": list(temperature.shape),
        "reference_grid_shape": list(reference_grid_shape),
        "reference_batch_size": reference_batch_size,
        "cells_per_step": temperature.size,
    }

    def _loss_wrt_state(state: Any) -> jax.Array:
        fields = run_rollout(state, remat).as_dict()
        return jnp.mean(fields["t_2"] ** 2) + 0.1 * jnp.mean(fields["u_2"] ** 2)

    def _measure(mode: str, fn: Any, checkpoint: bool) -> dict[str, Any]:
        print(f"[multigpu_scaling] warming {mode}", flush=True)
        if nodes > 1:
            multihost_utils.sync_global_devices(f"{name}-{mode}-warmup")
        t0 = perf_counter()
        warm = jax.block_until_ready(fn(sh_state))
        warmup_s = float(_max_across_hosts(perf_counter() - t0))
        del warm
        print(f"[multigpu_scaling] {mode} warmup {warmup_s:.2f} s", flush=True)

        local_times = []
        for repeat in range(n_repeats):
            if nodes > 1:
                multihost_utils.sync_global_devices(f"{name}-{mode}-{repeat}")
            t0 = perf_counter()
            out = jax.block_until_ready(fn(sh_state))
            local_times.append((perf_counter() - t0) * 1000.0)
        times = _max_across_hosts(local_times)
        wall_ms = float(np.mean(times))
        peak_gb = _peak_mem_gb(mesh.devices)

        # Check each addressable shard without copying a full multi-host array.
        all_finite = all(
            np.isfinite(np.asarray(shard.data)).all()
            for arr in jax.tree_util.tree_leaves(out)
            if arr.dtype.kind in "fc"
            for shard in arr.addressable_shards
        )
        if bool(_max_across_hosts(not all_finite)):
            raise FloatingPointError(f"Nonfinite {mode} output for {name}")
        value = out[0] if mode == "value_and_grad" else jnp.mean(out.as_dict()["t_2"] ** 2)
        scalar_check = float(np.asarray(value.addressable_shards[0].data))
        sim_tp = (n_steps * dt * batch_sz) / (wall_ms * 1.0e-3)
        print(f"[multigpu_scaling] {mode} {wall_ms:.2f} ms/rollout, finite", flush=True)
        return {
            **common,
            "mode": mode,
            "remat": checkpoint,
            "warmup_s": round(warmup_s, 4),
            "step_ms_mean": round(wall_ms / n_steps, 4),
            "step_ms_std": round(float(np.std(times)) / n_steps, 4),
            "rollout_ms_mean": round(wall_ms, 4),
            "rollout_ms_samples": times.round(4).tolist(),
            "sim_sec_per_wall_sec": round(sim_tp, 4),
            "throughput_sim_per_wall": round(sim_tp, 4),
            "cell_steps_per_wall_sec": round(common["cells_per_step"] * n_steps / (wall_ms * 1.0e-3), 4),
            "peak_mem_gb": peak_gb,
            "peak_vram_gb_per_gpu": peak_gb,
            "output_check": scalar_check,
            "finite": True,
        }

    lowering_context = nullcontext()
    if (
        device_kinds == ["NVIDIA L40S"]
        and hasattr(jax.sharding, "AbstractDevice")
        and hasattr(jax.sharding, "use_abstract_mesh")
    ):
        # The JAX 0.11 Triton registry recognizes L40. Both GPUs use SM89.
        target = jax.sharding.AbstractDevice("NVIDIA L40", None, "gpu")
        lowering_context = jax.sharding.use_abstract_mesh(mesh.abstract_mesh.update(abstract_device=target))
        common["compiler_target"] = "NVIDIA L40 (SM89)"
    with lowering_context:
        results = [_measure("forward", lambda state: run_rollout(state, False), False)]
        if run_grad:
            results.append(_measure("value_and_grad", jax.value_and_grad(_loss_wrt_state, allow_int=True), remat))
    return results


def _benchmark_family(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["scaling_mode"], row["backend"], row["gpu_model"], tuple(row["device_kind"]), row["jax_version"],
        row["source_commit"],
        row["mesh_mode"], row["mode"], row["remat"], row["physics_mode"],
        row["n_steps"], row["block_size"], row["dt_s"], row["dx_m"],
        tuple(row["reference_grid_shape"]), row["reference_batch_size"],
    )


def _recompute_derived_metrics(
    runs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Derive scaling against a matching, measured one-device reference."""
    refs = {_benchmark_family(r): r for r in runs if r["gpu_count"] == 1}
    memory: dict[tuple[Any, ...], dict[str, Any]] = {}
    table1: dict[str, Any] = {}
    for row in runs:
        family = _benchmark_family(row)
        ref = refs.get(family)
        speedup = None
        if ref is not None and row["scaling_mode"] in {"strong", "weak"}:
            expected_cells = ref["cells_per_step"] * (row["gpu_count"] if row["scaling_mode"] == "weak" else 1)
            if row["cells_per_step"] != expected_cells:
                raise ValueError(f"Unexpected work per device for row {row}")
            speedup = row["cell_steps_per_wall_sec"] / ref["cell_steps_per_wall_sec"]
        row["speedup"] = row["speedup_vs_1gpu"] = None if speedup is None else round(speedup, 4)
        row["parallel_efficiency"] = None if speedup is None else round(speedup / row["gpu_count"], 4)
        if row["scaling_mode"] == "memory_regime" and row["mode"] == "value_and_grad":
            # These are allocator high-water marks, valid for comparison only
            # when each horizon and checkpoint setting has its own process.
            key = (row["gpu_model"], row["gpu_count"], row["n_steps"], tuple(row["grid_shape"]))
            target = memory.setdefault(key, {
                "hardware": row["gpu_model"], "gpu_count": row["gpu_count"],
                "horizon_or_cells": row["n_steps"], "n_steps": row["n_steps"],
                "grid_shape": row["grid_shape"],
            })
            column = "remat_sharded_gb" if row["remat"] else "uncheckpointed_gb"
            target[column] = row["peak_mem_gb"]
        if row["scaling_mode"] != "strong" or row["mesh_mode"] != "row":
            continue
        key = f"mesodiff_{row['gpu_count']}gpu_{row['gpu_model']}_{row['mode']}"
        if row["backend"] == "cpu":
            key = f"cpu_{row['mode']}"
        elif row["gpu_count"] not in {1, 8, 16}:
            continue
        table1[key] = {
            col: row[col] for col in ("step_ms_mean", "throughput_sim_per_wall", "cell_steps_per_wall_sec",
                                      "speedup_vs_1gpu", "parallel_efficiency", "peak_mem_gb", "grid_shape", "nodes")
        }
    return runs, list(memory.values()), table1


def _read_rows(path: Path) -> list[dict[str, Any]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != 2:
        raise ValueError(f"{path} is not a measured scaling report with schema 2")
    return doc["runs"]


def _write_report(args: argparse.Namespace, runs: list[dict[str, Any]]) -> None:
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in runs:
        key = (_benchmark_family(r), r["gpu_count"])
        if key in unique:
            raise ValueError(f"Duplicate benchmark point for {key}")
        unique[key] = r
    runs_final, memory_regimes, table1 = _recompute_derived_metrics(
        sorted(unique.values(), key=lambda row: (
            row["scaling_mode"], row["gpu_model"], row["mesh_mode"], row["gpu_count"], row["mode"], row["n_steps"],
        ))
    )
    hardware = sorted({r["gpu_model"] for r in runs_final})
    payload = {
        "schema_version": 2,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "brand": "MesoDiff",
        "hardware": hardware[0] if len(hardware) == 1 else hardware,
        "physics_mode": sorted({r["physics_mode"] for r in runs_final}),
        "input": "deterministic synthetic ERA5-format initial and boundary conditions",
        "methodology": {
            "timing": "Synchronized warmup followed by independent blocked repeats; slowest rank per repeat.",
            "strong_scaling": "Fixed grid, member count, time step and number of steps.",
            "weak_scaling": "Fixed padded temperature cells per device, time step and number of steps. The WRF row array includes one edge row.",
            "efficiency": "Padded cell-step throughput relative to a measured one-device baseline divided by device count.",
            "memory_scope": "Maximum cumulative JAX allocator high-water mark across GPUs through the measured phase, in GiB.",
        },
        "runs": runs_final,
        "memory_regimes": memory_regimes,
        "extended_data_table1": table1,
    }
    out_csv = Path(args.out_csv)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_fields = [
        "scaling_mode", "gpu_model", "nodes", "backend", "physics_mode", "mesh_mode", "gpu_count",
        "mode", "remat", "n_steps", "grid_shape", "padded_temperature_shape", "batch_size", "cells_per_step", "warmup_s",
        "step_ms_mean", "step_ms_std", "rollout_ms_mean", "rollout_ms_samples", "sim_sec_per_wall_sec",
        "throughput_sim_per_wall", "cell_steps_per_wall_sec", "speedup", "speedup_vs_1gpu", "parallel_efficiency",
        "peak_mem_gb", "peak_vram_gb_per_gpu", "finite",
    ]
    with tempfile.NamedTemporaryFile(dir=out_csv.parent, mode="w", newline="", encoding="utf-8", delete=False) as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in csv_fields} for r in runs_final)
        temp_csv = fh.name
    with tempfile.NamedTemporaryFile(dir=out_json.parent, mode="w", encoding="utf-8", delete=False) as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")
        temp_json = fh.name
    os.replace(temp_csv, out_csv)
    os.replace(temp_json, out_json)
    print(f"[multigpu_scaling] Wrote {len(runs_final)} runs to {out_json} and {out_csv}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real WRF-ARW multi-GPU & multi-node scaling benchmark")
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--ny", type=int, default=64, help="Strong-scaling rows, including the WRF edge row")
    parser.add_argument("--weak-ny", type=int, default=16, help="Reference weak-scaling rows, including the WRF edge row")
    parser.add_argument("--nz", type=int, default=24)
    parser.add_argument("--dx", type=float, default=15000.0)
    parser.add_argument("--dt", type=float, default=60.0)
    parser.add_argument("--n-steps", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--n-repeats", type=int, default=2)
    parser.add_argument("--gpu-counts", default="1,2,4,8")
    parser.add_argument("--mesh-modes", default="row")
    parser.add_argument("--batch-size", type=int, default=16, help="Reference member count for batch_row")
    parser.add_argument("--scaling-modes", default="strong,weak")
    parser.add_argument("--memory-horizons", default="8,16,32,64")
    parser.add_argument("--skip-memory-regimes", action="store_true")
    parser.add_argument("--skip-grad", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--physics-mode", choices=("dynamics_only", "conus"), default="dynamics_only")
    parser.add_argument("--gpu-model", default=None)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--cases-dir", default="/tmp/wrf_jax_cases/scaling")
    parser.add_argument("--out-json", default="results/multigpu_scaling.json")
    parser.add_argument("--out-csv", default="results/multigpu_scaling.csv")
    parser.add_argument("--merge-existing", action="store_true")
    parser.add_argument("--combine-json", nargs="+", type=Path, help="Combine measured reports on the CPU")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.combine_json:
        _write_report(args, [row for path in args.combine_json for row in _read_rows(path)])
        return

    dist_info = init_distributed_if_needed()
    devices = jax.devices()
    actual_nodes = jax.process_count()
    if args.require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected CUDA devices, found {devices!r}")
    if args.nodes != actual_nodes:
        raise RuntimeError(f"Expected {args.nodes} JAX processes, found {actual_nodes}: {dist_info}")
    print(f"[multigpu_scaling] JAX {jax.__version__} backend {jax.default_backend()}, "
          f"{len(devices)} global / {jax.local_device_count()} local devices across {actual_nodes} nodes", flush=True)

    gpu_counts = [int(x) for x in args.gpu_counts.split(",")]
    if any(g < 1 or g > len(devices) or g & (g - 1) for g in gpu_counts):
        raise ValueError(f"Requested powers-of-two device counts {gpu_counts} exceed physical availability {len(devices)}")
    if actual_nodes > 1 and any(g != len(devices) for g in gpu_counts):
        raise ValueError("Distributed runs must use all devices so every process participates")
    mesh_modes = args.mesh_modes.split(",")
    scaling_modes = args.scaling_modes.split(",")
    if set(mesh_modes) - {"row", "batch_row"} or set(scaling_modes) - {"strong", "weak"}:
        raise ValueError("Expected mesh modes row,batch_row and scaling modes strong,weak")
    if min(args.n_repeats, args.n_steps, args.block_size, args.batch_size) < 1:
        raise ValueError("Number of steps, repeats, ensemble members and block size must be positive")

    rank0 = jax.process_index() == 0
    gpu_model = _detect_gpu_model(args.gpu_model)
    cases_dir = Path(args.cases_dir)
    new_runs: list[dict[str, Any]] = []
    path = Path(args.out_json)
    previous = _read_rows(path) if rank0 and args.merge_existing and path.exists() else []
    def write_checkpoint() -> None:
        if rank0:
            current = {(_benchmark_family(row), row["gpu_count"]): row for row in previous + new_runs}
            _write_report(args, list(current.values()))

    for scaling in scaling_modes:
        for mesh in mesh_modes:
            for count in gpu_counts:
                ny = args.ny
                base_ny = ny
                if scaling == "weak":
                    base_ny = args.weak_ny
                    ny = base_ny * (count if mesh == "row" else min(count, 2))
                rows = _run_benchmark_point(
                    nx=args.nx, ny=ny, nz=args.nz, dt=args.dt, dx=args.dx,
                    n_steps=args.n_steps, block_size=args.block_size, remat=True,
                    gpu_count=count, mesh_mode=mesh, scaling_mode=scaling,
                    reference_grid_shape=(args.nx, base_ny - 1, args.nz),
                    reference_batch_size=args.batch_size if mesh == "batch_row" else 1,
                    gpu_model=gpu_model, nodes=actual_nodes, physics_mode=args.physics_mode,
                    run_grad=not args.skip_grad, n_repeats=args.n_repeats, cases_dir=cases_dir,
                )
                new_runs.extend(rows)
                write_checkpoint()

    if not args.skip_memory_regimes and jax.default_backend() == "gpu":
        print("[multigpu_scaling] The optional memory sweep uses cumulative allocator peaks.", flush=True)
        for horizon in (int(x) for x in args.memory_horizons.split(",")):
            for checkpoint in (True, False):
                rows = _run_benchmark_point(
                    nx=args.nx, ny=args.ny, nz=args.nz, dt=args.dt, dx=args.dx, n_steps=horizon,
                    block_size=min(args.block_size, horizon), remat=checkpoint, gpu_count=gpu_counts[0],
                    mesh_mode="row", scaling_mode="memory_regime",
                    reference_grid_shape=(args.nx, args.ny - 1, args.nz), reference_batch_size=1,
                    gpu_model=gpu_model, nodes=actual_nodes, physics_mode=args.physics_mode,
                    run_grad=True, n_repeats=1, cases_dir=cases_dir,
                )
                new_runs.extend(r for r in rows if r["mode"] == "value_and_grad")
                write_checkpoint()
    if actual_nodes > 1:
        multihost_utils.sync_global_devices("benchmark-reports-written")


if __name__ == "__main__":
    main()
