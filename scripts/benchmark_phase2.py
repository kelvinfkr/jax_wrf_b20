#!/usr/bin/env python3
"""Colab A100 Phase 2 (M3) End-to-End Differentiable DA Benchmark Script (F14).

Evaluates 5 configurations on the real 2024-05-06 Great Plains convective case
(ARCO-ERA5 / WeatherBench2 ERA5 + optional HRRR REFC composite reflectivity,
or deterministic synthetic data with ``--offline``):
  1. Unassimilated free forecast
  2. Static Nudging / OI baseline (constant gain)
  3. NeuralObserverPDE (F12, continuous-time FDDA nudging PDE)
  4. DirectInferenceDA (F13, one-shot amortized neural analysis)
  5. UnrolledVariationalDA (F13, K-step unrolled learned variational DA)

Outputs structured JSON and Markdown benchmark reports to ``docs/benchmarks/``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import jax

from wrf_jax.da.train_da import run_da_experiment
from wrf_jax.data.hrrr_nexrad import (
    build_synthetic_obs_dataset,
    fetch_hrrr_refc,
    fetch_weatherbench2_era5,
)


def _device_summary() -> dict[str, Any]:
    """Collect JAX device and memory statistics."""
    devs = jax.devices()
    dev = devs[0]
    info: dict[str, Any] = {
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "device_count": len(devs),
        "device_kind": getattr(dev, "device_kind", str(dev)),
    }
    try:
        mem = dev.memory_stats()
        if mem:
            info["bytes_limit_gb"] = round(mem.get("bytes_limit", 0) / (1024**3), 3)
            info["peak_bytes_in_use_gb"] = round(mem.get("peak_bytes_in_use", 0) / (1024**3), 3)
    except Exception:
        pass
    return info


def _load_era5_and_hrrr(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    """Fetch ERA5 (or synthetic) atmospheric dataset and optional HRRR REFC obs."""
    lat_bounds = (args.lat_min, args.lat_max)
    lon_bounds = (args.lon_min, args.lon_max)
    data_sources: dict[str, Any] = {
        "offline": bool(args.offline),
        "start_time": args.start_time,
        "end_time": args.end_time,
        "lat_bounds": list(lat_bounds),
        "lon_bounds": list(lon_bounds),
    }

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.offline:
        from wrf_jax.data.wrf_case_builder import build_synthetic_era5_dataset

        era5_ds = build_synthetic_era5_dataset(
            start_time=args.start_time,
            end_time=args.end_time,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
        )
        hrrr_ds = build_synthetic_obs_dataset(
            time=args.start_time,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
        )
        data_sources["era5_source"] = "synthetic_era5"
        data_sources["hrrr_source"] = "synthetic_hrrr_obs"
        data_sources["hrrr_vars"] = list(hrrr_ds.data_vars)
        return era5_ds, data_sources

    era5_cache = str(cache_dir / "gp_20240506_era5_phase2.nc")
    try:
        from wrf_jax.data.arco_era5 import fetch_era5_region

        era5_ds = fetch_era5_region(
            start_time=args.start_time,
            end_time=args.end_time,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
            cache_path=era5_cache,
        )
        data_sources["era5_source"] = "arco_era5"
    except Exception as exc:
        data_sources["arco_era5_error"] = str(exc)
        era5_ds = fetch_weatherbench2_era5(
            start_time=args.start_time,
            end_time=args.end_time,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
            cache_path=era5_cache,
        )
        data_sources["era5_source"] = str(era5_ds.attrs.get("source", "weatherbench2_era5"))

    try:
        hrrr_ds = fetch_hrrr_refc(
            time=args.start_time,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
            cache_dir=str(cache_dir),
            allow_synthetic_fallback=False,
        )
        data_sources["hrrr_source"] = str(hrrr_ds.attrs.get("source", "hrrr_gcs"))
        data_sources["hrrr_vars"] = list(hrrr_ds.data_vars)
        if "hrrr_bytes_downloaded" in hrrr_ds.attrs:
            data_sources["hrrr_bytes_downloaded"] = int(hrrr_ds.attrs["hrrr_bytes_downloaded"])
    except Exception as exc:
        data_sources["hrrr_source"] = "unavailable"
        data_sources["hrrr_error"] = str(exc)

    return era5_ds, data_sources


def _render_markdown(payload: dict[str, Any]) -> str:
    """Render a concise Markdown benchmark report table."""
    dev = payload["device"]
    cfg = payload["config"]
    ds_info = payload["data_sources"]
    res = payload["results"]

    lines = [
        "# Phase 2 (M3) End-to-End Differentiable DA Benchmark",
        "",
        f"- **Timestamp (UTC)**: `{payload['timestamp_utc']}`",
        f"- **Device**: `{dev.get('device_kind', 'unknown')}` (JAX `{dev.get('jax_version', '?')}`, backend `{dev.get('backend', '?')}`)",
        f"- **Grid**: `{cfg['nx']}x{cfg['ny']}x{cfg['nz']}`, `dx={cfg['dx']} m`, `dt={cfg['dt']} s`",
        f"- **Horizon**: `n_assim_steps={cfg['n_assim_steps']}`, `n_forecast_steps={cfg['n_forecast_steps']}`, `num_train_iters={cfg['num_train_iters']}`, `lr={cfg['lr']}`",
        f"- **Data Sources**: ERA5=`{ds_info.get('era5_source')}`, HRRR=`{ds_info.get('hrrr_source')}`",
        "",
        "## Quantitative Comparison",
        "",
        "| Method | RMSE T (K) | RMSE U (m/s) | RMSE V (m/s) | Loss Init -> Final | Train Wall (s) | Inference (ms) | vs Unassim | vs Static |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name in (
        "unassimilated",
        "static_nudging",
        "observer_pde",
        "direct_inference",
        "unrolled_var",
    ):
        row = res.get(name, {})
        rmse_t = row.get("rmse_t", float("nan"))
        rmse_u = row.get("rmse_u", float("nan"))
        rmse_v = row.get("rmse_v", float("nan"))
        l_init = row.get("loss_init")
        l_fin = row.get("loss_final")
        loss_str = f"{l_init:.4f} -> {l_fin:.4f}" if (l_init is not None and l_fin is not None) else "—"
        train_s = f"{row['train_wall_s']:.2f}" if row.get("train_wall_s") is not None else "—"
        inf_ms = f"{row['inference_ms']:.2f}" if row.get("inference_ms") is not None else "—"
        vs_u = f"{row['vs_unassim_pct']:+.1f}%" if row.get("vs_unassim_pct") is not None else "—"
        vs_s = f"{row['vs_static_pct']:+.1f}%" if row.get("vs_static_pct") is not None else "—"
        lines.append(
            f"| `{name}` | {rmse_t:.4f} | {rmse_u:.4f} | {rmse_v:.4f} | {loss_str} | {train_s} | {inf_ms} | {vs_u} | {vs_s} |"
        )

    lines.extend(
        [
            "",
            f"- **All neural DA methods beat Unassimilated**: `{payload['all_da_beat_unassimilated']}`",
            f"- **All neural DA methods beat Static Nudging**: `{payload['all_da_beat_static']}`",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 (M3) Differentiable DA Benchmark")
    parser.add_argument("--start-time", default="2024-05-06T18:00:00")
    parser.add_argument("--end-time", default="2024-05-07T00:00:00")
    parser.add_argument("--lat-min", type=float, default=32.0)
    parser.add_argument("--lat-max", type=float, default=42.0)
    parser.add_argument("--lon-min", type=float, default=256.0)
    parser.add_argument("--lon-max", type=float, default=268.0)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nz", type=int, default=24)
    parser.add_argument("--dx", type=float, default=15000.0)
    parser.add_argument("--dt", type=float, default=60.0)
    parser.add_argument("--physics-mode", default="dynamics_only")
    parser.add_argument("--n-assim-steps", type=int, default=4)
    parser.add_argument("--n-forecast-steps", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=2)
    parser.add_argument("--num-train-iters", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1.5e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offline", action="store_true", help="Use offline synthetic ERA5 + HRRR data")
    parser.add_argument("--cache-dir", default="/content/cache")
    parser.add_argument("--case-dir", default="/content/cases/gp_20240506_phase2")
    parser.add_argument("--out-json", default="docs/benchmarks/phase2_da_benchmark.json")
    parser.add_argument("--out-md", default="docs/benchmarks/phase2_da_benchmark.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from wrf_jax.data.wrf_case_builder import build_case_from_era5
    from wrf_jax.runtime import assemble_runtime

    era5_ds, data_sources = _load_era5_and_hrrr(args)
    case_dir = build_case_from_era5(
        era5_ds,
        out_dir=args.case_dir,
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        dx=args.dx,
        dt=args.dt,
        physics_mode=args.physics_mode,
    )
    assembly = assemble_runtime(case_dir)

    exp = run_da_experiment(
        assembly,
        method="all",
        n_steps=args.n_assim_steps,
        n_forecast_steps=args.n_forecast_steps,
        block_size=args.block_size,
        checkpoint=True,
        smooth_physics=True,
        num_train_iters=args.num_train_iters,
        lr=args.lr,
        include_radar_dbz=True,
        seed=args.seed,
    )

    rmse_unassim = exp["rmse_unassimilated"]
    rmse_static = exp["rmse_static"]

    results: dict[str, dict[str, Any]] = {
        "unassimilated": {
            **exp["unassimilated"],
            "vs_unassim_pct": 0.0,
            "vs_static_pct": 100.0 * (rmse_static - rmse_unassim) / max(rmse_static, 1.0e-12),
        },
        "static_nudging": {
            **exp["static_nudging"],
            "vs_unassim_pct": 100.0 * (rmse_unassim - rmse_static) / max(rmse_unassim, 1.0e-12),
            "vs_static_pct": 0.0,
        },
    }

    da_names = ("observer_pde", "direct_inference", "unrolled_var")
    all_beat_unassim = True
    all_beat_static = True
    for name in da_names:
        m = exp["methods"][name]
        rmse_m = float(m["rmse_da"])
        vs_u = 100.0 * (rmse_unassim - rmse_m) / max(rmse_unassim, 1.0e-12)
        vs_s = 100.0 * (rmse_static - rmse_m) / max(rmse_static, 1.0e-12)
        if not (rmse_m < rmse_unassim):
            all_beat_unassim = False
        if not (rmse_m < rmse_static):
            all_beat_static = False
        results[name] = {
            **m["rmse_fields"],
            "loss_init": float(m["loss_init"]),
            "loss_final": float(m["loss_final"]),
            "train_wall_s": float(m["train_wall_s"]),
            "inference_ms": float(m["inference_ms"]),
            "vs_unassim_pct": vs_u,
            "vs_static_pct": vs_s,
        }

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": _device_summary(),
        "config": {
            "nx": args.nx,
            "ny": args.ny,
            "nz": args.nz,
            "dx": args.dx,
            "dt": args.dt,
            "physics_mode": args.physics_mode,
            "n_assim_steps": args.n_assim_steps,
            "n_forecast_steps": args.n_forecast_steps,
            "block_size": args.block_size,
            "num_train_iters": args.num_train_iters,
            "lr": args.lr,
            "seed": args.seed,
        },
        "data_sources": data_sources,
        "results": results,
        "all_da_beat_unassimilated": all_beat_unassim,
        "all_da_beat_static": all_beat_static,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = _render_markdown(payload)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Wrote JSON benchmark to {out_json}")
    print(f"Wrote Markdown benchmark to {out_md}")


if __name__ == "__main__":
    main()
