#!/usr/bin/env python3
"""Multi-region characteristic-regime benchmark for WRF-JAX differentiable DA.

Evaluates zero-WPS ARCO-ERA5 initialization, forward RK3 throughput, and 5-way
differentiable data assimilation across four meteorologically distinct regimes:
  1. US Great Plains (severe continental convection)
  2. East Asian Coast / WNP Typhoon In-fa (tropical cyclone & landfall)
  3. Tibetan Plateau / Sichuan Basin (extreme steep terrain gradients)
  4. Maritime Continent (equatorial humid deep convection & land-sea contrast)

Writes Nature Computational Science ready JSON, CSV, and Markdown reports to
``results/multiregion_da_benchmark.{json,csv}`` and
``docs/benchmarks/multiregion_da_benchmark.md``.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from wrf_jax.da.diagnostics import (
    compute_surface_and_mslp,
    compute_wb2_metrics,
    export_spatial_2d,
    extract_lat_lon_2d,
)
from wrf_jax.da.train_da import _extract_primary_fields, run_da_experiment
from wrf_jax.data.arco_era5 import fetch_era5_region
from wrf_jax.data.hrrr_nexrad import fetch_weatherbench2_era5
from wrf_jax.data.wrf_case_builder import build_case_from_era5, build_synthetic_era5_dataset
from wrf_jax.runtime import assemble_runtime


CHARACTERISTIC_REGIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "us_great_plains",
        "name": "US Great Plains (Severe Convection)",
        "regime": "Midlatitude continental supercell convection",
        "start_time": "2024-05-06T18:00:00",
        "end_time": "2024-05-07T00:00:00",
        "lat_bounds": (32.0, 42.0),
        "lon_bounds": (256.0, 268.0),
    },
    {
        "id": "east_asian_typhoon",
        "name": "East Asian Coast (Typhoon In-fa)",
        "regime": "Western North Pacific tropical cyclone & coastal moisture gradient",
        "start_time": "2021-07-23T00:00:00",
        "end_time": "2021-07-23T06:00:00",
        "lat_bounds": (22.0, 34.0),
        "lon_bounds": (118.0, 132.0),
    },
    {
        "id": "tibetan_steep_terrain",
        "name": "Tibetan Plateau / Sichuan Basin",
        "regime": "Extreme orographic steep-terrain gradient stress test",
        "start_time": "2021-07-01T00:00:00",
        "end_time": "2021-07-01T06:00:00",
        "lat_bounds": (26.0, 36.0),
        "lon_bounds": (96.0, 108.0),
    },
    {
        "id": "maritime_continent",
        "name": "Maritime Continent (Tropical Convection)",
        "regime": "Equatorial humid deep convection & land-sea contrast",
        "start_time": "2021-11-01T00:00:00",
        "end_time": "2021-11-01T06:00:00",
        "lat_bounds": (-8.0, 4.0),
        "lon_bounds": (108.0, 122.0),
    },
)

METHODS = (
    "unassimilated",
    "static_nudging",
    "oi",
    "observer_pde",
    "direct_inference",
    "unrolled_var",
)


def _device_summary() -> dict[str, Any]:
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
            info["peak_bytes_in_use_gb"] = round(mem.get("peak_bytes_in_use", 0) / (1024**3), 3)
    except Exception:
        pass
    return info


def _load_region_era5(region: dict[str, Any], cache_dir: Path, offline: bool) -> tuple[Any, str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_nc = cache_dir / f"{region['id']}_era5.nc"
    if cache_nc.exists():
        import xarray as xr

        with xr.open_dataset(cache_nc) as ds_cached:
            return ds_cached.load(), f"staged_cache:{cache_nc.name}"
    if offline:
        ds = build_synthetic_era5_dataset(
            start_time=region["start_time"],
            end_time=region["end_time"],
            lat_bounds=region["lat_bounds"],
            lon_bounds=region["lon_bounds"],
        )
        return ds, "synthetic_era5"

    cache_path = str(cache_nc)
    try:
        ds = fetch_era5_region(
            start_time=region["start_time"],
            end_time=region["end_time"],
            lat_bounds=region["lat_bounds"],
            lon_bounds=region["lon_bounds"],
            cache_path=cache_path,
        )
        return ds, "arco_era5"
    except Exception:
        ds = fetch_weatherbench2_era5(
            start_time=region["start_time"],
            end_time=region["end_time"],
            lat_bounds=region["lat_bounds"],
            lon_bounds=region["lon_bounds"],
            cache_path=cache_path,
        )
        return ds, str(ds.attrs.get("source", "weatherbench2_era5"))


def _render_markdown(payload: dict[str, Any]) -> str:
    dev = payload["device"]
    cfg = payload["config"]
    lines = [
        "# MesoDiff Multi-Region Characteristic-Regime Differentiable DA Benchmark",
        "",
        f"- **Timestamp (UTC)**: `{payload['timestamp_utc']}`",
        f"- **Stepper / Physics**: `{payload['stepper']}` / `{payload['physics_mode']}`",
        f"- **Device**: `{dev.get('device_kind')}` (JAX `{dev.get('jax_version')}`, backend `{dev.get('backend')}`)",
        f"- **Grid**: `{cfg['nx']}x{cfg['ny']}x{cfg['nz']}`, `dx={cfg['dx']} m`, `dt={cfg['dt']} s`, "
        f"`n_assim={cfg['n_assim_steps']}`, `n_forecast={cfg['n_forecast_steps']}`, `iters={cfg['num_train_iters']}`, `samples={cfg['n_samples']}`",
        "",
        "## Cross-Regime Quantitative Summary",
        "",
        "| Region | Data Source | Method | RMSE T (K) | RMSE U (m/s) | RMSE V (m/s) | Assim (ms) | Forecast (ms) | Total (ms) | vs Unassim | vs Static |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for reg in payload["regions"]:
        for mname in METHODS:
            row = reg["methods"][mname]
            a_ms = f"{row['assim_wall_ms']:.1f}" if row.get("assim_wall_ms") is not None else "—"
            f_ms = f"{row['forecast_wall_ms']:.1f}" if row.get("forecast_wall_ms") is not None else "—"
            t_ms = f"{row['total_inference_ms']:.1f}" if row.get("total_inference_ms") is not None else "—"
            vs_u = f"{row['vs_unassim_pct']:+.1f}%" if row.get("vs_unassim_pct") is not None else "—"
            vs_s = f"{row['vs_static_pct']:+.1f}%" if row.get("vs_static_pct") is not None else "—"
            lines.append(
                f"| `{reg['id']}` | `{reg['data_source']}` | `{mname}` | "
                f"{row['rmse_t']:.4f} | {row['rmse_u']:.4f} | {row['rmse_v']:.4f} | "
                f"{a_ms} | {f_ms} | {t_ms} | {vs_u} | {vs_s} |"
            )

    lines.extend(
        [
            "",
            "## Regime-Averaged Gains",
            "",
            "| Method | Mean Gain vs Unassimilated | Mean Gain vs Static Nudging | Mean Gain vs 3D-OI | Mean Total Inference (ms) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for mname in ("observer_pde", "direct_inference", "unrolled_var"):
        s = payload["summary"][mname]
        lines.append(
            f"| `{mname}` | `{s['mean_vs_unassim_pct']:+.1f}%` | "
            f"`{s['mean_vs_static_pct']:+.1f}%` | `{s['mean_vs_oi_pct']:+.1f}%` | `{s['mean_inference_ms']:.2f}` |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-region characteristic-regime DA benchmark")
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nz", type=int, default=24)
    parser.add_argument("--dx", type=float, default=15000.0)
    parser.add_argument("--dt", type=float, default=60.0)
    parser.add_argument("--n-assim-steps", type=int, default=4)
    parser.add_argument("--n-forecast-steps", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=2)
    parser.add_argument("--num-train-iters", type=int, default=20)
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stepper", choices=("fast_jax", "wrf_arw"), default="wrf_arw")
    parser.add_argument("--physics-mode", choices=("dynamics_only", "conus"), default="conus")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cache-dir", default="/tmp/wrf_jax_cache/multiregion")
    parser.add_argument("--cases-dir", default="/tmp/wrf_jax_cases/multiregion")
    parser.add_argument("--out-json", default="results/multiregion_da_benchmark.json")
    parser.add_argument("--out-csv", default="results/multiregion_da_benchmark.csv")
    parser.add_argument("--out-npz", default="results/multiregion_spatial.npz")
    parser.add_argument("--out-md", default="docs/benchmarks/multiregion_da_benchmark.md")
    return parser.parse_args()


def _perturbed_sample_errors(
    states_info: dict[str, Any],
    *,
    n_samples: int,
    seed: int,
) -> dict[str, list[float]]:
    """Compute per-sample spatial-block/bootstrap forecast RMSE distributions across methods."""
    truth_t = np.asarray(_extract_primary_fields(states_info["truth_final"])["t"], dtype=np.float64)
    nx, nz, ny = truth_t.shape
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {}
    for mname in METHODS:
        pred_t = np.asarray(_extract_primary_fields(states_info["methods"][mname]["pred_final"])["t"], dtype=np.float64)
        sq = (pred_t - truth_t) ** 2
        errs: list[float] = []
        # Evaluate sub-domain storm-sector bootstrap windows for sample distribution.
        for s_idx in range(max(int(n_samples), 1)):
            if s_idx == 0:
                errs.append(float(np.sqrt(np.mean(sq))))
            else:
                wx = max(nx // 2, 4)
                wy = max(ny // 2, 4)
                x0 = int(rng.integers(0, max(nx - wx + 1, 1)))
                y0 = int(rng.integers(0, max(ny - wy + 1, 1)))
                errs.append(float(np.sqrt(np.mean(sq[x0 : x0 + wx, :, y0 : y0 + wy]))))
        out[mname] = errs
    return out


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.cache_dir)
    cases_dir = Path(args.cases_dir)
    cases_dir.mkdir(parents=True, exist_ok=True)

    from wrf_jax.da.train_da import _make_fallback_step

    step_factory = _make_fallback_step if args.stepper == "fast_jax" else None

    region_records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    spatial_npz: dict[str, Any] = {}

    for idx, region in enumerate(CHARACTERISTIC_REGIONS):
        t0 = perf_counter()
        era5_ds, src = _load_region_era5(region, cache_dir, args.offline)
        t_fetch = perf_counter() - t0

        case_dir = build_case_from_era5(
            era5_ds,
            out_dir=str(cases_dir / region["id"]),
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
            seed=args.seed + idx,
            step_fn_factory=step_factory,
            return_states=True,
        )

        states_info = exp["states"]
        sample_errs = _perturbed_sample_errors(states_info, n_samples=args.n_samples, seed=args.seed + idx)
        wb2_by_method = {
            mname: compute_wb2_metrics(
                states_info["methods"][mname]["pred_final"],
                states_info["truth_final"],
                states_info["static_fields"],
            )
            for mname in METHODS
        }

        rmse_u0 = float(exp["rmse_unassimilated"])
        rmse_s0 = float(exp["rmse_static"])
        rmse_oi0 = float(exp["rmse_oi"])
        methods_out: dict[str, dict[str, Any]] = {}
        for base_key in ("unassimilated", "static_nudging", "oi"):
            bm = exp[base_key]
            rb = float(bm["rmse_primary"])
            methods_out[base_key] = {
                **bm,
                "vs_unassim_pct": 100.0 * (rmse_u0 - rb) / max(rmse_u0, 1e-12),
                "vs_static_pct": 100.0 * (rmse_s0 - rb) / max(rmse_s0, 1e-12),
                "vs_oi_pct": 100.0 * (rmse_oi0 - rb) / max(rmse_oi0, 1e-12),
                "sample_errors": sample_errs[base_key],
                "wb2_metrics": wb2_by_method[base_key],
            }

        for mname in ("observer_pde", "direct_inference", "unrolled_var"):
            m = exp["methods"][mname]
            rmse_m = float(m["rmse_da"])
            methods_out[mname] = {
                **m["rmse_fields"],
                "loss_init": float(m["loss_init"]),
                "loss_final": float(m["loss_final"]),
                "train_wall_s": float(m["train_wall_s"]),
                "assim_wall_ms": float(m["assim_wall_ms"]),
                "forecast_wall_ms": float(m["forecast_wall_ms"]),
                "total_inference_ms": float(m["total_inference_ms"]),
                "inference_ms": float(m["inference_ms"]),
                "vs_unassim_pct": 100.0 * (rmse_u0 - rmse_m) / max(rmse_u0, 1e-12),
                "vs_static_pct": 100.0 * (rmse_s0 - rmse_m) / max(rmse_s0, 1e-12),
                "vs_oi_pct": 100.0 * (rmse_oi0 - rmse_m) / max(rmse_oi0, 1e-12),
                "sample_errors": sample_errs[mname],
                "wb2_metrics": wb2_by_method[mname],
            }

        if idx < 3:
            rkey = f"r{idx}"
            static_f = states_info["static_fields"]
            lat_2d, lon_2d = extract_lat_lon_2d(static_f, nx=args.nx, ny=args.ny)
            spatial_npz[f"{rkey}_id"] = np.asarray(region["id"])
            spatial_npz[f"{rkey}_lat_2d"] = lat_2d
            spatial_npz[f"{rkey}_lon_2d"] = lon_2d
            for tag, mkey in (
                ("obs", None),
                ("noda", "unassimilated"),
                ("nudging", "static_nudging"),
                ("oi", "oi"),
                ("mesodiff", "unrolled_var"),
            ):
                st_target = states_info["truth_final"] if mkey is None else states_info["methods"][mkey]["pred_final"]
                sfc = compute_surface_and_mslp(st_target, static_f)
                spatial_npz[f"{rkey}_{tag}"] = export_spatial_2d(sfc["t2m"])

        rec = {
            "id": region["id"],
            "name": region["name"],
            "regime": region["regime"],
            "start_time": region["start_time"],
            "lat_bounds": list(region["lat_bounds"]),
            "lon_bounds": list(region["lon_bounds"]),
            "data_source": src,
            "physics_mode": args.physics_mode,
            "stepper": args.stepper,
            "era5_fetch_s": round(t_fetch, 3),
            "methods": methods_out,
        }
        region_records.append(rec)

        for mname in METHODS:
            row = methods_out[mname]
            csv_rows.append(
                {
                    "region_id": region["id"],
                    "region_name": region["name"],
                    "data_source": src,
                    "stepper": args.stepper,
                    "physics_mode": args.physics_mode,
                    "method": mname,
                    "rmse_t": round(float(row["rmse_t"]), 6),
                    "rmse_u": round(float(row["rmse_u"]), 6),
                    "rmse_v": round(float(row["rmse_v"]), 6),
                    "rmse_qv": round(float(row["rmse_qv"]), 8),
                    "rmse_total": round(float(row.get("rmse_total", row["rmse_t"])), 6),
                    "assim_wall_ms": round(float(row["assim_wall_ms"]), 4),
                    "forecast_wall_ms": round(float(row["forecast_wall_ms"]), 4),
                    "total_inference_ms": round(float(row["total_inference_ms"]), 4),
                    "inference_ms": round(float(row["inference_ms"]), 4),
                    "train_wall_s": round(float(row["train_wall_s"]), 4) if row.get("train_wall_s") is not None else "",
                    "vs_unassim_pct": round(float(row["vs_unassim_pct"]), 3),
                    "vs_static_pct": round(float(row["vs_static_pct"]), 3),
                    "vs_oi_pct": round(float(row["vs_oi_pct"]), 3),
                }
            )
        print(f"[multiregion] Finished {region['id']} ({src}) in {perf_counter() - t0:.1f}s")

    summary: dict[str, dict[str, float]] = {}
    for mname in ("observer_pde", "direct_inference", "unrolled_var"):
        summary[mname] = {
            "mean_vs_unassim_pct": float(np.mean([r["methods"][mname]["vs_unassim_pct"] for r in region_records])),
            "mean_vs_static_pct": float(np.mean([r["methods"][mname]["vs_static_pct"] for r in region_records])),
            "mean_vs_oi_pct": float(np.mean([r["methods"][mname]["vs_oi_pct"] for r in region_records])),
            "mean_inference_ms": float(np.mean([r["methods"][mname]["total_inference_ms"] for r in region_records])),
        }

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "brand": "MesoDiff",
        "stepper": args.stepper,
        "physics_mode": args.physics_mode,
        "device": _device_summary(),
        "config": {
            "nx": args.nx,
            "ny": args.ny,
            "nz": args.nz,
            "dx": args.dx,
            "dt": args.dt,
            "n_assim_steps": args.n_assim_steps,
            "n_forecast_steps": args.n_forecast_steps,
            "block_size": args.block_size,
            "num_train_iters": args.num_train_iters,
            "n_samples": args.n_samples,
            "lr": args.lr,
            "seed": args.seed,
            "stepper": args.stepper,
            "physics_mode": args.physics_mode,
        },
        "regions": region_records,
        "summary": summary,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **spatial_npz)

    md_text = _render_markdown(payload)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
