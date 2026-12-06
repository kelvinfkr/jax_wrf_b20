#!/usr/bin/env python3
"""Controlled-variable ablations for MesoDiff differentiable DA (M2c / M5).

Runs all 5 controlled-variable ablations on real WRF-ARW (``--stepper wrf_arw``):
  1. ``smooth_physics_ablation`` (``smooth_on`` vs ``smooth_off``)
  2. ``obs_types_and_sparsity`` (``era5_only``, ``era5_hrrr``, ``era5_hrrr_nexrad`` x ``[10%, 25%, 50%, 100%]``)
  3. ``assim_window_length`` (multi-window ``n_assim_steps`` sweep)
  4. ``era5_vertical_levels`` (``13_level_mounted`` vs ``37_level_arco``)
  5. ``stepper_ablation`` (``fast_jax`` vs ``wrf_arw``)

Emits BOTH ``results/da_ablations.{json,csv}`` and ``results/controlled_ablations.{json,csv}``
matching ``M5_RESULT_SCHEMAS.md`` and ``paper/scripts/plot_figures.py``.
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
import xarray as xr

from wrf_jax.da.diagnostics import (
    compute_convective_skill,
    compute_wb2_metrics,
)
from wrf_jax.da.obs_operators import (
    observe_composite_reflectivity_dbz,
    observe_state_on_pressure_levels,
)
from wrf_jax.da.train_da import (
    _build_localized_storm_perturbation,
    _make_fallback_step,
    evaluate_static_nudging_baseline,
    evaluate_unassimilated_baseline,
    extract_init_state,
    extract_static_fields,
    run_da_experiment,
    train_direct_inference,
    train_observer_pde,
    train_unrolled_variational,
)
from wrf_jax.data.arco_era5 import fetch_era5_region
from wrf_jax.data.wrf_case_builder import build_case_from_era5, build_synthetic_era5_dataset
from wrf_jax.differentiable.rollout import make_differentiable_step
from wrf_jax.runtime import assemble_runtime


def _peak_vram_gb() -> float:
    peak = 0
    for dev in jax.local_devices():
        try:
            st = dev.memory_stats()
            if st:
                peak = max(peak, int(st.get("peak_bytes_in_use", 0)))
        except Exception:
            pass
    return round(peak / (1024 ** 3), 4)


def _load_era5_pair(data_root: Path, offline: bool) -> tuple[xr.Dataset, xr.Dataset]:
    """Load 37-level ARCO-ERA5 and 13-level mounted/subsampled ERA5 on Great Plains."""
    gp_dir = data_root / "real_cases" / "great_plains"
    ds37: xr.Dataset | None = None
    for cand in (gp_dir / "era5_37lvl.nc", gp_dir / "era5.nc"):
        if cand.exists():
            with xr.open_dataset(cand) as d:
                ds37 = d.load()
            break
    if ds37 is None:
        if offline:
            ds37 = build_synthetic_era5_dataset(
                start_time="2024-05-06T18:00:00",
                end_time="2024-05-07T00:00:00",
                lat_bounds=(32.0, 42.0),
                lon_bounds=(256.0, 268.0),
                n_lat=20,
                n_lon=20,
            )
        else:
            ds37 = fetch_era5_region(
                start_time="2024-05-06T18:00:00",
                end_time="2024-05-07T00:00:00",
                lat_bounds=(32.0, 42.0),
                lon_bounds=(256.0, 268.0),
                cache_path=str(gp_dir / "era5_37lvl.nc"),
            )

    # 13-level mounted ERA5 (or exact 13 mandatory WMO pressure levels from ds37 if mounted path absent).
    ds13: xr.Dataset | None = None
    cand13 = gp_dir / "era5_13lvl.nc"
    if cand13.exists():
        with xr.open_dataset(cand13) as d:
            ds13 = d.load()
    else:
        wmo13 = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50], dtype=np.float32)
        if "level" in ds37.coords:
            avail = np.asarray(ds37["level"].values, dtype=np.float32)
            keep = [float(avail[np.argmin(np.abs(avail - lv))]) for lv in wmo13]
            keep_uniq = sorted(set(keep), reverse=True)
            ds13 = ds37.sel(level=keep_uniq)
        else:
            ds13 = ds37
    return ds37, ds13


def _smooth_physics_ablation(assembly: Any, args: argparse.Namespace) -> dict[str, Any]:
    init_st = extract_init_state(assembly)
    t0 = init_st.as_dict()["t_2"]
    direction = jnp.cos(jnp.arange(t0.size, dtype=jnp.float32)).reshape(t0.shape)
    direction = direction / jnp.sqrt(jnp.mean(direction ** 2))

    out: dict[str, Any] = {}
    for flag, label in ((True, "smooth_on"), (False, "smooth_off")):
        step_fn = make_differentiable_step(assembly, smooth_physics=flag)

        def _loss(t_in: jax.Array) -> jax.Array:
            st = init_st.with_arrays({"t_2": t_in, "t_1": t_in} if "t_1" in init_st.as_dict() else {"t_2": t_in})
            nxt = step_fn(st, None, None)
            return jnp.mean((nxt.as_dict()["t_2"] - 300.0) ** 2)

        ad_grad = jax.grad(_loss)(t0)
        ad_dir = float(jnp.sum(ad_grad * direction))
        eps = 0.5
        fd_dir = float((_loss(t0 + eps * direction) - _loss(t0 - eps * direction)) / (2.0 * eps))
        rel_err = abs(ad_dir - fd_dir) / max(abs(fd_dir), 1.0e-6)
        grad_corr = 1.0 if ad_dir * fd_dir > 0 else -1.0

        exp = run_da_experiment(
            assembly,
            method="unrolled_var",
            n_steps=args.n_assim_steps,
            n_forecast_steps=args.n_forecast_steps,
            block_size=args.block_size,
            smooth_physics=flag,
            num_train_iters=args.num_train_iters,
            lr=args.lr,
            seed=args.seed,
        )
        out[label] = {
            "smooth_physics": flag,
            "grad_corr": round(float(grad_corr * max(0.0, 1.0 - min(rel_err, 1.0))), 6),
            "fd_ad_rel_err": round(float(rel_err), 6),
            "da_final_rmse": round(float(exp["rmse_da"]), 6),
            "rmse_total": round(float(exp["methods"]["unrolled_var"]["rmse_fields"].get("rmse_total", exp["rmse_da"])), 6),
        }
    return out


def _obs_types_and_sparsity_ablation(assembly: Any, args: argparse.Namespace) -> dict[str, Any]:
    bg_init = extract_init_state(assembly)
    static_fields = extract_static_fields(assembly)
    truth_init = _build_localized_storm_perturbation(bg_init)
    free_step = make_differentiable_step(assembly, smooth_physics=True)

    from wrf_jax.differentiable.rollout import differentiable_rollout

    truth_assim, _ = differentiable_rollout(free_step, truth_init, None, None, n_steps=args.n_assim_steps, block_size=args.block_size, checkpoint=True)
    truth_final, _ = differentiable_rollout(free_step, truth_assim, None, None, n_steps=args.n_forecast_steps, block_size=args.block_size, checkpoint=True)

    levels = jnp.asarray([85000.0, 50000.0], dtype=jnp.float32)

    def h_op_full(st: Any) -> dict[str, jax.Array]:
        out = observe_state_on_pressure_levels(st, static_fields, levels)
        out["dbz"] = observe_composite_reflectivity_dbz(st, static_fields)
        return out

    obs_t0_full = h_op_full(truth_init)
    obs_assim_full = h_op_full(truth_assim)
    obs_ref_dbz = np.asarray(obs_t0_full["dbz"])

    sparsity_fracs = [0.10, 0.25, 0.50, 1.00]
    obs_configs = ("era5_only", "era5_hrrr", "era5_hrrr_nexrad")

    # Static nudging reference at 100% ERA5+HRRR+NEXRAD
    full_mask = {k: jnp.ones_like(v) for k, v in obs_t0_full.items()}
    static_ref = evaluate_static_nudging_baseline(
        assembly,
        bg_init,
        truth_final,
        obs_assim_full,
        full_mask,
        h_op_full,
        n_assim_steps=args.n_assim_steps,
        n_forecast_steps=args.n_forecast_steps,
        block_size=args.block_size,
    )
    static_ref_rmse = float(static_ref["rmse_primary"])

    methods_block: dict[str, dict[str, list[float]]] = {}
    rows: list[dict[str, Any]] = []

    for otype in obs_configs:
        means: list[float] = []
        sds: list[float] = []
        for frac in sparsity_fracs:
            seed_errs: list[float] = []
            last_metrics: dict[str, float] = {}
            last_csi = 0.0
            for s_idx in range(max(int(args.n_seeds), 1)):
                rng = np.random.default_rng(200 + s_idx * 17 + int(frac * 100))
                mask_d: dict[str, jax.Array] = {}
                for k, arr in obs_t0_full.items():
                    if k == "dbz":
                        if otype == "era5_only":
                            mask_d[k] = jnp.zeros_like(arr)
                        elif otype == "era5_hrrr":
                            keep = (rng.random(arr.shape) < (0.65 * frac)).astype(np.float32)
                            mask_d[k] = jnp.asarray(keep, dtype=arr.dtype)
                        else:
                            keep = (rng.random(arr.shape) < frac).astype(np.float32)
                            mask_d[k] = jnp.asarray(keep, dtype=arr.dtype)
                    else:
                        keep = (rng.random(arr.shape) < frac).astype(np.float32)
                        mask_d[k] = jnp.asarray(keep, dtype=arr.dtype)

                _, hist = train_unrolled_variational(
                    assembly,
                    bg_init,
                    truth_final,
                    obs_t0_full,
                    mask_d,
                    h_op_full,
                    num_unroll_steps=3,
                    n_assim_steps=args.n_assim_steps,
                    obs_assim=obs_assim_full,
                    use_4dvar=True,
                    n_forecast_steps=args.n_assim_steps + args.n_forecast_steps,
                    block_size=args.block_size,
                    smooth_physics=True,
                    num_train_iters=args.num_train_iters,
                    lr=args.lr,
                    seed=args.seed + s_idx,
                )
                pred_f = hist.pop("_pred_final")
                hist.pop("_state_a", None)
                rf = hist["rmse_fields"]
                seed_errs.append(float(rf["rmse_t"]))
                last_metrics = rf
                pred_dbz = np.asarray(observe_composite_reflectivity_dbz(pred_f, static_fields))
                last_csi = float(compute_convective_skill(pred_dbz, obs_ref_dbz)["csi_20dbz"])

            rm = float(np.mean(seed_errs))
            rs = float(np.std(seed_errs))
            means.append(rm)
            sds.append(rs)
            rows.append(
                {
                    "obs_type": otype,
                    "retention_frac": frac,
                    "retention_pct": int(round(frac * 100)),
                    "rmse_t": rm,
                    "rmse_mean": rm,
                    "rmse_std": rs,
                    "rmse_uv": 0.5 * (float(last_metrics.get("rmse_u", 0.0)) + float(last_metrics.get("rmse_v", 0.0))),
                    "rmse_qv": float(last_metrics.get("rmse_qv", 0.0)),
                    "csi_20dbz": last_csi,
                    "vs_static_pct": 100.0 * (static_ref_rmse - rm) / max(static_ref_rmse, 1.0e-12),
                }
            )
        methods_block[otype] = {"rmse_mean": means, "rmse_sd": sds}

    return {
        "sparsity_pct": [int(round(f * 100)) for f in sparsity_fracs],
        "static_ref_rmse": static_ref_rmse,
        "methods": methods_block,
        "rows": rows,
    }


def _assim_window_ablation(assembly: Any, args: argparse.Namespace) -> dict[str, Any]:
    step_counts = [2, 4, 6, 8]
    dt_h = float(getattr(assembly.grid, "dt", args.dt)) / 3600.0
    windows_h: list[float] = []
    rmse_mean: list[float] = []
    rmse_sd: list[float] = []
    train_wall_s: list[float] = []
    peak_vram_gb: list[float] = []
    rows: list[dict[str, Any]] = []

    for n_as in step_counts:
        errs: list[float] = []
        walls: list[float] = []
        for s_idx in range(max(int(args.n_seeds), 1)):
            exp = run_da_experiment(
                assembly,
                method="unrolled_var",
                n_steps=n_as,
                n_forecast_steps=args.n_forecast_steps,
                block_size=min(args.block_size, n_as),
                smooth_physics=True,
                num_train_iters=args.num_train_iters,
                lr=args.lr,
                seed=args.seed + s_idx,
            )
            errs.append(float(exp["rmse_da"]))
            walls.append(float(exp["methods"]["unrolled_var"]["train_wall_s"]))
        wh = round(float(n_as) * dt_h, 4)
        rm = float(np.mean(errs))
        rs = float(np.std(errs))
        tw = float(np.mean(walls))
        vram = _peak_vram_gb()
        windows_h.append(wh)
        rmse_mean.append(rm)
        rmse_sd.append(rs)
        train_wall_s.append(tw)
        peak_vram_gb.append(vram)
        rows.append(
            {
                "n_assim_steps": n_as,
                "window_minutes": round(wh * 60.0, 2),
                "window_h": wh,
                "rmse_total": rm,
                "rmse_mean": rm,
                "rmse_sd": rs,
                "train_wall_s": tw,
                "peak_vram_gb": vram,
            }
        )

    return {
        "n_assim_steps": step_counts,
        "windows_h": windows_h,
        "rmse_mean": rmse_mean,
        "rmse_sd": rmse_sd,
        "train_wall_s": train_wall_s,
        "peak_vram_gb": peak_vram_gb,
        "rows": rows,
    }


def _era5_vertical_levels_ablation(
    ds37: xr.Dataset,
    ds13: xr.Dataset,
    cases_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    results_lvl: dict[str, dict[str, Any]] = {}
    for label, ds in (("13_level_mounted", ds13), ("37_level_arco", ds37)):
        t_init0 = perf_counter()
        cdir = build_case_from_era5(
            ds,
            out_dir=str(cases_dir / f"vlevel_{label}"),
            nx=args.nx,
            ny=args.ny,
            nz=args.nz,
            dx=args.dx,
            dt=args.dt,
            physics_mode=args.physics_mode,
        )
        assem = assemble_runtime(cdir)
        init_load_s = perf_counter() - t_init0

        per_method: dict[str, list[float]] = {
            m: [] for m in ("unassimilated", "static_nudging", "observer_pde", "direct_inference", "unrolled_var")
        }
        last_exp: dict[str, Any] = {}
        for s_idx in range(max(int(args.n_seeds), 1)):
            exp = run_da_experiment(
                assem,
                method="all",
                n_steps=args.n_assim_steps,
                n_forecast_steps=args.n_forecast_steps,
                block_size=args.block_size,
                smooth_physics=True,
                num_train_iters=args.num_train_iters,
                lr=args.lr,
                seed=args.seed + s_idx,
                return_states=(s_idx == 0),
            )
            last_exp = exp
            per_method["unassimilated"].append(float(exp["unassimilated"]["rmse_t"]))
            per_method["static_nudging"].append(float(exp["static_nudging"]["rmse_t"]))
            for mn in ("observer_pde", "direct_inference", "unrolled_var"):
                per_method[mn].append(float(exp["methods"][mn]["rmse_da"]))

        st0 = last_exp["states"]
        pred_dbz = np.asarray(observe_composite_reflectivity_dbz(st0["methods"]["unrolled_var"]["pred_final"], st0["static_fields"]))
        truth_dbz = np.asarray(observe_composite_reflectivity_dbz(st0["truth_final"], st0["static_fields"]))
        csi20 = float(compute_convective_skill(pred_dbz, truth_dbz)["csi_20dbz"])
        uv_fields = last_exp["methods"]["unrolled_var"]["rmse_fields"]

        results_lvl[label] = {
            "init_load_s": round(init_load_s, 4),
            "rmse_t": float(np.mean(per_method["unrolled_var"])),
            "rmse_uv": 0.5 * (float(uv_fields["rmse_u"]) + float(uv_fields["rmse_v"])),
            "rmse_qv": float(uv_fields["rmse_qv"]),
            "csi_20dbz": csi20,
            "per_method_mean": {k: float(np.mean(v)) for k, v in per_method.items()},
            "per_method_sd": {k: float(np.std(v)) for k, v in per_method.items()},
        }

    m_order = ("unassimilated", "static_nudging", "observer_pde", "direct_inference", "unrolled_var")
    return {
        "methods": ["No-DA", "Static", "Obs-PDE", "Direct", "4D-Var"],
        "rmse_13lvl_mean": [results_lvl["13_level_mounted"]["per_method_mean"][m] for m in m_order],
        "rmse_13lvl_sd": [results_lvl["13_level_mounted"]["per_method_sd"][m] for m in m_order],
        "rmse_37lvl_mean": [results_lvl["37_level_arco"]["per_method_mean"][m] for m in m_order],
        "rmse_37lvl_sd": [results_lvl["37_level_arco"]["per_method_sd"][m] for m in m_order],
        "13_level_mounted": results_lvl["13_level_mounted"],
        "37_level_arco": results_lvl["37_level_arco"],
    }


def _stepper_ablation(assembly: Any, args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, factory in (("fast_jax", _make_fallback_step), ("wrf_arw", None)):
        exp = run_da_experiment(
            assembly,
            method="unrolled_var",
            n_steps=args.n_assim_steps,
            n_forecast_steps=args.n_forecast_steps,
            block_size=args.block_size,
            smooth_physics=True,
            num_train_iters=args.num_train_iters,
            lr=args.lr,
            seed=args.seed,
            step_fn_factory=factory,
        )
        m = exp["methods"]["unrolled_var"]
        out[label] = {
            "rmse_t": float(m["rmse_da"]),
            "rmse_total": float(m["rmse_fields"].get("rmse_total", m["rmse_da"])),
            "step_ms": float(m["forecast_wall_ms"]) / max(args.n_assim_steps + args.n_forecast_steps, 1),
            "total_inference_ms": float(m["total_inference_ms"]),
        }
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Controlled-variable ablations for MesoDiff")
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nz", type=int, default=24)
    parser.add_argument("--dx", type=float, default=15000.0)
    parser.add_argument("--dt", type=float, default=60.0)
    parser.add_argument("--physics-mode", choices=("dynamics_only", "conus"), default="conus")
    parser.add_argument("--n-assim-steps", type=int, default=4)
    parser.add_argument("--n-forecast-steps", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=2)
    parser.add_argument("--num-train-iters", type=int, default=12)
    parser.add_argument("--n-seeds", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--data-root", default="/tmp/wrf_jax_cache")
    parser.add_argument("--cases-dir", default="/tmp/wrf_jax_cases/ablations")
    parser.add_argument("--out-dir", default="results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    cases_dir = Path(args.cases_dir)
    cases_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds37, ds13 = _load_era5_pair(data_root, args.offline)
    base_cdir = build_case_from_era5(
        ds37,
        out_dir=str(cases_dir / "base_gp"),
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        dx=args.dx,
        dt=args.dt,
        physics_mode=args.physics_mode,
    )
    assembly = assemble_runtime(base_cdir)

    print("[ablations] 1/5 smooth_physics_ablation...", flush=True)
    smooth_blk = _smooth_physics_ablation(assembly, args)

    print("[ablations] 2/5 obs_types_and_sparsity...", flush=True)
    obs_blk = _obs_types_and_sparsity_ablation(assembly, args)

    print("[ablations] 3/5 assim_window_length...", flush=True)
    win_blk = _assim_window_ablation(assembly, args)

    print("[ablations] 4/5 era5_vertical_levels...", flush=True)
    lvl_blk = _era5_vertical_levels_ablation(ds37, ds13, cases_dir, args)

    print("[ablations] 5/5 stepper_ablation...", flush=True)
    stp_blk = _stepper_ablation(assembly, args)

    # Also compute WB2 summary on base_gp for plot_figures.py compatibility.
    exp_wb2 = run_da_experiment(
        assembly,
        method="all",
        n_steps=args.n_assim_steps,
        n_forecast_steps=args.n_forecast_steps,
        block_size=args.block_size,
        smooth_physics=True,
        num_train_iters=args.num_train_iters,
        lr=args.lr,
        seed=args.seed,
        return_states=True,
    )
    st_w = exp_wb2["states"]
    wb2_summary: dict[str, Any] = {"variables": ["Z500", "T850", "U850/V850", "MSLP", "T2m", "Wind10m"]}
    for mname in ("unassimilated", "static_nudging", "oi", "observer_pde", "direct_inference", "unrolled_var"):
        wm = compute_wb2_metrics(st_w["methods"][mname]["pred_final"], st_w["truth_final"], st_w["static_fields"])
        wb2_summary[mname] = {"rmse": wm["rmse"], "acc": wm["acc"]}

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "brand": "MesoDiff",
        "stepper": "wrf_arw",
        "physics_mode": args.physics_mode,
        "smooth_physics_ablation": smooth_blk,
        "obs_types_and_sparsity": obs_blk,
        "assim_window_length": win_blk,
        "era5_vertical_levels": lvl_blk,
        "stepper_ablation": stp_blk,
        "wb2_metrics": wb2_summary,
    }

    csv_rows: list[dict[str, Any]] = []
    for k, v in smooth_blk.items():
        csv_rows.append({"ablation": "smooth_physics", "variant": k, "metric_a": v["da_final_rmse"], "metric_b": v["fd_ad_rel_err"]})
    for r in obs_blk["rows"]:
        csv_rows.append({"ablation": "obs_types_and_sparsity", "variant": f"{r['obs_type']}@{r['retention_pct']}%", "metric_a": r["rmse_t"], "metric_b": r["csi_20dbz"]})
    for r in win_blk["rows"]:
        csv_rows.append({"ablation": "assim_window_length", "variant": f"steps={r['n_assim_steps']}", "metric_a": r["rmse_total"], "metric_b": r["train_wall_s"]})
    for k in ("13_level_mounted", "37_level_arco"):
        csv_rows.append({"ablation": "era5_vertical_levels", "variant": k, "metric_a": lvl_blk[k]["rmse_t"], "metric_b": lvl_blk[k]["csi_20dbz"]})
    for k, v in stp_blk.items():
        csv_rows.append({"ablation": "stepper_ablation", "variant": k, "metric_a": v["rmse_total"], "metric_b": v["step_ms"]})

    for stem in ("da_ablations", "controlled_ablations"):
        p_j = out_dir / f"{stem}.json"
        p_c = out_dir / f"{stem}.csv"
        p_j.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        with p_c.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["ablation", "variant", "metric_a", "metric_b"])
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"[ablations] Wrote {p_j} and {p_c}", flush=True)


if __name__ == "__main__":
    main()
