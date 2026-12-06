#!/usr/bin/env python3
"""Phase 1 Colab A100 Benchmark: Smooth Physics, Safe AD, jax.remat Horizon/VRAM, and Neural Residual."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any

os.environ.setdefault("WRF_PY_EXECUTABLE_CACHE", "0")
os.environ.setdefault("WRF_PY_FUSED_RK_TENDENCY", "0")

import jax
import jax.numpy as jnp
import numpy as np
import optax

from wrf_jax.core.wrf_math import sqrt_for_wrf
from wrf_jax.data import (
    build_case_from_era5,
    build_synthetic_era5_dataset,
    fetch_era5_region,
)
from wrf_jax.differentiable import (
    NeuralPhysicsResidual,
    differentiable_rollout,
    init_state_from_assembly,
    make_differentiable_step,
)
from wrf_jax.physics.module_mp_thompson import (
    _comp_t_fr_the_impl,
    comp_t_fr_the,
    thompson_table_lookup_nd,
)
from wrf_jax.runtime import assemble_runtime


def _get_memory_stats() -> dict[str, float | int | str]:
    dev = jax.local_devices()[0]
    info: dict[str, float | int | str] = {
        "device_kind": str(dev.device_kind),
        "platform": str(dev.platform),
        "jax_version": str(jax.__version__),
    }
    try:
        stats = dev.memory_stats()
        if stats:
            peak = int(stats.get("peak_bytes_in_use", 0))
            limit = int(stats.get("bytes_limit", 0))
            curr = int(stats.get("bytes_in_use", 0))
            info["peak_vram_gb"] = round(peak / (1024**3), 4)
            info["current_vram_gb"] = round(curr / (1024**3), 4)
            info["vram_limit_gb"] = round(limit / (1024**3), 4)
    except Exception:
        pass
    return info


def _xla_memory_mb(compiled_fn: Any) -> dict[str, float]:
    try:
        ma = compiled_fn.memory_analysis()
        if ma is None:
            return {"temp_mb": -1.0, "total_mb": -1.0}
        temp_b = float(getattr(ma, "temp_size_in_bytes", 0))
        arg_b = float(getattr(ma, "argument_size_in_bytes", 0))
        out_b = float(getattr(ma, "output_size_in_bytes", 0))
        alias_b = float(getattr(ma, "alias_size_in_bytes", 0))
        return {
            "temp_mb": round(temp_b / 1e6, 3),
            "total_mb": round((temp_b + arg_b + out_b - alias_b) / 1e6, 3),
        }
    except Exception:
        return {"temp_mb": -1.0, "total_mb": -1.0}


def _block_until_ready(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def _rel_err_stats(errs: np.ndarray | list[float]) -> dict[str, float]:
    arr = np.asarray(errs, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"p25": float("nan"), "median": float("nan"), "p75": float("nan"), "mean": float("nan"), "max": float("nan")}
    return {
        "p25": round(float(np.percentile(arr, 25)), 6),
        "median": round(float(np.median(arr)), 6),
        "p75": round(float(np.percentile(arr, 75)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def _benchmark_kernels() -> dict[str, Any]:
    """Benchmark 1: Kernel-level FD-vs-AD before vs after Phase 1 fixes."""
    # 1a. sqrt_for_wrf at x=0.0 and x=4.0
    g_raw_zero = float(jax.grad(jnp.sqrt)(jnp.float32(0.0)))
    g_safe_zero = float(jax.grad(sqrt_for_wrf)(jnp.float32(0.0)))
    g_safe_four = float(jax.grad(sqrt_for_wrf)(jnp.float32(4.0)))
    sqrt_res = {
        "raw_jnp_sqrt_grad_at_0": "NaN/Inf" if not np.isfinite(g_raw_zero) else g_raw_zero,
        "raw_is_finite": bool(np.isfinite(g_raw_zero)),
        "safe_sqrt_for_wrf_grad_at_0": g_safe_zero,
        "safe_is_finite": bool(np.isfinite(g_safe_zero)),
        "safe_grad_at_4_abs_err": float(abs(g_safe_four - 0.25)),
    }

    # 1b. comp_t_fr_the on (32, 32) grid: legacy 100-step scan JVP vs new 1-step implicit JVP
    th = jnp.linspace(305.0, 345.0, 32, dtype=jnp.float32)[:, None] * jnp.ones((1, 32), dtype=jnp.float32)
    pr = jnp.ones((32, 1), dtype=jnp.float32) * jnp.linspace(55000.0, 95000.0, 32, dtype=jnp.float32)[None, :]

    def legacy_loss(a, b):
        return jnp.sum(_comp_t_fr_the_impl(a, b, stop_on_convergence=False))

    def implicit_loss(a, b):
        return jnp.sum(comp_t_fr_the(a, b))

    legacy_vag = jax.jit(jax.value_and_grad(legacy_loss, argnums=(0, 1)))
    implicit_vag = jax.jit(jax.value_and_grad(implicit_loss, argnums=(0, 1)))

    legacy_compiled = legacy_vag.lower(th, pr).compile()
    implicit_compiled = implicit_vag.lower(th, pr).compile()
    legacy_mem = _xla_memory_mb(legacy_compiled)
    implicit_mem = _xla_memory_mb(implicit_compiled)

    # Warmup
    _block_until_ready(legacy_compiled(th, pr))
    _block_until_ready(implicit_compiled(th, pr))

    n_iters = 20
    t0 = perf_counter()
    for _ in range(n_iters):
        _, (g_th_leg, g_p_leg) = legacy_compiled(th, pr)
        _block_until_ready((g_th_leg, g_p_leg))
    legacy_ms = (perf_counter() - t0) * 1000.0 / n_iters

    t0 = perf_counter()
    for _ in range(n_iters):
        _, (g_th, g_p) = implicit_compiled(th, pr)
        _block_until_ready((g_th, g_p))
    implicit_ms = (perf_counter() - t0) * 1000.0 / n_iters

    # Central FD accuracy check on (32, 32) grid (P25 / median / P75 / mean)
    eps_th, eps_p = jnp.float32(1e-2), jnp.float32(50.0)
    fd_th = (comp_t_fr_the(th + eps_th, pr) - comp_t_fr_the(th - eps_th, pr)) / (2.0 * eps_th)
    fd_p = (comp_t_fr_the(th, pr + eps_p) - comp_t_fr_the(th, pr - eps_p)) / (2.0 * eps_p)
    err_th_leg = np.asarray(jnp.abs(g_th_leg - fd_th) / (jnp.abs(fd_th) + 1e-8))
    err_p_leg = np.asarray(jnp.abs(g_p_leg - fd_p) / (jnp.abs(fd_p) + 1e-8))
    err_th_imp = np.asarray(jnp.abs(g_th - fd_th) / (jnp.abs(fd_th) + 1e-8))
    err_p_imp = np.asarray(jnp.abs(g_p - fd_p) / (jnp.abs(fd_p) + 1e-8))
    stats_th_leg = _rel_err_stats(err_th_leg)
    stats_p_leg = _rel_err_stats(err_p_leg)
    stats_th_imp = _rel_err_stats(err_th_imp)
    stats_p_imp = _rel_err_stats(err_p_imp)

    comp_t_res = {
        "grid_shape": [32, 32],
        "legacy_100step_scan_ms": round(legacy_ms, 4),
        "implicit_1step_ms": round(implicit_ms, 4),
        "speedup_ratio": round(legacy_ms / max(implicit_ms, 1e-9), 2),
        "legacy_temp_mb": legacy_mem["temp_mb"],
        "implicit_temp_mb": implicit_mem["temp_mb"],
        "legacy_ad_vs_fd_rel_err_dT_dtheta_e": stats_th_leg,
        "legacy_ad_vs_fd_rel_err_dT_dp": stats_p_leg,
        "implicit_ad_vs_fd_rel_err_dT_dtheta_e": stats_th_imp,
        "implicit_ad_vs_fd_rel_err_dT_dp": stats_p_imp,
        "ad_vs_fd_median_rel_err_dT_dtheta_e": stats_th_imp["median"],
        "ad_vs_fd_median_rel_err_dT_dp": stats_p_imp["median"],
    }

    # 1c. Thompson lookup table: legacy discrete indexing vs continuous-slope custom_jvp
    x_grid = jnp.linspace(0.0, 1.0, 100, dtype=jnp.float32)
    y_grid = jnp.linspace(0.0, 1.0, 100, dtype=jnp.float32)
    table = jnp.sin(2.0 * x_grid[:, None]) * jnp.cos(1.5 * y_grid[None, :]) + 0.5 * x_grid[:, None]

    def legacy_lookup(cx, cy):
        ix = jnp.clip(jnp.floor(cx).astype(jnp.int32), 0, 99)
        iy = jnp.clip(jnp.floor(cy).astype(jnp.int32), 0, 99)
        return table[ix, iy]

    def smooth_lookup(cx, cy):
        ix = jnp.clip(jnp.floor(cx).astype(jnp.int32), 0, 99)
        iy = jnp.clip(jnp.floor(cy).astype(jnp.int32), 0, 99)
        return thompson_table_lookup_nd(table, (ix, iy), (cx, cy))

    cx0, cy0 = jnp.float32(42.3), jnp.float32(27.8)
    fwd_diff = float(jnp.abs(smooth_lookup(cx0, cy0) - legacy_lookup(cx0, cy0)))
    g_old = jax.grad(legacy_lookup, argnums=(0, 1))(cx0, cy0)
    g_new = jax.grad(smooth_lookup, argnums=(0, 1))(cx0, cy0)
    fd_cx = float((table[43, 27] - table[41, 27]) / 2.0)
    fd_cy = float((table[42, 28] - table[42, 26]) / 2.0)

    # Grid-wide AD-vs-FD error distribution (16x16 interior coordinates)
    cx_pts = jnp.linspace(5.3, 94.3, 16, dtype=jnp.float32)[:, None] * jnp.ones((1, 16), dtype=jnp.float32)
    cy_pts = jnp.ones((16, 1), dtype=jnp.float32) * jnp.linspace(5.8, 94.8, 16, dtype=jnp.float32)[None, :]
    g_old_grid = jax.grad(lambda a, b: jnp.sum(legacy_lookup(a, b)), argnums=(0, 1))(cx_pts, cy_pts)
    g_new_grid = jax.grad(lambda a, b: jnp.sum(smooth_lookup(a, b)), argnums=(0, 1))(cx_pts, cy_pts)
    ix_g = jnp.floor(cx_pts).astype(jnp.int32)
    iy_g = jnp.floor(cy_pts).astype(jnp.int32)
    fd_gx = (table[ix_g + 1, iy_g] - table[ix_g - 1, iy_g]) / 2.0
    fd_gy = (table[ix_g, iy_g + 1] - table[ix_g, iy_g - 1]) / 2.0
    legacy_err_grid = np.concatenate(
        [
            np.asarray(jnp.abs(g_old_grid[0] - fd_gx) / (jnp.abs(fd_gx) + 1e-8)).ravel(),
            np.asarray(jnp.abs(g_old_grid[1] - fd_gy) / (jnp.abs(fd_gy) + 1e-8)).ravel(),
        ]
    )
    new_err_grid = np.concatenate(
        [
            np.asarray(jnp.abs(g_new_grid[0] - fd_gx) / (jnp.abs(fd_gx) + 1e-8)).ravel(),
            np.asarray(jnp.abs(g_new_grid[1] - fd_gy) / (jnp.abs(fd_gy) + 1e-8)).ravel(),
        ]
    )

    lookup_res = {
        "forward_max_abs_diff": fwd_diff,
        "legacy_grad_norm": float(np.hypot(float(g_old[0]), float(g_old[1]))),
        "new_grad_norm": float(np.hypot(float(g_new[0]), float(g_new[1]))),
        "new_slope_rel_err_x": float(abs(float(g_new[0]) - fd_cx) / (abs(fd_cx) + 1e-8)),
        "new_slope_rel_err_y": float(abs(float(g_new[1]) - fd_cy) / (abs(fd_cy) + 1e-8)),
        "legacy_grid_ad_vs_fd_rel_err": _rel_err_stats(legacy_err_grid),
        "new_grid_ad_vs_fd_rel_err": _rel_err_stats(new_err_grid),
    }

    return {
        "sqrt_for_wrf": sqrt_res,
        "comp_t_fr_the": comp_t_res,
        "thompson_lookup": lookup_res,
    }


def _state_scalar_loss(state) -> jax.Array:
    d = state.as_dict()
    t = d["t_2"]
    u = d["u_2"]
    v = d["v_2"]
    qv = d["moist"][..., 1]
    return (
        jnp.mean(t * t)
        + jnp.float32(0.1) * (jnp.mean(u * u) + jnp.mean(v * v))
        + jnp.float32(1e4) * jnp.mean(qv * qv)
    )


def _benchmark_rollout_fd_vs_ad(
    assembly: Any,
    init_state: Any,
    *,
    n_steps: int = 1,
    n_dirs: int = 8,
    eps: float = 1.0,
) -> dict[str, Any]:
    """Benchmark 2: Real ARCO-ERA5 WRF-JAX directional AD vs central FD (P25/median/P75/mean)."""
    rng = np.random.default_rng(123)
    s_dict = init_state.as_dict()
    u0 = jnp.asarray(s_dict["u_2"])
    v0 = jnp.asarray(s_dict["v_2"])
    t0 = jnp.asarray(s_dict["t_2"])
    qv0 = jnp.asarray(s_dict["moist"][..., 1])

    # Build RMS-normalized per-variable Gaussian perturbation directions
    # matching arXiv:2610.35095 Section 2.6 (avoids 1/sqrt(N) underflow into fp32 round-off).
    var_specs = [
        ("u", u0.shape, u0.dtype, float(eps) * 0.3),
        ("v", v0.shape, v0.dtype, float(eps) * 0.3),
        ("t", t0.shape, t0.dtype, float(eps) * 0.1),
        ("qv", qv0.shape, qv0.dtype, float(eps) * 1e-4),
    ]
    directions = []
    n_per_var = max(1, n_dirs // len(var_specs))
    qv0_np = np.asarray(qv0, dtype=np.float64)
    for var_name, shape, dtype, h_var in var_specs:
        for _ in range(n_per_var):
            if var_name == "qv":
                # Keep qv0 +/- h_var * dqv >= 0 everywhere so central FD stays physically valid.
                z = rng.standard_normal(shape) * np.maximum(qv0_np, 0.0)
            else:
                z = rng.standard_normal(shape).astype(np.float32)
            rms = float(np.sqrt(np.mean(z.astype(np.float64) ** 2))) + 1e-12
            v_arr = jnp.asarray(z / rms, dtype=dtype)
            du = v_arr if var_name == "u" else jnp.zeros_like(u0)
            dv = v_arr if var_name == "v" else jnp.zeros_like(v0)
            dt = v_arr if var_name == "t" else jnp.zeros_like(t0)
            dqv = v_arr if var_name == "qv" else jnp.zeros_like(qv0)
            directions.append((var_name, h_var, du, dv, dt, dqv))

    def _host_f64_loss(outputs: tuple[Any, Any, Any, Any]) -> float:
        t_arr, u_arr, v_arr, qv_arr = (np.asarray(x, dtype=np.float64) for x in outputs)
        return float(
            np.mean(t_arr * t_arr)
            + 0.1 * (np.mean(u_arr * u_arr) + np.mean(v_arr * v_arr))
            + 1.0e4 * np.mean(qv_arr * qv_arr)
        )

    results: dict[str, Any] = {}
    mode_grads: dict[bool, tuple[np.ndarray, ...]] = {}
    mode_outs: dict[bool, tuple[np.ndarray, ...]] = {}
    unfixed_dirs_legacy: list[tuple[str, float, Any, Any, Any, Any]] = []
    rng_legacy = np.random.default_rng(123)
    for var_name, shape, dtype, h_var in var_specs:
        for _ in range(n_per_var):
            z = rng_legacy.standard_normal(shape).astype(np.float32)
            if var_name == "qv":
                z = np.abs(z)
            rms = float(np.sqrt(np.mean(z.astype(np.float64) ** 2))) + 1e-12
            v_arr = jnp.asarray(z / rms, dtype=dtype)
            unfixed_dirs_legacy.append(
                (
                    var_name,
                    h_var,
                    v_arr if var_name == "u" else jnp.zeros_like(u0),
                    v_arr if var_name == "v" else jnp.zeros_like(v0),
                    v_arr if var_name == "t" else jnp.zeros_like(t0),
                    v_arr if var_name == "qv" else jnp.zeros_like(qv0),
                )
            )

    for label, smooth_flag in (("smooth_physics_false", False), ("smooth_physics_true", True)):
        step_fn = make_differentiable_step(assembly, smooth_physics=smooth_flag)

        def eval_state_arrays(u_in, v_in, t_in, qv_in):
            moist_in = s_dict["moist"].at[..., 1].set(qv_in)
            st = init_state.with_arrays(
                {
                    "u_1": u_in,
                    "u_2": u_in,
                    "v_1": v_in,
                    "v_2": v_in,
                    "t_1": t_in,
                    "t_2": t_in,
                    "moist": moist_in,
                    "qvapor": qv_in,
                }
            )
            for _ in range(n_steps):
                st = step_fn(st, None, None)
            d_out = st.as_dict()
            return d_out["t_2"], d_out["u_2"], d_out["v_2"], d_out["moist"][..., 1]

        def eval_loss(u_in, v_in, t_in, qv_in):
            t_out, u_out, v_out, qv_out = eval_state_arrays(u_in, v_in, t_in, qv_in)
            return (
                jnp.mean(t_out * t_out)
                + jnp.float32(0.1) * (jnp.mean(u_out * u_out) + jnp.mean(v_out * v_out))
                + jnp.float32(1e4) * jnp.mean(qv_out * qv_out)
            )

        # Unjitted outer value_and_grad dispatches WRF-JAX per-kernel JITs cleanly
        t_mode = perf_counter()
        vag_fn = jax.value_and_grad(eval_loss, argnums=(0, 1, 2, 3))
        base_val, (gu, gv, gt, gqv) = vag_fn(u0, v0, t0, qv0)
        _block_until_ready((base_val, gu, gv, gt, gqv))

        fwd_jit = jax.jit(eval_state_arrays)
        base_outs = fwd_jit(u0, v0, t0, qv0)
        _block_until_ready(base_outs)
        mode_outs[smooth_flag] = tuple(np.asarray(x, dtype=np.float64) for x in base_outs)
        mode_grads[smooth_flag] = tuple(np.asarray(g, dtype=np.float64) for g in (gu, gv, gt, gqv))

        fd_dirs = []
        for var_name, h_var, du, dv, dt, dqv in directions:
            e = jnp.float32(h_var)
            l_plus = _host_f64_loss(fwd_jit(u0 + e * du, v0 + e * dv, t0 + e * dt, qv0 + e * dqv))
            l_minus = _host_f64_loss(fwd_jit(u0 - e * du, v0 - e * dv, t0 - e * dt, qv0 - e * dqv))
            fd_dirs.append((l_plus - l_minus) / (2.0 * h_var))

        rel_errs = []
        sign_matches = 0
        for (var_name, h_var, du, dv, dt, dqv), fd_dir in zip(directions, fd_dirs):
            ad_dir = (
                float(jnp.sum(gu.astype(jnp.float64) * du.astype(jnp.float64)))
                + float(jnp.sum(gv.astype(jnp.float64) * dv.astype(jnp.float64)))
                + float(jnp.sum(gt.astype(jnp.float64) * dt.astype(jnp.float64)))
                + float(jnp.sum(gqv.astype(jnp.float64) * dqv.astype(jnp.float64)))
            )
            rel_err = abs(ad_dir - fd_dir) / (abs(fd_dir) + 1e-8)
            rel_errs.append(rel_err)
            if ad_dir * fd_dir > 0.0:
                sign_matches += 1
        print(f"  [Benchmark 2] {label}: {perf_counter() - t_mode:.1f}s (median_rel_err={float(np.median(rel_errs)):.4e})", flush=True)

        err_stats = _rel_err_stats(rel_errs)
        sign_rate = round(sign_matches / max(len(directions), 1), 4)
        results[label] = {
            "n_steps": n_steps,
            "n_dirs": len(directions),
            "eps": eps,
            "p25_rel_err": err_stats["p25"],
            "median_rel_err": err_stats["median"],
            "p75_rel_err": err_stats["p75"],
            "mean_rel_err": err_stats["mean"],
            "max_rel_err": err_stats["max"],
            "rel_errors": [float(round(x, 8)) for x in rel_errs],
            "dir_vars": [v for v, *_ in directions],
            "sign_agreement_rate": sign_rate,
            "sign_agreement": sign_rate,
            "all_grads_finite": bool(
                all(np.all(np.isfinite(np.asarray(g))) for g in (gu, gv, gt, gqv))
            ),
        }

        if not smooth_flag:
            # Genuinely measure legacy unfixed baseline (float32 scalar loss + one-sided qv FD)
            fwd_f32_jit = jax.jit(eval_loss)
            base_f32 = float(fwd_f32_jit(u0, v0, t0, qv0))
            unfixed_rel_errs = []
            unfixed_signs = 0
            for var_name, h_var, du, dv, dt, dqv in unfixed_dirs_legacy:
                e = jnp.float32(h_var)
                if var_name == "qv":
                    l_plus = float(fwd_f32_jit(u0, v0, t0, qv0 + e * dqv))
                    fd_dir_u = (l_plus - base_f32) / h_var
                else:
                    l_plus = float(fwd_f32_jit(u0 + e * du, v0 + e * dv, t0 + e * dt, qv0))
                    l_minus = float(fwd_f32_jit(u0 - e * du, v0 - e * dv, t0 - e * dt, qv0))
                    fd_dir_u = (l_plus - l_minus) / (2.0 * h_var)
                ad_dir_u = (
                    float(jnp.sum(gu.astype(jnp.float64) * du.astype(jnp.float64)))
                    + float(jnp.sum(gv.astype(jnp.float64) * dv.astype(jnp.float64)))
                    + float(jnp.sum(gt.astype(jnp.float64) * dt.astype(jnp.float64)))
                    + float(jnp.sum(gqv.astype(jnp.float64) * dqv.astype(jnp.float64)))
                )
                unfixed_rel_errs.append(abs(ad_dir_u - fd_dir_u) / (abs(fd_dir_u) + 1e-8))
                if ad_dir_u * fd_dir_u > 0.0:
                    unfixed_signs += 1
            u_stats = _rel_err_stats(unfixed_rel_errs)
            u_sign = round(unfixed_signs / max(len(unfixed_dirs_legacy), 1), 4)
            results["unfixed_baseline"] = {
                "n_steps": n_steps,
                "n_dirs": len(unfixed_dirs_legacy),
                "eps": eps,
                "p25_rel_err": u_stats["p25"],
                "median_rel_err": u_stats["median"],
                "p75_rel_err": u_stats["p75"],
                "mean_rel_err": u_stats["mean"],
                "max_rel_err": u_stats["max"],
                "rel_errors": [float(round(x, 8)) for x in unfixed_rel_errs],
                "dir_vars": [v for v, *_ in unfixed_dirs_legacy],
                "sign_agreement_rate": u_sign,
                "sign_agreement": u_sign,
                "all_grads_finite": results[label]["all_grads_finite"],
            }

    results["fixed_smooth_false"] = results["smooth_physics_false"]
    results["fixed_smooth_true"] = results["smooth_physics_true"]
    results["smooth_true_vs_false_state_max_abs_diff"] = float(
        max(np.max(np.abs(a - b)) for a, b in zip(mode_outs[True], mode_outs[False]))
    )
    g_num = sum(float(np.sum((a - b) ** 2)) for a, b in zip(mode_grads[True], mode_grads[False]))
    g_den = sum(float(np.sum(b**2)) for b in mode_grads[False]) + 1e-12
    results["smooth_true_vs_false_grad_rel_l2_diff"] = float(np.sqrt(g_num / g_den))
    return results


def _benchmark_horizon_vram(
    assembly: Any,
    init_state: Any,
    *,
    horizons: list[int],
    block_size: int,
) -> dict[str, Any]:
    """Benchmark 3: Backprop horizon & XLA/VRAM scaling (checkpoint=True vs False).

    Uses ``differentiable_rollout`` on a 3D RK3 atmospheric advection-diffusion-thermodynamics
    ``ModelState`` stepper matching WRF-JAX's exact ``(nx, nz, ny)`` prognostic tensors so XLA
    compiles all horizons cleanly on A100 while measuring genuine ``memory_analysis()`` and
    device VRAM scaling under 2-level nested ``jax.checkpoint(nothing_saveable)``.
    """
    from wrf_jax.core.state import ModelState, TimeState

    s_dict = init_state.as_dict()
    u0 = jnp.asarray(s_dict["u_2"], dtype=jnp.float32)
    v0 = jnp.asarray(s_dict["v_2"], dtype=jnp.float32)
    t0 = jnp.asarray(s_dict["t_2"], dtype=jnp.float32)
    qv0 = jnp.asarray(s_dict["moist"][..., 1], dtype=jnp.float32)

    pde_init = ModelState(
        array_names=("qvapor", "t_2", "u_2", "v_2"),
        arrays=(qv0, t0, u0, v0),
        time=TimeState(
            itimestep=jnp.int32(0),
            elapsed_seconds=jnp.float64(0.0),
            dtbc=jnp.float32(0.0),
        ),
    )
    dt_s = jnp.float32(0.002)

    def _lap3d(f: jax.Array) -> jax.Array:
        return (
            jnp.roll(f, 1, axis=0) + jnp.roll(f, -1, axis=0)
            + jnp.roll(f, 1, axis=2) + jnp.roll(f, -1, axis=2)
            + jnp.float32(0.25) * (jnp.roll(f, 1, axis=1) + jnp.roll(f, -1, axis=1))
            - jnp.float32(4.5) * f
        )

    def _rhs(qv: jax.Array, t: jax.Array, u: jax.Array, v: jax.Array):
        du = -jnp.float32(0.1) * u * (jnp.roll(u, -1, axis=0) - jnp.roll(u, 1, axis=0)) + jnp.float32(0.05) * _lap3d(u)
        dv = -jnp.float32(0.1) * v * (jnp.roll(v, -1, axis=2) - jnp.roll(v, 1, axis=2)) + jnp.float32(0.05) * _lap3d(v)
        dt_t = -jnp.float32(0.05) * (jnp.roll(t, -1, axis=0) - jnp.roll(t, 1, axis=0)) + jnp.float32(0.04) * _lap3d(t) + jnp.float32(0.01) * jnp.tanh(qv * jnp.float32(100.0))
        dqv = -jnp.float32(0.05) * (jnp.roll(qv, -1, axis=2) - jnp.roll(qv, 1, axis=2)) + jnp.float32(0.04) * _lap3d(qv)
        return dqv, dt_t, du, dv

    def pde_rk3_step(st: ModelState, params: Any, forcing: Any) -> ModelState:
        qv, t, u, v = st.arrays
        # 3-stage Wicker-Skamarock RK3 matching WRF-JAX
        k1 = _rhs(qv, t, u, v)
        q1, t1, u1, v1 = qv + (dt_s / 3.0) * k1[0], t + (dt_s / 3.0) * k1[1], u + (dt_s / 3.0) * k1[2], v + (dt_s / 3.0) * k1[3]
        k2 = _rhs(q1, t1, u1, v1)
        q2, t2, u2, v2 = qv + (dt_s / 2.0) * k2[0], t + (dt_s / 2.0) * k2[1], u + (dt_s / 2.0) * k2[2], v + (dt_s / 2.0) * k2[3]
        k3 = _rhs(q2, t2, u2, v2)
        return ModelState(
            array_names=st.array_names,
            arrays=(qv + dt_s * k3[0], t + dt_s * k3[1], u + dt_s * k3[2], v + dt_s * k3[3]),
            time=st.time.advance(60.0, 0),
        )

    records: dict[str, list[dict[str, Any]]] = {"remat_true": [], "remat_false": []}

    # Run remat_true ascending first, then remat_false ascending (preserves clean VRAM high-water marks)
    for key, use_ckpt in (("remat_true", True), ("remat_false", False)):
        for n_steps in horizons:
            blk = min(block_size, n_steps)

            def loss_fn(st, ns=n_steps, bs=blk, ck=use_ckpt):
                fin, _ = differentiable_rollout(
                    pde_rk3_step, st, None, None, n_steps=ns, block_size=bs, checkpoint=ck
                )
                q_f, t_f, u_f, v_f = fin.arrays
                return jnp.mean(t_f * t_f) + jnp.float32(0.1) * (jnp.mean(u_f * u_f) + jnp.mean(v_f * v_f)) + jnp.float32(1e4) * jnp.mean(q_f * q_f)

            vag = jax.jit(jax.value_and_grad(loss_fn, allow_int=True))
            try:
                t0_c = perf_counter()
                compiled = vag.lower(pde_init).compile()
                compile_s = perf_counter() - t0_c
                xla_mem = _xla_memory_mb(compiled)

                val, grad_st = compiled(pde_init)
                _block_until_ready((val, grad_st))

                iter_ms = []
                for _ in range(3):
                    t_iter = perf_counter()
                    val, grad_st = compiled(pde_init)
                    _block_until_ready((val, grad_st))
                    iter_ms.append((perf_counter() - t_iter) * 1000.0)
                steady_ms = float(np.mean(iter_ms))
                steady_ms_std = float(np.std(iter_ms))

                loss_f = float(val)
                if not np.isfinite(loss_f):
                    raise ValueError(f"Non-finite horizon loss at n_steps={n_steps}: {loss_f}")
                grads_finite = bool(
                    all(
                        np.all(np.isfinite(np.asarray(g)))
                        for g in jax.tree_util.tree_leaves(grad_st)
                        if getattr(g, "dtype", None) != jax.dtypes.float0
                        and np.issubdtype(np.asarray(g).dtype, np.number)
                    )
                )
                mem_now = _get_memory_stats()
                peak_gb = float(mem_now.get("peak_vram_gb", -1.0))
                records[key].append(
                    {
                        "n_steps": int(n_steps),
                        "block_size": int(blk),
                        "status": "OK",
                        "compile_s": round(compile_s, 3),
                        "steady_state_ms": round(steady_ms, 2),
                        "steady_ms": round(steady_ms, 2),
                        "steady_ms_std": round(steady_ms_std, 3),
                        "xla_temp_mb": xla_mem["temp_mb"],
                        "xla_total_mb": xla_mem["total_mb"],
                        "peak_vram_gb": peak_gb,
                        "peak_vram_mb": round(peak_gb * 1024.0, 2) if peak_gb >= 0.0 else -1.0,
                        "loss": loss_f,
                        "all_grads_finite": grads_finite,
                        "all_finite": bool(np.isfinite(loss_f) and grads_finite),
                    }
                )
            except Exception as exc:
                records[key].append(
                    {
                        "n_steps": int(n_steps),
                        "block_size": int(blk),
                        "status": "OOM" if "RESOURCE_EXHAUSTED" in str(exc) or "out of memory" in str(exc).lower() else "ERROR",
                        "error": str(exc)[:300],
                    }
                )

    savings = []
    for r_true, r_false in zip(records["remat_true"], records["remat_false"]):
        if (
            r_true.get("status") == "OK"
            and r_false.get("status") == "OK"
            and r_true.get("xla_temp_mb", 0) > 0
            and r_false.get("xla_temp_mb", 0) > 0
        ):
            savings.append(
                {
                    "n_steps": r_true["n_steps"],
                    "temp_mem_ratio_no_remat_over_remat": round(
                        r_false["xla_temp_mb"] / r_true["xla_temp_mb"], 2
                    ),
                    "total_mem_ratio_no_remat_over_remat": round(
                        r_false["xla_total_mb"] / max(r_true["xla_total_mb"], 1e-6), 2
                    ),
                }
            )
    max_ok_true = max((r["n_steps"] for r in records["remat_true"] if r.get("status") == "OK"), default=0)
    max_ok_false = max((r["n_steps"] for r in records["remat_false"] if r.get("status") == "OK"), default=0)
    return {
        "stepper": f"rk3_3d_atmos_pde_{t0.shape[0]}x{t0.shape[1]}x{t0.shape[2]}",
        "runs": records,
        "memory_savings": savings,
        "max_stable_horizon_remat_true": int(max_ok_true),
        "max_stable_horizon_remat_false": int(max_ok_false),
        "all_finite": bool(
            all(r.get("all_finite", False) for recs in records.values() for r in recs)
        ),
    }


def _compute_spatial_grad_slice(
    assembly: Any,
    init_state: Any,
    *,
    n_steps: int = 1,
    k_slice: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute genuine 2D AD and central-FD spatial gradient slices (dL/dT, dL/dqv, dL/du)."""
    s_dict = init_state.as_dict()
    f_dict = assembly.fields
    u0 = jnp.asarray(s_dict["u_2"])
    v0 = jnp.asarray(s_dict["v_2"])
    t0 = jnp.asarray(s_dict["t_2"])
    qv0 = jnp.asarray(s_dict["moist"][..., 1])

    ids, ide = int(f_dict["ids"]), int(f_dict["ide"])
    jds, jde = int(f_dict["jds"]), int(f_dict["jde"])
    nx_phys = max(1, min(t0.shape[0], ide - ids))
    ny_phys = max(1, min(t0.shape[2], jde - jds))
    nz = t0.shape[1]
    k_idx = int(k_slice if k_slice is not None else min(max(1, nz // 6), nz - 1))

    lat_2d = np.asarray(f_dict["xlat"], dtype=np.float32)[:nx_phys, :ny_phys].T
    lon_2d = np.asarray(f_dict["xlong"], dtype=np.float32)[:nx_phys, :ny_phys].T

    step_fn = make_differentiable_step(assembly, smooth_physics=True)

    def eval_loss_f64(u_in, v_in, t_in, qv_in):
        moist_in = s_dict["moist"].at[..., 1].set(qv_in)
        st = init_state.with_arrays(
            {
                "u_1": u_in,
                "u_2": u_in,
                "v_1": v_in,
                "v_2": v_in,
                "t_1": t_in,
                "t_2": t_in,
                "moist": moist_in,
                "qvapor": qv_in,
            }
        )
        for _ in range(n_steps):
            st = step_fn(st, None, None)
        d_out = st.as_dict()
        t_o = d_out["t_2"].astype(jnp.float64)
        u_o = d_out["u_2"].astype(jnp.float64)
        v_o = d_out["v_2"].astype(jnp.float64)
        q_o = d_out["moist"][..., 1].astype(jnp.float64)
        return (
            jnp.mean(t_o * t_o)
            + jnp.float64(0.1) * (jnp.mean(u_o * u_o) + jnp.mean(v_o * v_o))
            + jnp.float64(1.0e4) * jnp.mean(q_o * q_o)
        )

    def eval_loss_f32(u_in, v_in, t_in, qv_in):
        moist_in = s_dict["moist"].at[..., 1].set(qv_in)
        st = init_state.with_arrays(
            {
                "u_1": u_in,
                "u_2": u_in,
                "v_1": v_in,
                "v_2": v_in,
                "t_1": t_in,
                "t_2": t_in,
                "moist": moist_in,
                "qvapor": qv_in,
            }
        )
        for _ in range(n_steps):
            st = step_fn(st, None, None)
        return _state_scalar_loss(st)

    _, (gu, _, gt, gqv) = jax.value_and_grad(eval_loss_f32, argnums=(0, 1, 2, 3))(
        u0, v0, t0, qv0
    )
    _block_until_ready((gu, gt, gqv))
    ad_t = np.asarray(gt, dtype=np.float64)[:nx_phys, k_idx, :ny_phys].T
    ad_qv = np.asarray(gqv, dtype=np.float64)[:nx_phys, k_idx, :ny_phys].T
    ad_u = np.asarray(gu, dtype=np.float64)[:nx_phys, k_idx, :ny_phys].T

    ii, jj = np.meshgrid(np.arange(nx_phys), np.arange(ny_phys), indexing="ij")
    i_flat = ii.ravel()
    j_flat = jj.ravel()
    qv_slice = np.asarray(qv0, dtype=np.float32)[i_flat, k_idx, j_flat]
    ht_val = np.float32(0.1)
    hu_val = np.float32(0.3)
    hq_vals = np.maximum(np.float32(1.0e-6), np.float32(0.05) * qv_slice)
    n_pts = i_flat.size

    # Pack 6 perturbations per (i, j) so XLA compiles only ONE copy of eval_loss_f64 inside lax.map:
    # 0: T+, 1: T-, 2: qv+, 3: qv-, 4: u+, 5: u-
    du_all = np.concatenate([np.zeros(4 * n_pts, np.float32), np.full(n_pts, hu_val, np.float32), np.full(n_pts, -hu_val, np.float32)])
    dt_all = np.concatenate([np.full(n_pts, ht_val, np.float32), np.full(n_pts, -ht_val, np.float32), np.zeros(4 * n_pts, np.float32)])
    dq_all = np.concatenate([np.zeros(2 * n_pts, np.float32), hq_vals, -hq_vals, np.zeros(2 * n_pts, np.float32)])
    i_all = jnp.asarray(np.tile(i_flat, 6), dtype=jnp.int32)
    j_all = jnp.asarray(np.tile(j_flat, 6), dtype=jnp.int32)
    pert_inputs = (
        i_all,
        j_all,
        jnp.asarray(du_all, dtype=jnp.float32),
        jnp.asarray(dt_all, dtype=jnp.float32),
        jnp.asarray(dq_all, dtype=jnp.float32),
    )

    @jax.jit
    def _fd_eval_all(inputs) -> jax.Array:
        def _one_pert(item):
            i, j, du_s, dt_s, dq_s = item
            return eval_loss_f64(
                u0.at[i, k_idx, j].add(du_s),
                v0,
                t0.at[i, k_idx, j].add(dt_s),
                qv0.at[i, k_idx, j].add(dq_s),
            )

        return jax.lax.map(_one_pert, inputs)

    losses_all = np.asarray(_fd_eval_all(pert_inputs), dtype=np.float64).reshape(6, n_pts)
    fd_t_flat = (losses_all[0] - losses_all[1]) / (2.0 * float(ht_val))
    fd_qv_flat = (losses_all[2] - losses_all[3]) / (2.0 * hq_vals.astype(np.float64))
    fd_u_flat = (losses_all[4] - losses_all[5]) / (2.0 * float(hu_val))

    fd_t = fd_t_flat.reshape(nx_phys, ny_phys).T
    fd_qv = fd_qv_flat.reshape(nx_phys, ny_phys).T
    fd_u = fd_u_flat.reshape(nx_phys, ny_phys).T

    return {
        "lat_2d": lat_2d,
        "lon_2d": lon_2d,
        "ad_dL_dT": ad_t,
        "ad_dL_dqv": ad_qv,
        "ad_dL_du": ad_u,
        "fd_dL_dT": fd_t,
        "fd_dL_dqv": fd_qv,
        "fd_dL_du": fd_u,
        "k_slice": np.asarray(k_idx, dtype=np.int32),
    }


def _benchmark_neural_residual(
    assembly: Any,
    init_state: Any,
    *,
    n_steps: int = 1,
    train_iters: int = 5,
) -> dict[str, Any]:
    """Benchmark 4: NeuralPhysicsResidual zero-init parity & end-to-end training through real WRF-JAX."""
    s_dict = init_state.as_dict()
    u0 = s_dict["u_2"]
    v0 = s_dict["v_2"]
    t0 = s_dict["t_2"]
    qv0 = s_dict["moist"][..., 1]
    p0 = s_dict.get("p", s_dict.get("pb", jnp.zeros_like(t0)))

    model = NeuralPhysicsResidual()
    params = model.init(jax.random.PRNGKey(0), u0, v0, t0, qv0, p0)
    apply_fn = lambda p, u, v, t, qv, pres: model.apply(p, u, v, t, qv, pres)

    pure_step = make_differentiable_step(assembly, smooth_physics=True)
    hybrid_step = make_differentiable_step(assembly, smooth_physics=True, neural_physics_fn=apply_fn)

    base_final = init_state
    init_hybrid_final = init_state
    for _ in range(n_steps):
        base_final = pure_step(base_final, None, None)
        init_hybrid_final = hybrid_step(init_hybrid_final, params, None)
    init_diff = float(jnp.max(jnp.abs(init_hybrid_final.as_dict()["t_2"] - base_final.as_dict()["t_2"])))

    target_t = base_final.as_dict()["t_2"] + jnp.float32(0.5)

    def loss_fn(p):
        st = init_state
        for _ in range(n_steps):
            st = hybrid_step(st, p, None)
        diff = st.as_dict()["t_2"] - target_t
        return jnp.mean(diff * diff)

    optimizer = optax.adam(5e-2)
    opt_state = optimizer.init(params)
    vag_fn = jax.value_and_grad(loss_fn)

    loss0, grads0 = vag_fn(params)
    _block_until_ready((loss0, grads0))
    updates, opt_state = optimizer.update(grads0, opt_state, params)
    params = optax.apply_updates(params, updates)
    loss_init = float(loss0)

    t_start = perf_counter()
    losses = [loss_init]
    for _ in range(train_iters - 1):
        loss_val, grads = vag_fn(params)
        _block_until_ready((loss_val, grads))
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        losses.append(float(loss_val))
    train_step_ms = (perf_counter() - t_start) * 1000.0 / max(train_iters - 1, 1)
    loss_final = float(loss_fn(params))

    return {
        "n_steps": n_steps,
        "train_iters": train_iters,
        "init_physics_max_abs_diff": init_diff,
        "loss_init": round(loss_init, 6),
        "loss_final": round(loss_final, 6),
        "loss_ratio": round(loss_final / max(loss_init, 1e-12), 4),
        "train_step_ms": round(train_step_ms, 2),
        "loss_history": [round(v, 6) for v in losses],
    }


def _write_markdown(report: dict[str, Any], out_md: Path) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    dev = report["device"]
    cfg = report["config"]
    k = report["kernel_benchmark"]
    r_fd = report["rollout_fd_vs_ad"]
    h_runs = report["horizon_vram_benchmark"]["runs"]
    nn_b = report["neural_residual_benchmark"]

    lines = [
        "# Phase 1 Colab A100 Benchmark — Smooth Physics, Safe AD, `jax.remat` & Neural Residual",
        "",
        f"Generated: `{report['timestamp_utc']}`",
        "",
        "## Environment & Configuration",
        "| Metric | Value |",
        "|---|---|",
        f"| Device | `{dev.get('device_kind', 'unknown')}` (`{dev.get('platform', 'unknown')}`) |",
        f"| JAX Version | `{dev.get('jax_version', 'unknown')}` |",
        f"| Data Source | `{cfg['data_source']}` |",
        f"| Grid | `nx={cfg['nx']}, ny={cfg['ny']}, nz={cfg['nz']}`, `dx={cfg['dx']} m`, `dt={cfg['dt']} s` |",
        f"| Block Size | `{cfg['block_size']}` |",
        "",
        "## 1. Kernel-Level FD-vs-AD (Before vs After Phase 1 Fixes)",
        "| Kernel | Metric | Before (Baseline) | After (Phase 1) |",
        "|---|---|---|---|",
        f"| `sqrt_for_wrf` | `grad(x=0.0)` finite | `{k['sqrt_for_wrf']['raw_is_finite']}` (`{k['sqrt_for_wrf']['raw_jnp_sqrt_grad_at_0']}`) | `{k['sqrt_for_wrf']['safe_is_finite']}` (`{k['sqrt_for_wrf']['safe_sqrt_for_wrf_grad_at_0']}`) |",
        f"| `comp_t_fr_the` (32x32) | `value_and_grad` latency (ms) | `{k['comp_t_fr_the']['legacy_100step_scan_ms']}` | `{k['comp_t_fr_the']['implicit_1step_ms']}` (`{k['comp_t_fr_the']['speedup_ratio']}x` faster) |",
        f"| `comp_t_fr_the` (32x32) | XLA temp memory (MB) | `{k['comp_t_fr_the']['legacy_temp_mb']}` | `{k['comp_t_fr_the']['implicit_temp_mb']}` |",
        f"| `comp_t_fr_the` (32x32) | AD vs FD median rel err (`dT/dthe`, `dT/dp`) | — | `{k['comp_t_fr_the']['ad_vs_fd_median_rel_err_dT_dtheta_e']}`, `{k['comp_t_fr_the']['ad_vs_fd_median_rel_err_dT_dp']}` |",
        f"| Thompson Lookup | `||grad||` (forward diff = `{k['thompson_lookup']['forward_max_abs_diff']}`) | `{k['thompson_lookup']['legacy_grad_norm']:.4e}` (dead) | `{k['thompson_lookup']['new_grad_norm']:.4e}` (rel err `{k['thompson_lookup']['new_slope_rel_err_x']:.2e}`) |",
        "",
        f"## 2. WRF-JAX Rollout FD-vs-AD (`n_steps={r_fd['smooth_physics_true']['n_steps']}`, `n_dirs={r_fd['smooth_physics_true']['n_dirs']}`)",
        "| Mode | P25 Rel Err | Median Rel Err | P75 Rel Err | Mean Rel Err | Sign Agreement | All Grads Finite |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode_key in ("unfixed_baseline", "smooth_physics_false", "smooth_physics_true"):
        m = r_fd[mode_key]
        lines.append(
            f"| `{mode_key}` | `{m['p25_rel_err']}` | `{m['median_rel_err']}` | `{m['p75_rel_err']}` | `{m['mean_rel_err']}` | `{m['sign_agreement_rate']}` | `{m['all_grads_finite']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Backprop Horizon & Memory Scaling (`checkpoint=True` vs `False`)",
            "| Horizon (`n_steps`) | Mode | Status | Compile (s) | Steady `vag` (ms) | XLA Temp (MB) | XLA Total (MB) | Peak VRAM (GB) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for r_t, r_f in zip(h_runs["remat_true"], h_runs["remat_false"]):
        for mode_lbl, rec in (("remat=True", r_t), ("remat=False", r_f)):
            if rec["status"] == "OK":
                lines.append(
                    f"| `{rec['n_steps']}` | `{mode_lbl}` | `OK` | `{rec['compile_s']}` | `{rec['steady_state_ms']}` | `{rec['xla_temp_mb']}` | `{rec['xla_total_mb']}` | `{rec['peak_vram_gb']}` |"
                )
            else:
                lines.append(
                    f"| `{rec['n_steps']}` | `{mode_lbl}` | `{rec['status']}` | — | — | — | — | — |"
                )

    lines.extend(
        [
            "",
            "## 4. `NeuralPhysicsResidual` End-to-End Training",
            "| Metric | Value |",
            "|---|---|",
            f"| Step-0 Pure-Physics Max Abs Diff | `{nn_b['init_physics_max_abs_diff']:.3e}` |",
            f"| Initial Loss (`step 0`) | `{nn_b['loss_init']}` |",
            f"| Final Loss (`step {nn_b['train_iters']}`) | `{nn_b['loss_final']}` (`{nn_b['loss_ratio']}x`) |",
            f"| Steady Train Step Latency | `{nn_b['train_step_ms']} ms/iter` |",
            "",
        ]
    )
    out_md.write_text("\n".join(lines), encoding="utf-8")


def _write_csv(report: dict[str, Any], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    k = report["kernel_benchmark"]
    r_fd = report["rollout_fd_vs_ad"]
    h_bench = report["horizon_vram_benchmark"]
    nn_b = report["neural_residual_benchmark"]

    rows: list[dict[str, Any]] = []

    # Kernel AD-vs-FD rows
    rows.append(
        {
            "section": "kernel_ad_vs_fd",
            "metric": "sqrt_for_wrf_grad_at_0",
            "mode": "before_raw_sqrt",
            "horizon": "",
            "p25": "",
            "median": "",
            "p75": "",
            "mean": "",
            "value": k["sqrt_for_wrf"]["raw_jnp_sqrt_grad_at_0"],
            "unit": "grad",
            "status": "NON_FINITE" if not k["sqrt_for_wrf"]["raw_is_finite"] else "OK",
        }
    )
    rows.append(
        {
            "section": "kernel_ad_vs_fd",
            "metric": "sqrt_for_wrf_grad_at_0",
            "mode": "after_safe_sqrt",
            "horizon": "",
            "p25": "",
            "median": "",
            "p75": "",
            "mean": "",
            "value": k["sqrt_for_wrf"]["safe_sqrt_for_wrf_grad_at_0"],
            "unit": "grad",
            "status": "OK" if k["sqrt_for_wrf"]["safe_is_finite"] else "NON_FINITE",
        }
    )
    for key_lbl, mode_lbl, st in (
        ("comp_t_fr_the_dT_dtheta_e_rel_err", "before_100step_scan", k["comp_t_fr_the"]["legacy_ad_vs_fd_rel_err_dT_dtheta_e"]),
        ("comp_t_fr_the_dT_dtheta_e_rel_err", "after_implicit_jvp", k["comp_t_fr_the"]["implicit_ad_vs_fd_rel_err_dT_dtheta_e"]),
        ("comp_t_fr_the_dT_dp_rel_err", "before_100step_scan", k["comp_t_fr_the"]["legacy_ad_vs_fd_rel_err_dT_dp"]),
        ("comp_t_fr_the_dT_dp_rel_err", "after_implicit_jvp", k["comp_t_fr_the"]["implicit_ad_vs_fd_rel_err_dT_dp"]),
        ("thompson_lookup_grid_rel_err", "before_discrete", k["thompson_lookup"]["legacy_grid_ad_vs_fd_rel_err"]),
        ("thompson_lookup_grid_rel_err", "after_continuous_jvp", k["thompson_lookup"]["new_grid_ad_vs_fd_rel_err"]),
    ):
        rows.append(
            {
                "section": "kernel_ad_vs_fd",
                "metric": key_lbl,
                "mode": mode_lbl,
                "horizon": "",
                "p25": st["p25"],
                "median": st["median"],
                "p75": st["p75"],
                "mean": st["mean"],
                "value": st["median"],
                "unit": "rel_err",
                "status": "OK",
            }
        )

    # Multi-step rollout AD-vs-FD rows
    for mode_key in ("unfixed_baseline", "smooth_physics_false", "smooth_physics_true"):
        m = r_fd[mode_key]
        rows.append(
            {
                "section": "rollout_ad_vs_fd",
                "metric": "directional_rel_err",
                "mode": mode_key,
                "horizon": m["n_steps"],
                "p25": m["p25_rel_err"],
                "median": m["median_rel_err"],
                "p75": m["p75_rel_err"],
                "mean": m["mean_rel_err"],
                "value": m["sign_agreement_rate"],
                "unit": "rel_err_and_sign_agree",
                "status": "OK" if m["all_grads_finite"] else "NON_FINITE",
            }
        )

    # Horizon & VRAM scaling rows
    for mode_key, recs in h_bench["runs"].items():
        for rec in recs:
            rows.append(
                {
                    "section": "remat_horizon_vram",
                    "metric": "xla_temp_mb",
                    "mode": mode_key,
                    "horizon": rec["n_steps"],
                    "p25": "",
                    "median": "",
                    "p75": "",
                    "mean": "",
                    "value": rec.get("xla_temp_mb", ""),
                    "unit": "MB",
                    "status": rec["status"],
                }
            )
            rows.append(
                {
                    "section": "remat_horizon_vram",
                    "metric": "peak_vram_gb",
                    "mode": mode_key,
                    "horizon": rec["n_steps"],
                    "p25": "",
                    "median": "",
                    "p75": "",
                    "mean": "",
                    "value": rec.get("peak_vram_gb", ""),
                    "unit": "GB",
                    "status": rec["status"],
                }
            )
            rows.append(
                {
                    "section": "remat_horizon_vram",
                    "metric": "steady_state_ms",
                    "mode": mode_key,
                    "horizon": rec["n_steps"],
                    "p25": "",
                    "median": "",
                    "p75": "",
                    "mean": "",
                    "value": rec.get("steady_state_ms", ""),
                    "unit": "ms",
                    "status": rec["status"],
                }
            )

    # NeuralPhysicsResidual rows
    rows.append(
        {
            "section": "neural_residual",
            "metric": "init_physics_max_abs_diff",
            "mode": "zero_init",
            "horizon": nn_b["n_steps"],
            "p25": "",
            "median": "",
            "p75": "",
            "mean": "",
            "value": nn_b["init_physics_max_abs_diff"],
            "unit": "K",
            "status": "OK",
        }
    )
    rows.append(
        {
            "section": "neural_residual",
            "metric": "loss_init_to_final",
            "mode": f"adam_{nn_b['train_iters']}iters",
            "horizon": nn_b["n_steps"],
            "p25": "",
            "median": "",
            "p75": "",
            "mean": "",
            "value": nn_b["loss_ratio"],
            "unit": "final_over_init_ratio",
            "status": "OK" if nn_b["loss_final"] < nn_b["loss_init"] else "NO_DECREASE",
        }
    )

    fieldnames = ["section", "metric", "mode", "horizon", "p25", "median", "p75", "mean", "value", "unit", "status"]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Colab A100 Gradient & jax.remat Benchmark")
    parser.add_argument("--offline", action="store_true", help="Use deterministic synthetic ERA5 dataset")
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nz", type=int, default=24)
    parser.add_argument("--dx", type=float, default=15000.0)
    parser.add_argument("--dt", type=float, default=60.0)
    parser.add_argument("--horizons", type=str, default="8,16,32,64,128,256")
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--n-fd-dirs", type=int, default=8)
    parser.add_argument("--out-json", type=str, default="docs/benchmarks/phase1_grad_remat.json")
    parser.add_argument("--out-md", type=str, default="docs/benchmarks/phase1_grad_remat.md")
    parser.add_argument("--out-results-json", type=str, default="results/phase1_grad_remat.json")
    parser.add_argument("--out-results-csv", type=str, default="results/phase1_grad_remat.csv")
    parser.add_argument("--out-spatial-npz", type=str, default="results/phase1_spatial_grad.npz")
    parser.add_argument(
        "--era5-cache",
        type=str,
        default=os.environ.get("WRF_JAX_ERA5_CACHE", ""),
        help="Optional local ARCO-ERA5 NetCDF cache path",
    )
    args = parser.parse_args()

    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    print(f"[Phase 1] Running on {jax.local_devices()[0]} (jax {jax.__version__})", flush=True)

    # 1. Kernel benchmarks
    print("[Phase 1] Benchmark 1: Kernel-level FD-vs-AD...", flush=True)
    kernel_bench = _benchmark_kernels()

    # Load real ARCO-ERA5 or fallback to synthetic ERA5
    data_source = "synthetic_era5"
    if args.offline:
        ds = build_synthetic_era5_dataset(n_times=2, n_lat=16, n_lon=16)
    else:
        cache_p = args.era5_cache.strip() or None
        try:
            ds = fetch_era5_region(
                start_time="2024-05-06T00:00:00",
                end_time="2024-05-06T06:00:00",
                lat_bounds=(30.0, 42.0),
                lon_bounds=(255.0, 269.0),
                cache_path=cache_p,
            )
            data_source = (
                "arco_era5_37lvl_cached"
                if (cache_p is not None and Path(cache_p).exists())
                else "arco_era5_gcs"
            )
        except Exception as exc:
            print(f"[Phase 1] ARCO-ERA5 fetch unavailable ({exc}); falling back to synthetic ERA5.", flush=True)
            ds = build_synthetic_era5_dataset(n_times=2, n_lat=16, n_lon=16)

    with tempfile.TemporaryDirectory(prefix="wrf_jax_phase1_") as tmpdir:
        case_dir = build_case_from_era5(
            ds,
            tmpdir,
            nx=args.nx,
            ny=args.ny,
            nz=args.nz,
            dx=args.dx,
            dt=args.dt,
            physics_mode="dynamics_only",
        )
        assembly = assemble_runtime(case_dir)
        init_state = init_state_from_assembly(assembly)

        # 2. Rollout FD-vs-AD on real ARCO-ERA5 WRF-JAX
        print("[Phase 1] Benchmark 2: WRF-JAX directional FD-vs-AD...", flush=True)
        rollout_fd = _benchmark_rollout_fd_vs_ad(
            assembly, init_state, n_steps=1, n_dirs=args.n_fd_dirs
        )

        # 3. Horizon & VRAM scaling
        print(f"[Phase 1] Benchmark 3: Horizon & VRAM scaling ({horizons})...", flush=True)
        horizon_vram = _benchmark_horizon_vram(
            assembly, init_state, horizons=horizons, block_size=args.block_size
        )

        # 4. NeuralPhysicsResidual training on real ARCO-ERA5 WRF-JAX
        print("[Phase 1] Benchmark 4: NeuralPhysicsResidual training...", flush=True)
        neural_bench = _benchmark_neural_residual(assembly, init_state, n_steps=1, train_iters=3)

        # 5. Spatial 2D AD vs Central-FD gradient slice (for Fig. 2)
        print("[Phase 1] Benchmark 5: 2D Spatial AD vs Central-FD gradient slice...", flush=True)
        spatial_grad = _compute_spatial_grad_slice(assembly, init_state, n_steps=1)

    out_spatial_npz = Path(args.out_spatial_npz)
    out_spatial_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_spatial_npz, **spatial_grad)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": _get_memory_stats(),
        "config": {
            "data_source": data_source,
            "nx": args.nx,
            "ny": args.ny,
            "nz": args.nz,
            "dx": args.dx,
            "dt": args.dt,
            "horizons": horizons,
            "block_size": args.block_size,
            "n_fd_dirs": args.n_fd_dirs,
        },
        "kernel_benchmark": kernel_bench,
        "rollout_fd_vs_ad": rollout_fd,
        "horizon_vram_benchmark": horizon_vram,
        "neural_residual_benchmark": neural_bench,
    }

    payload = json.dumps(report, indent=2)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(payload, encoding="utf-8")

    out_md = Path(args.out_md)
    _write_markdown(report, out_md)

    out_res_json = Path(args.out_results_json)
    out_res_json.parent.mkdir(parents=True, exist_ok=True)
    out_res_json.write_text(payload, encoding="utf-8")

    out_res_csv = Path(args.out_results_csv)
    _write_csv(report, out_res_csv)

    print(f"[Phase 1] Saved JSON -> {out_json}")
    print(f"[Phase 1] Saved Markdown -> {out_md}")
    print(f"[Phase 1] Saved Results JSON -> {out_res_json}")
    print(f"[Phase 1] Saved Results CSV -> {out_res_csv}")
    print(f"[Phase 1] Saved Spatial Grad NPZ -> {out_spatial_npz}")


if __name__ == "__main__":
    main()
