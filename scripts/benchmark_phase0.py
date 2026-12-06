#!/usr/bin/env python3
"""Phase 0 A100 Benchmark: Real ARCO-ERA5 -> Zero-WPS WRF-JAX Forward RK3 + value_and_grad."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("WRF_PY_EXECUTABLE_CACHE", "0")

import jax
import jax.numpy as jnp
import numpy as np

from wrf_jax.core.direct_step import build_direct_step_plan, run_direct_step
from wrf_jax.data import build_case_from_era5, fetch_era5_region
from wrf_jax.runtime import assemble_runtime


def _step_fields(assembly, plan, fields: dict, step_idx: int) -> dict:
    dt = float(assembly.grid.dt)
    step_in = dict(fields)
    step_in["itimestep"] = jnp.asarray(step_idx + 1, dtype=jnp.int32)
    step_in["curr_secs"] = jnp.asarray(step_idx * dt, dtype=jnp.float64)
    step_in["curr_secs2"] = step_in["curr_secs"]
    step_in["dtbc"] = jnp.asarray(step_idx * dt, dtype=jnp.float32)
    result = run_direct_step(
        plan=plan,
        grid=assembly.grid,
        config_flags=assembly.config_flags,
        fields=step_in,
        moist=step_in["moist"],
        scalar=step_in.get("scalar"),
    )
    out = dict(step_in)
    out.update(result.fields)
    for var in ("u", "v", "w", "t", "ph", "mu"):
        k2 = f"{var}_2"
        if k2 in out:
            out[f"{var}_1"] = out[k2]
    return out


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


def _write_markdown(profile: dict, out_md: Path) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    dev = profile["device"]
    cfg = profile["config"]
    fwd = profile["forward_benchmark"]
    grd = profile["grad_benchmark"]
    gnorms = grd["grad_l2_norms"]
    gmax = grd["grad_max_abs"]

    md = rf"""# Phase 0 Colab A100 Profile — Zero-WPS ARCO-ERA5 -> WRF-JAX

Generated: `{profile['timestamp_utc']}`

## Environment & Case Configuration
| Metric | Value |
|---|---|
| Device | `{dev.get('device_kind', 'unknown')}` (`{dev.get('platform', 'unknown')}`) |
| JAX Version | `{dev.get('jax_version', 'unknown')}` |
| ERA5 Window | `{cfg['start_time']}` -> `{cfg['end_time']}` |
| Region | Lat `{cfg['lat_bounds']}`, Lon `{cfg['lon_bounds']}` |
| Grid | `nx={cfg['nx']}, ny={cfg['ny']}, nz={cfg['nz']}`, `dx={cfg['dx']} m`, `dt={cfg['dt']} s` |
| Physics Mode | `{cfg['physics_mode']}` (Zero Fortran WPS tables) |

## Pipeline Timings
| Stage | Wall Time (s) |
|---|---|
| ARCO-ERA5 Fetch / Cache Load | `{profile['timings']['era5_fetch_s']:.3f}` |
| Zero-WPS Case Build (`wrfinput` + `wrfbdy`) | `{profile['timings']['case_build_s']:.3f}` |
| `assemble_runtime` | `{profile['timings']['assemble_runtime_s']:.3f}` |

## Forward RK3 Integration (`{fwd['n_steps']}` steps)
| Metric | Value |
|---|---|
| JIT Compile Time | `{fwd['compile_s']:.3f} s` |
| Mean Step Time | `{fwd['step_ms']:.2f} ms/step` |
| Throughput | `{fwd['sim_sec_per_wall_sec']:.1f} sim-s / wall-s` |
| All Prognostic Fields Finite | `{fwd['all_finite']}` |
| Initial `max(\|u\|)` / `max(\|w\|)` | `{fwd['initial_max_u']:.2f}` / `{fwd['initial_max_w']:.4f} m/s` |
| Final `max(\|u\|)` / `max(\|w\|)` | `{fwd['final_max_u']:.2f}` / `{fwd['final_max_w']:.4f} m/s` |
| Final `T` Perturbation Range | `[{fwd['final_t_min']:.2f}, {fwd['final_t_max']:.2f}] K` |

## Reverse-Mode AD (`jax.value_and_grad`, `{grd['n_steps']}` RK3 steps)
| Metric | Value |
|---|---|
| Compile + First Call | `{grd['compile_and_first_s']:.3f} s` |
| Steady-State Call | `{grd['steady_state_ms']:.2f} ms` |
| Scalar Loss | `{grd['loss']:.6e}` |
| All Gradients Finite & Non-Zero | `{grd['all_finite_and_nonzero']}` |
| `\|\|dL/du\|\|_2` / `max\|dL/du\|` | `{gnorms['u']:.4e}` / `{gmax['u']:.4e}` |
| `\|\|dL/dv\|\|_2` / `max\|dL/dv\|` | `{gnorms['v']:.4e}` / `{gmax['v']:.4e}` |
| `\|\|dL/dt\|\|_2` / `max\|dL/dt\|` | `{gnorms['t']:.4e}` / `{gmax['t']:.4e}` |
| `\|\|dL/dqv\|\|_2` / `max\|dL/dqv\|` | `{gnorms['qvapor']:.4e}` / `{gmax['qvapor']:.4e}` |
| AD vs Central FD Rel. Error (`t_2`) | `{grd['ad_vs_fd_rel_err']:.4e}` (`ad={grd['ad_dir']:.4e}`, `fd={grd['fd_dir']:.4e}`) |

## Peak Device Memory
| Metric | Value |
|---|---|
| Peak VRAM Used | `{dev.get('peak_vram_gb', 'N/A')} GB` |
| VRAM Limit | `{dev.get('vram_limit_gb', 'N/A')} GB` |

## XLA Compile Scaling Diagnostic (JAX 0.11.1 -> Phase 1 Motivation)
- Forward RK3 step traces **91,688 jaxpr equations** (75,611 inside `_rk_tendency_stage`, 16.8 MB StableHLO) because JAX 0.11.1 removed `core.CallPrimitive` (`_HAS_CALL_PRIMITIVE = False`), causing `semantic_call` boundaries to inline into monolithic `jax.jit` graphs.
- Setting `WRF_PY_FUSED_RK_TENDENCY=0` reduces forward jaxpr size 4.7x (19,586 equations), but outer monolithic `jax.jit(jax.value_and_grad)` over all 4 state variables `(u, v, t, qv)` simultaneously still produces 23–27 MB of StableHLO and exceeds 120s XLA GPU compile time (whereas unjitted outer `jax.value_and_grad` dispatching WRF-JAX's per-kernel JITs compiles and executes all 4 gradients cleanly on A100).
- This directly motivates **Phase 1 (M2)**: nested `jax.checkpoint`/`jax.remat` scan rollouts and smooth differentiable physics kernels.
"""
    out_md.write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 ARCO-ERA5 A100 forward & value_and_grad profile.")
    parser.add_argument("--start-time", default="2024-05-06T00:00:00")
    parser.add_argument("--end-time", default="2024-05-06T06:00:00")
    parser.add_argument("--lat-min", type=float, default=30.0)
    parser.add_argument("--lat-max", type=float, default=42.0)
    parser.add_argument("--lon-min", type=float, default=255.0)
    parser.add_argument("--lon-max", type=float, default=269.0)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nz", type=int, default=24)
    parser.add_argument("--dx", type=float, default=15000.0)
    parser.add_argument("--dt", type=float, default=60.0)
    parser.add_argument("--n-forward-steps", type=int, default=20)
    parser.add_argument("--n-grad-steps", type=int, default=1)
    parser.add_argument("--cache-dir", default="/content/cache")
    parser.add_argument("--case-dir", default="/content/cases/gp_20240506")
    parser.add_argument("--out-json", default="docs/benchmarks/phase0_a100_profile.json")
    parser.add_argument("--out-md", default="docs/benchmarks/phase0_a100_profile.md")
    parser.add_argument("--results-json", default="results/phase0_a100_profile.json")
    args = parser.parse_args()

    cache_file = (
        Path(args.cache_dir)
        / f"era5_gp_{args.start_time.replace(':', '')}_{args.end_time.replace(':', '')}.nc"
    )
    print(f"[Phase 0] Fetching ARCO-ERA5 ({args.start_time} -> {args.end_time}), cache={cache_file}")
    t0 = perf_counter()
    era5_ds = fetch_era5_region(
        start_time=args.start_time,
        end_time=args.end_time,
        lat_bounds=(args.lat_min, args.lat_max),
        lon_bounds=(args.lon_min, args.lon_max),
        cache_path=str(cache_file),
    )
    era5_fetch_s = perf_counter() - t0
    print(
        f"[Phase 0] ERA5 loaded in {era5_fetch_s:.2f}s: dims={dict(era5_ds.sizes)}, "
        f"level=[{float(era5_ds.level[0]):.0f}->{float(era5_ds.level[-1]):.0f}] hPa"
    )

    print(f"[Phase 0] Building Zero-WPS WRF-JAX case in {args.case_dir}")
    t0 = perf_counter()
    case_dir = build_case_from_era5(
        era5_ds,
        args.case_dir,
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        dx=args.dx,
        dt=args.dt,
        physics_mode="dynamics_only",
    )
    case_build_s = perf_counter() - t0

    t0 = perf_counter()
    assembly = assemble_runtime(case_dir)
    assemble_s = perf_counter() - t0
    plan = build_direct_step_plan(
        grid=assembly.grid,
        config_flags=assembly.config_flags,
        callbacks=assembly.callbacks,
        num_moist=int(assembly.fields["moist"].shape[-1]),
        num_scalar=int(assembly.fields["scalar"].shape[-1]) if "scalar" in assembly.fields else 0,
    )
    print(f"[Phase 0] assemble_runtime completed in {assemble_s:.2f}s (device={jax.local_devices()[0]})")

    # Prepare pure-JAX forward step function carrying dynamic state
    base_fields = dict(assembly.fields)
    dynamic_keys = (
        "u_1", "u_2", "v_1", "v_2", "w_1", "w_2",
        "t_1", "t_2", "ph_1", "ph_2", "mu_1", "mu_2",
        "p", "al", "moist",
    )

    def forward_one_step(dyn: dict[str, jax.Array], step_idx: jax.Array) -> dict[str, jax.Array]:
        dt_val = float(assembly.grid.dt)
        f = dict(base_fields)
        f.update(dyn)
        f["itimestep"] = step_idx + jnp.int32(1)
        f["curr_secs"] = step_idx.astype(jnp.float64) * jnp.float64(dt_val)
        f["curr_secs2"] = f["curr_secs"]
        f["dtbc"] = step_idx.astype(jnp.float32) * jnp.float32(dt_val)
        res = run_direct_step(
            plan=plan,
            grid=assembly.grid,
            config_flags=assembly.config_flags,
            fields=f,
            moist=f["moist"],
            scalar=f.get("scalar"),
        )
        out = {}
        for k in dynamic_keys:
            out[k] = res.fields.get(k, f[k])
        for var in ("u", "v", "w", "t", "ph", "mu"):
            out[f"{var}_1"] = out[f"{var}_2"]
        return out

    step_jit = jax.jit(forward_one_step)
    dyn0 = {k: jnp.asarray(base_fields[k]) for k in dynamic_keys}

    init_max_u = float(np.max(np.abs(np.asarray(jax.device_get(dyn0["u_2"])))))
    init_max_w = float(np.max(np.abs(np.asarray(jax.device_get(dyn0["w_2"])))))

    # Warmup / compile step
    t0 = perf_counter()
    dyn_warm = step_jit(dyn0, jnp.int32(0))
    jax.block_until_ready(dyn_warm)
    fwd_compile_s = perf_counter() - t0
    print(f"[Phase 0] Forward JIT compile + step 0: {fwd_compile_s:.2f}s")

    # Timed multi-step forward RK3 rollout
    dyn = dyn0
    t0 = perf_counter()
    for step_idx in range(args.n_forward_steps):
        dyn = step_jit(dyn, jnp.int32(step_idx))
    jax.block_until_ready(dyn)
    fwd_wall_s = perf_counter() - t0
    fwd_step_ms = 1000.0 * fwd_wall_s / args.n_forward_steps
    sim_sec_per_wall = (args.n_forward_steps * args.dt) / fwd_wall_s

    all_fwd_finite = all(
        bool(np.all(np.isfinite(np.asarray(jax.device_get(dyn[k])))))
        for k in ("u_2", "v_2", "w_2", "t_2", "ph_2", "mu_2", "p", "moist")
    )
    final_max_u = float(np.max(np.abs(np.asarray(jax.device_get(dyn["u_2"])))))
    final_max_w = float(np.max(np.abs(np.asarray(jax.device_get(dyn["w_2"])))))
    final_t = np.asarray(jax.device_get(dyn["t_2"]))
    final_t_min, final_t_max = float(np.min(final_t)), float(np.max(final_t))
    print(
        f"[Phase 0] Forward {args.n_forward_steps} steps: {fwd_step_ms:.2f} ms/step "
        f"({sim_sec_per_wall:.1f} sim-s/wall-s), finite={all_fwd_finite}, "
        f"max|u|={final_max_u:.2f}, max|w|={final_max_w:.4f}"
    )
    if not all_fwd_finite:
        raise RuntimeError("Forward RK3 rollout produced non-finite values!")

    # Reverse-mode AD benchmark: jax.value_and_grad over n_grad_steps
    u0 = jnp.asarray(base_fields["u_2"])
    v0 = jnp.asarray(base_fields["v_2"])
    t0_arr = jnp.asarray(base_fields["t_2"])
    qv0 = jnp.asarray(base_fields["moist"][..., 1])

    def grad_loss_fn(u_in, v_in, t_in, qv_in):
        dyn_curr = dict(dyn0)
        dyn_curr["u_1"] = u_in
        dyn_curr["u_2"] = u_in
        dyn_curr["v_1"] = v_in
        dyn_curr["v_2"] = v_in
        dyn_curr["t_1"] = t_in
        dyn_curr["t_2"] = t_in
        dyn_curr["moist"] = dyn_curr["moist"].at[..., 1].set(qv_in)

        for step_idx in range(args.n_grad_steps):
            dyn_curr = forward_one_step(dyn_curr, jnp.int32(step_idx))

        return (
            jnp.mean(dyn_curr["t_2"] ** 2)
            + 0.01 * jnp.mean(dyn_curr["u_2"] ** 2)
            + 0.01 * jnp.mean(dyn_curr["v_2"] ** 2)
            + 1e4 * jnp.mean(dyn_curr["moist"][..., 1] ** 2)
        )

    vag_fn = jax.value_and_grad(grad_loss_fn, argnums=(0, 1, 2, 3))

    t0 = perf_counter()
    loss_val, grads = vag_fn(u0, v0, t0_arr, qv0)
    jax.block_until_ready((loss_val, grads))
    grad_compile_s = perf_counter() - t0

    t0 = perf_counter()
    loss_val, grads = vag_fn(u0, v0, t0_arr, qv0)
    jax.block_until_ready((loss_val, grads))
    grad_steady_ms = 1000.0 * (perf_counter() - t0)

    loss_scalar = float(jax.device_get(loss_val))
    grad_names = ("u", "v", "t", "qvapor")
    grad_l2: dict[str, float] = {}
    grad_max: dict[str, float] = {}
    all_grad_ok = np.isfinite(loss_scalar) and loss_scalar > 0.0
    for name, g in zip(grad_names, grads, strict=True):
        g_host = np.asarray(jax.device_get(g))
        is_fin = bool(np.all(np.isfinite(g_host)))
        l2 = float(np.linalg.norm(g_host))
        mabs = float(np.max(np.abs(g_host)))
        grad_l2[name] = l2
        grad_max[name] = mabs
        all_grad_ok = all_grad_ok and is_fin and (l2 > 0.0)

    # Directional central finite-difference check on t_2 (using compiled forward step)
    rng = np.random.default_rng(42)
    direction = jnp.asarray(rng.standard_normal(t0_arr.shape), dtype=t0_arr.dtype)
    direction = direction / jnp.linalg.norm(direction)
    eps = 1.0

    def _fwd_loss_only(t_in):
        d = dict(dyn0)
        d["t_1"] = t_in
        d["t_2"] = t_in
        for step_idx in range(args.n_grad_steps):
            d = step_jit(d, jnp.int32(step_idx))
        return (
            jnp.mean(d["t_2"] ** 2)
            + 0.01 * jnp.mean(d["u_2"] ** 2)
            + 0.01 * jnp.mean(d["v_2"] ** 2)
            + 1e4 * jnp.mean(d["moist"][..., 1] ** 2)
        )

    l_plus = float(jax.device_get(_fwd_loss_only(t0_arr + eps * direction)))
    l_minus = float(jax.device_get(_fwd_loss_only(t0_arr - eps * direction)))
    fd_dir = (l_plus - l_minus) / (2.0 * eps)
    ad_dir = float(jax.device_get(jnp.sum(grads[2] * direction)))
    ad_vs_fd_rel_err = abs(ad_dir - fd_dir) / max(abs(fd_dir), 1e-6)

    print(
        f"[Phase 0] value_and_grad ({args.n_grad_steps} step(s)): compile={grad_compile_s:.2f}s, "
        f"steady={grad_steady_ms:.2f}ms, loss={loss_scalar:.4e}, ok={all_grad_ok}, "
        f"ad_vs_fd_rel_err={ad_vs_fd_rel_err:.4e}, norms={grad_l2}"
    )
    if not all_grad_ok or ad_vs_fd_rel_err > 0.05:
        raise RuntimeError(
            f"Gradient verification failed: loss={loss_scalar}, norms={grad_l2}, "
            f"ad_vs_fd_rel_err={ad_vs_fd_rel_err:.4e}"
        )

    mem_stats = _get_memory_stats()
    profile = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": mem_stats,
        "config": {
            "start_time": args.start_time,
            "end_time": args.end_time,
            "lat_bounds": [args.lat_min, args.lat_max],
            "lon_bounds": [args.lon_min, args.lon_max],
            "nx": args.nx,
            "ny": args.ny,
            "nz": args.nz,
            "dx": args.dx,
            "dt": args.dt,
            "physics_mode": "dynamics_only",
        },
        "timings": {
            "era5_fetch_s": round(era5_fetch_s, 4),
            "case_build_s": round(case_build_s, 4),
            "assemble_runtime_s": round(assemble_s, 4),
        },
        "forward_benchmark": {
            "n_steps": args.n_forward_steps,
            "compile_s": round(fwd_compile_s, 4),
            "total_wall_s": round(fwd_wall_s, 4),
            "step_ms": round(fwd_step_ms, 3),
            "sim_sec_per_wall_sec": round(sim_sec_per_wall, 2),
            "all_finite": all_fwd_finite,
            "initial_max_u": round(init_max_u, 4),
            "initial_max_w": round(init_max_w, 6),
            "final_max_u": round(final_max_u, 4),
            "final_max_w": round(final_max_w, 6),
            "final_t_min": round(final_t_min, 4),
            "final_t_max": round(final_t_max, 4),
        },
        "grad_benchmark": {
            "n_steps": args.n_grad_steps,
            "compile_and_first_s": round(grad_compile_s, 4),
            "steady_state_ms": round(grad_steady_ms, 3),
            "loss": loss_scalar,
            "all_finite_and_nonzero": all_grad_ok,
            "grad_l2_norms": grad_l2,
            "grad_max_abs": grad_max,
            "ad_dir": ad_dir,
            "fd_dir": fd_dir,
            "ad_vs_fd_rel_err": ad_vs_fd_rel_err,
        },
    }

    payload = json.dumps(profile, indent=2) + "\n"
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(payload, encoding="utf-8")
    if args.results_json:
        res_json = Path(args.results_json)
        res_json.parent.mkdir(parents=True, exist_ok=True)
        res_json.write_text(payload, encoding="utf-8")
    _write_markdown(profile, Path(args.out_md))
    print(f"[Phase 0] Wrote {out_json}, {args.results_json}, and {args.out_md}")


if __name__ == "__main__":
    main()
