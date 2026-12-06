#!/usr/bin/env python3
"""Launcher and multi-device parity verifier for 8-GPU QZ cluster runs.

Supports:
  --dry-run            Validate config/qz_8gpu.json and print execution plan
                       without importing JAX (pure stdlib).
  --virtual-devices N  Configure JAX_PLATFORMS=cpu and
                       XLA_FLAGS=--xla_force_host_platform_device_count=N
                       BEFORE importing jax/wrf_jax, then run a genuine
                       1-device vs N-device forward + value_and_grad parity
                       benchmark (row, batch_row, and pmean grad sync).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config" / "qz_8gpu.json"


def load_and_validate_config(config_path: Path) -> dict[str, Any]:
    """Load config as strict ASCII JSON and validate required QZ 8-GPU schema."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="ascii") as fh:
        cfg = json.load(fh)

    if not isinstance(cfg, dict):
        raise ValueError("Top-level config must be a JSON object.")

    num_devices = cfg.get("num_devices")
    gpu_count = cfg.get("gpu_count")
    if int(num_devices or 0) != 8 or int(gpu_count or 0) != 8:
        raise ValueError(
            f"Config must specify num_devices=8 and gpu_count=8, "
            f"got num_devices={num_devices!r}, gpu_count={gpu_count!r}."
        )

    dist = cfg.get("distributed")
    if not isinstance(dist, dict) or not isinstance(dist.get("profiles"), dict):
        raise ValueError("Config must include a 'distributed.profiles' mapping.")

    for prof_name in ("inference_1x8", "da_train_4x2", "da_train_8x1"):
        if prof_name not in dist["profiles"]:
            raise ValueError(f"Missing required distributed profile {prof_name!r}.")
        prof = dist["profiles"][prof_name]
        mesh_shape = prof.get("mesh_shape")
        if not isinstance(mesh_shape, list) or len(mesh_shape) != 2:
            raise ValueError(f"Profile {prof_name!r} must have 2-element mesh_shape.")
        if math.prod(int(d) for d in mesh_shape) != int(num_devices):
            raise ValueError(
                f"Profile {prof_name!r} mesh_shape={mesh_shape} does not equal "
                f"num_devices={num_devices}."
            )

    ckpt = cfg.get("checkpointing")
    if not isinstance(ckpt, dict) or "policy" not in ckpt:
        raise ValueError("Config must include a 'checkpointing' section with 'policy'.")

    env = cfg.get("environment")
    if not isinstance(env, dict):
        raise ValueError("Config must include an 'environment' section.")

    xla_flags = str(env.get("XLA_FLAGS", "")).strip()
    if xla_flags:
        for token in shlex.split(xla_flags):
            if not token.startswith("--"):
                raise ValueError(
                    f"Every XLA_FLAGS token must start with '--', got {token!r}."
                )

    return cfg


def build_execution_plan(
    cfg: dict[str, Any],
    profile_name: str,
    steps: int,
    virtual_devices: int | None,
) -> dict[str, Any]:
    """Resolve effective profile, mesh topology, and environment variables."""
    profiles = cfg["distributed"]["profiles"]
    if profile_name not in profiles:
        available = ", ".join(sorted(profiles))
        raise ValueError(
            f"Unknown profile {profile_name!r}; available profiles: {available}."
        )

    profile = dict(profiles[profile_name])
    env = {str(k): str(v) for k, v in cfg["environment"].items()}

    if virtual_devices is not None:
        if virtual_devices < 1:
            raise ValueError(f"--virtual-devices must be >= 1, got {virtual_devices}.")
        env["JAX_PLATFORMS"] = "cpu"
        existing_flags = env.get("XLA_FLAGS", "").strip()
        # Keep only CPU-compatible flags plus virtual device count.
        cpu_tokens = [
            tok
            for tok in shlex.split(existing_flags)
            if not tok.startswith("--xla_gpu_")
            and not tok.startswith("--xla_force_host_platform_device_count=")
        ]
        cpu_tokens.append(f"--xla_force_host_platform_device_count={virtual_devices}")
        env["XLA_FLAGS"] = " ".join(cpu_tokens)
        effective_devices = virtual_devices
    else:
        effective_devices = int(cfg["num_devices"])

    return {
        "platform": cfg.get("platform", "qz_8gpu"),
        "cluster": cfg.get("cluster", "qz_station"),
        "profile": profile_name,
        "mode": profile["mode"],
        "mesh_shape": profile["mesh_shape"],
        "axis_names": profile.get("axis_names", ["batch", "row"]),
        "checkpoint": bool(profile.get("checkpoint", True)),
        "block_size": int(profile.get("block_size", 10)),
        "steps": int(steps),
        "effective_devices": effective_devices,
        "virtual_devices": virtual_devices,
        "checkpointing": cfg["checkpointing"],
        "environment": env,
    }


def _configure_virtual_device_env(virtual_devices: int, env_map: dict[str, str]) -> None:
    """Apply virtual CPU device count to os.environ BEFORE importing jax/wrf_jax."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    existing = os.environ.get("XLA_FLAGS", "").strip()
    tokens = [
        tok
        for tok in shlex.split(existing)
        if not tok.startswith("--xla_force_host_platform_device_count=")
        and not tok.startswith("--xla_gpu_")
    ]
    tokens.append(f"--xla_force_host_platform_device_count={virtual_devices}")
    os.environ["XLA_FLAGS"] = " ".join(tokens)
    for key in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION"):
        if key in env_map:
            os.environ.setdefault(key, str(env_map[key]))


def _run_parity_benchmark(plan: dict[str, Any]) -> dict[str, Any]:
    """Run genuine 1-device vs N-device forward + value_and_grad parity checks."""
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    import jax
    import jax.numpy as jnp
    import numpy as np

    from wrf_jax.core.state import ModelState, TimeState
    from wrf_jax.distributed import (
        create_mesh,
        make_sharded_rollout,
        make_sharded_value_and_grad,
        shard_state,
    )

    devices = jax.devices()
    n_dev = len(devices)
    n_steps = int(plan["steps"])
    if n_dev < 1:
        raise RuntimeError("No JAX devices detected.")

    # Build a synthetic WRF-layout ModelState (nx=8, nz=4, ny=16) with staggered v_2.
    nx, nz, ny = 8, 4, 16
    key = jax.random.PRNGKey(42)
    k1, k2, k3 = jax.random.split(key, 3)

    t_2 = jax.random.normal(k1, (nx, nz, ny), dtype=jnp.float32) * 0.5 + 300.0
    qvapor = jnp.abs(jax.random.normal(k2, (nx, nz, ny), dtype=jnp.float32)) * 0.01
    v_2 = jax.random.normal(k3, (nx, nz, ny + 1), dtype=jnp.float32) * 0.2
    mu_2 = jnp.ones((nx, ny), dtype=jnp.float32) * 100.0
    znu = jnp.linspace(0.95, 0.05, nz, dtype=jnp.float32)

    init_state = ModelState(
        array_names=("mu_2", "qvapor", "t_2", "v_2", "znu"),
        arrays=(mu_2, qvapor, t_2, v_2, znu),
        time=TimeState(
            itimestep=jnp.asarray(0, dtype=jnp.int32),
            elapsed_seconds=jnp.asarray(0.0, dtype=jnp.float32),
            dtbc=jnp.asarray(0.0, dtype=jnp.float32),
        ),
    )

    def stencil_step(state: ModelState, params: dict[str, Any], forcing: Any) -> ModelState:
        del forcing
        alpha = params["alpha"]
        beta = params["beta"]
        d = state.as_dict()
        t_cur = d["t_2"]
        q_cur = d["qvapor"]
        # Horizontal 3-point stencil along south_north (axis=2) + vertical coupling
        t_lap = jnp.roll(t_cur, 1, axis=2) - 2.0 * t_cur + jnp.roll(t_cur, -1, axis=2)
        t_next = t_cur + alpha * t_lap + beta * q_cur
        q_next = q_cur * (1.0 - 0.01 * alpha) + 1e-4 * (t_cur - 300.0)
        return state.with_arrays({"t_2": t_next, "qvapor": q_next})

    params = {"alpha": jnp.asarray(0.05, dtype=jnp.float32), "beta": jnp.asarray(0.1, dtype=jnp.float32)}

    def _max_abs_diff(tree_a: Any, tree_b: Any) -> float:
        diffs = [
            float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))
            for a, b in zip(jax.tree_util.tree_leaves(tree_a), jax.tree_util.tree_leaves(tree_b), strict=True)
        ]
        return max(diffs) if diffs else 0.0

    def _rel_l2_diff(tree_a: Any, tree_b: Any) -> float:
        num = 0.0
        den = 0.0
        for a, b in zip(jax.tree_util.tree_leaves(tree_a), jax.tree_util.tree_leaves(tree_b), strict=True):
            aa = np.asarray(a, dtype=np.float64)
            bb = np.asarray(b, dtype=np.float64)
            num += float(np.sum((aa - bb) ** 2))
            den += float(np.sum(aa**2))
        return math.sqrt(num) / max(math.sqrt(den), 1e-12)

    # 1. Row-sharded 1-device vs N-device forward + value_and_grad parity
    mesh_1 = create_mesh(num_devices=1)
    mesh_row = create_mesh(num_devices=n_dev)

    ref_rollout = make_sharded_rollout(stencil_step, mesh_1, mode="row", checkpoint=True, block_size=2)
    sh_rollout = make_sharded_rollout(stencil_step, mesh_row, mode="row", checkpoint=True, block_size=2)

    ref_init = shard_state(init_state, mesh_1, mode="row")
    sh_init = shard_state(init_state, mesh_row, mode="row")

    ref_final, _ = ref_rollout(ref_init, params, None, n_steps=n_steps)
    sh_final, _ = sh_rollout(sh_init, params, None, n_steps=n_steps)
    row_fwd_max_diff = _max_abs_diff(ref_final, sh_final)

    def _row_loss(prm: dict[str, Any], st: ModelState, rollout_fn: Any) -> jax.Array:
        fin, _ = rollout_fn(st, prm, None, n_steps=n_steps)
        d = fin.as_dict()
        return jnp.mean((d["t_2"] - 300.0) ** 2) + jnp.mean(d["qvapor"] ** 2)

    ref_val, ref_grad = jax.value_and_grad(_row_loss, argnums=0)(params, ref_init, ref_rollout)
    sh_val, sh_grad = jax.value_and_grad(_row_loss, argnums=0)(params, sh_init, sh_rollout)
    row_loss_diff = abs(float(ref_val) - float(sh_val))
    row_grad_rel_diff = _rel_l2_diff(ref_grad, sh_grad)

    # 2. Batch x Row ensemble rollout & pmean gradient sync parity (if divisible)
    batch_size = max(n_dev, 8)
    ens_scales = jnp.linspace(0.95, 1.05, batch_size, dtype=jnp.float32)
    ens_state = jax.tree_util.tree_map(
        lambda x: jnp.stack([x + (s - 1.0) if jnp.issubdtype(x.dtype, jnp.inexact) else x for s in ens_scales], axis=0),
        init_state,
    )

    # Choose a valid 2D mesh for n_dev (prefer (4, 2) for 8 devices, else (n_dev, 1))
    if n_dev == 8:
        hybrid_shape = (4, 2)
        dp_shape = (8, 1)
    else:
        hybrid_shape = (n_dev, 1)
        dp_shape = (n_dev, 1)

    mesh_hybrid = create_mesh(num_devices=n_dev, mesh_shape=hybrid_shape)
    mesh_dp = create_mesh(num_devices=n_dev, mesh_shape=dp_shape)

    ens_ref_rollout = make_sharded_rollout(stencil_step, mesh_1, mode="batch_row", checkpoint=True, block_size=2)
    ens_hyb_rollout = make_sharded_rollout(stencil_step, mesh_hybrid, mode="batch_row", checkpoint=True, block_size=2)

    ens_ref_in = shard_state(ens_state, mesh_1, mode="batch_row")
    ens_hyb_in = shard_state(ens_state, mesh_hybrid, mode="batch_row")
    ens_dp_in = shard_state(ens_state, mesh_dp, mode="batch_row")

    ens_ref_fin, _ = ens_ref_rollout(ens_ref_in, params, None, n_steps=n_steps)
    ens_hyb_fin, _ = ens_hyb_rollout(ens_hyb_in, params, None, n_steps=n_steps)
    batch_row_fwd_max_diff = _max_abs_diff(ens_ref_fin, ens_hyb_fin)

    def _ens_loss(prm: dict[str, Any], st_batch: ModelState) -> jax.Array:
        def _single(s: ModelState) -> jax.Array:
            cur = s
            for _ in range(n_steps):
                cur = stencil_step(cur, prm, None)
            d = cur.as_dict()
            return jnp.mean((d["t_2"] - 300.0) ** 2) + jnp.mean(d["qvapor"] ** 2)

        return jnp.mean(jax.vmap(_single)(st_batch))

    ref_ens_val, ref_ens_grad = jax.value_and_grad(_ens_loss, argnums=0)(params, ens_ref_in)
    dp_vg = make_sharded_value_and_grad(_ens_loss, mesh_dp, mode="batch_row")
    dp_ens_val, dp_ens_grad = dp_vg(params, ens_dp_in)

    pmean_loss_diff = abs(float(ref_ens_val) - float(dp_ens_val))
    pmean_grad_rel_diff = _rel_l2_diff(ref_ens_grad, dp_ens_grad)

    passed = (
        row_fwd_max_diff < 1e-4
        and row_grad_rel_diff < 1e-3
        and batch_row_fwd_max_diff < 1e-4
        and pmean_grad_rel_diff < 1e-3
    )

    return {
        "num_devices_detected": n_dev,
        "steps": n_steps,
        "hybrid_mesh_shape": list(hybrid_shape),
        "dp_mesh_shape": list(dp_shape),
        "row_fwd_max_abs_diff": row_fwd_max_diff,
        "row_loss_abs_diff": row_loss_diff,
        "row_grad_rel_l2_diff": row_grad_rel_diff,
        "batch_row_fwd_max_abs_diff": batch_row_fwd_max_diff,
        "pmean_loss_abs_diff": pmean_loss_diff,
        "pmean_grad_rel_l2_diff": pmean_grad_rel_diff,
        "parity_passed": passed,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch or verify 8-GPU QZ cluster sharding for WRF-JAX."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to QZ 8-GPU JSON config (default: config/qz_8gpu.json).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="da_train_4x2",
        help="Distributed profile name (inference_1x8, da_train_4x2, da_train_8x1).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and print resolved execution plan without importing JAX.",
    )
    parser.add_argument(
        "--virtual-devices",
        type=int,
        default=None,
        help="Run CPU virtual multi-device parity verification with N host devices.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=3,
        help="Number of rollout steps for parity verification (default: 3).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_and_validate_config(args.config)
    plan = build_execution_plan(
        cfg=cfg,
        profile_name=args.profile,
        steps=args.steps,
        virtual_devices=args.virtual_devices,
    )

    if args.dry_run:
        if args.json:
            print(json.dumps({"status": "dry_run_ok", "plan": plan}, indent=2, sort_keys=True))
        else:
            print(f"[QZ 8-GPU DRY-RUN] config={args.config}")
            print(f"  cluster={plan['cluster']} platform={plan['platform']}")
            print(
                f"  profile={plan['profile']} mode={plan['mode']} "
                f"mesh_shape={plan['mesh_shape']} axis_names={plan['axis_names']}"
            )
            print(
                f"  devices={plan['effective_devices']} steps={plan['steps']} "
                f"checkpoint={plan['checkpoint']} block_size={plan['block_size']}"
            )
            print(f"  XLA_FLAGS={plan['environment'].get('XLA_FLAGS', '')}")
            print(
                f"  NCCL_DEBUG={plan['environment'].get('NCCL_DEBUG', '')} "
                f"NCCL_ASYNC_ERROR_HANDLING={plan['environment'].get('NCCL_ASYNC_ERROR_HANDLING', '')}"
            )
        return 0

    if args.virtual_devices is not None:
        _configure_virtual_device_env(args.virtual_devices, plan["environment"])

    metrics = _run_parity_benchmark(plan)
    payload = {"status": "ok" if metrics["parity_passed"] else "failed", "plan": plan, "metrics": metrics}
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"[QZ 8-GPU VERIFY] devices={metrics['num_devices_detected']} steps={metrics['steps']}")
        print(
            f"  row_fwd_max_abs_diff={metrics['row_fwd_max_abs_diff']:.3e} "
            f"row_grad_rel_l2_diff={metrics['row_grad_rel_l2_diff']:.3e}"
        )
        print(
            f"  batch_row_fwd_max_abs_diff={metrics['batch_row_fwd_max_abs_diff']:.3e} "
            f"pmean_grad_rel_l2_diff={metrics['pmean_grad_rel_l2_diff']:.3e}"
        )
        print(f"  parity_passed={metrics['parity_passed']}")

    return 0 if metrics["parity_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
