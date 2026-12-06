#!/usr/bin/env python3
"""Time the forecast model per step: WRF-JAX (benchmark step) or Fortran ``wrf.exe``.

Both engines build the same zero-WPS case from the same staged ERA5 for each grid
size, so the two timings refer to identical domains, physics and time steps. For
JAX the compiled step of ``benchmark_real_cases.py`` is timed after compilation;
for Fortran WRF the "Timing for main" lines (solver time per step, no I/O) are
summed, and the total wall time of ``wrf.exe`` is also reported.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter

from benchmark_real_cases import CASES, _background_ds, _time
from wrf_jax.data.wrf_case_builder import build_case_from_era5


def _time_jax(case_dir: Path, steps: int) -> dict:
    import jax

    from wrf_jax.differentiable.rollout import init_state_from_assembly, make_differentiable_step
    from wrf_jax.runtime import assemble_runtime

    assembly = assemble_runtime(case_dir)
    state = init_state_from_assembly(assembly)
    step = jax.jit(make_differentiable_step(assembly, smooth_physics=True))
    t0 = perf_counter()
    state = jax.block_until_ready(step(state))
    compile_s = perf_counter() - t0
    t0 = perf_counter()
    for _ in range(steps):
        state = step(state)
    jax.block_until_ready(state)
    total = perf_counter() - t0
    finite = all(bool(jax.numpy.all(jax.numpy.isfinite(a))) for a in state.arrays
                 if jax.numpy.issubdtype(a.dtype, jax.numpy.floating))
    return {"engine": "wrf_jax", "device": jax.devices()[0].device_kind, "compile_s": compile_s,
            "steps": steps, "per_step_s": total / steps, "total_s": total, "finite": finite}


def _time_wrf(case_dir: Path, steps: int, dt: int, wrf_run: Path, work: Path, threads: int) -> dict:
    from wrfda_baseline import _set_namelist, fortran_namelist, mark_v4, match_input

    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for item in wrf_run.iterdir():
        if item.is_file() and not item.name.startswith(("namelist", "wrfinput", "wrfbdy")):
            (work / item.name).symlink_to(item.resolve())
    text = fortran_namelist((case_dir / "namelist.input").read_text())
    for name in ("wrfinput_d01", "wrfbdy_d01"):
        shutil.copy(case_dir / name, work / name)
        mark_v4(work / name)
    text = match_input(text, work / "wrfinput_d01")
    text = _set_namelist(text, "time_control", {
        "run_days": "0", "run_hours": "0", "run_minutes": "0", "run_seconds": str(steps * dt),
        "history_interval": "100000", "restart_interval": "100000",
    })
    # The end date in the namelist must not stop the run early.
    text = re.sub(r"^\s*end_\w+\s*=.*\n", "", text, flags=re.M)
    (work / "namelist.input").write_text(text)
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "OMP_STACKSIZE": "512M"}
    t0 = perf_counter()
    proc = subprocess.run(["bash", "-c", "ulimit -s unlimited; exec ./wrf.exe"], cwd=work, capture_output=True,
                          text=True, env=env)
    wall = perf_counter() - t0
    log = proc.stdout + proc.stderr
    (work / "wrf.log").write_text(log)
    per_step = [float(x) for x in re.findall(r"Timing for main.*?:\s+([0-9.]+) elapsed seconds", log)]
    if proc.returncode != 0 or "SUCCESS COMPLETE WRF" not in log:
        raise RuntimeError(f"wrf.exe failed:\n{log[-3000:]}")
    return {"engine": "wrf_fortran", "threads": threads, "steps": len(per_step),
            "per_step_s": sum(per_step) / max(len(per_step), 1), "solver_total_s": sum(per_step),
            "wall_s": wall,
            "cpu": subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True,
                                  text=True).stdout.strip()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", default="great_plains", choices=CASES)
    p.add_argument("--sizes", default="28,44,100,200")
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--dx", type=float, default=4000.0)
    p.add_argument("--dt", type=int, default=20)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--domain-km", type=float, default=280.0, help="Largest domain width (staged ERA5 box)")
    p.add_argument("--physics-mode", choices=("conus", "dynamics_only"), default="conus")
    p.add_argument("--engine", choices=("jax", "wrf"), required=True)
    p.add_argument("--wrf-run", type=Path)
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--offline", action="store_true")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    case = CASES[args.case]
    start = _time(case.first_scan)
    report = {"case": args.case, "physics_mode": args.physics_mode,
              "nz": args.nz, "timestamp_utc": datetime.now(timezone.utc).isoformat(), "runs": []}
    for n in map(int, args.sizes.split(",")):
        # The domain must lie inside the staged ERA5 box (3 degrees, about 330 km).
        # Larger grids refine dx (and dt with it) to stay inside the box.
        dx = min(args.dx, args.domain_km * 1000.0 / n)
        dt = max(1, min(args.dt, int(5 * dx / 1000)))
        ds, _ = _background_ds(case, args.data_root / case.subdir, start, args.offline)
        case_dir = Path(build_case_from_era5(ds, args.cases_dir / f"{args.case}_{n}", nx=n, ny=n, nz=args.nz,
                                        dx=dx, dt=dt, physics_mode=args.physics_mode))
        if args.engine == "jax":
            run = _time_jax(case_dir, args.steps)
        else:
            run = _time_wrf(case_dir, args.steps, dt, args.wrf_run, args.cases_dir / f"wrfrun_{n}",
                            args.threads)
        run.update(nx=n, ny=n, dx_m=dx, dt_s=dt)
        report["runs"].append(run)
        print(json.dumps(run), flush=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
