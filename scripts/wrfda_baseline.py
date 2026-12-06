#!/usr/bin/env python3
"""Fortran WRF + WRFDA 3D-Var radar assimilation baseline on the benchmark's cases.

Uses exactly what ``benchmark_real_cases.py`` uses for the same arguments: the
zero-WPS case (wrfinput, wrfbdy, namelist), the seeded background rainwater, the
radar clock, and the superobbed 3D radar volumes (reflectivity and radial velocity,
same errors). The cycle is

    3D-Var at t0 -> wrf.exe to t1 -> 3D-Var at t1 -> wrf.exe to the held-out time,

with CV3 background errors and WRFDA's radar operators (``use_radar_rv``,
``use_radar_rf``, ``cloud_cv_options = 1``). A Fortran WRF run without assimilation
checks that the two model implementations agree. Each run's final state is read
back through ``assemble_runtime`` and scored with the benchmark's operators, and
the wall time of every executable is recorded.

WRFDA's Sun-Crook reflectivity operator is undefined without rain, so 3D
reflectivity below 0 dBZ is passed to WRFDA as 0 dBZ ("no rain") observations.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter

import jax.numpy as jnp
import netCDF4
import numpy as np

from benchmark_real_cases import (
    CASES, RADAR3D_ERROR_DBZ, RADIAL_VELOCITY_ERROR, RAIN_SCALE, _background_ds, _iso,
    _observed_times, _radar3d_operator, _radar3d_scan, _radar3d_scores, _radar_scan, _radar_scores,
    _rain_basis, _time,
)
from wrf_jax.da.diagnostics import extract_lat_lon_2d, normalize_lon_180
from wrf_jax.da.obs_operators import observe_composite_reflectivity_dbz
from wrf_jax.da.train_da import extract_static_fields
from wrf_jax.data.wrf_case_builder import build_case_from_era5
from wrf_jax.differentiable.rollout import init_state_from_assembly
from wrf_jax.runtime import assemble_runtime

MISSING = -888888.0
WRF_DATE = "%Y-%m-%d_%H:%M:%S"


def _set_namelist(text: str, section: str, values: dict[str, str]) -> str:
    """Set (or add) ``key = value`` entries in one ``&section`` of a namelist."""
    match = re.search(rf"(&{section}\b.*?\n)(.*?)(^\s*/\s*$)", text, flags=re.S | re.M | re.I)
    if match is None:
        return text.rstrip() + f"\n\n&{section}\n" + "".join(f" {k} = {v},\n" for k, v in values.items()) + "/\n"
    body = match.group(2)
    for key, value in values.items():
        line = f" {key:<35s} = {value},\n"
        pattern = rf"^\s*{key}\s*=.*\n"
        body, n = re.subn(pattern, line, body, flags=re.M | re.I)
        if n == 0:
            body += line
    return text[:match.start(2)] + body + text[match.end(2):]


def fortran_namelist(text: str) -> str:
    """Adapt the case builder's namelist to the WRF 4.5 registry.

    ``hypsometric_opt`` is a ``&domains`` entry in WRF 4.5, and ``use_q_diabatic``
    does not exist there (its value 0 is the 4.5 behaviour).
    """
    match = re.search(r"^\s*hypsometric_opt\s*=\s*([^,\n]+),?\s*\n", text, flags=re.M | re.I)
    text = re.sub(r"^\s*(hypsometric_opt|use_q_diabatic)\s*=.*\n", "", text, flags=re.M | re.I)
    if match:
        text = _set_namelist(text, "domains", {"hypsometric_opt": match.group(1).strip()})
    # The zero-WPS input is terrain-following (C1 = 1, C2 = 0), not WRF 4's default hybrid,
    # and its base state is isothermal at 200 K aloft with no stratospheric layer.
    return _set_namelist(text, "dynamics", {"hybrid_opt": "0", "iso_temp": "200.", "base_pres_strat": "0.",
                                            "base_lapse_strat": "-11."})


_AXIS = {"west_east": "X", "west_east_stag": "X", "south_north": "Y", "south_north_stag": "Y",
         "bottom_top": "Z", "bottom_top_stag": "Z", "soil_layers_stag": "Z"}
_BDY_STAGGER = {"U": "X", "V": "Y", "W": "Z", "PH": "Z"}


def mark_v4(path: Path) -> None:
    """Make a zero-WPS wrfinput/wrfbdy copy readable by Fortran WRF 4.5.

    WRF's netCDF reader skips variables without ``FieldType``/``MemoryOrder``
    attributes (leaving them zero), accepts input only with a V4 ``TITLE``, checks
    ``HYBRID_OPT`` (the files are terrain-following), reads the untagged map factors
    ``MAPFAC_M/U/V`` (equal to the x versions on the Mercator grid), the prognostic
    potential temperature as ``THM``/``THM_B*`` (WRF 4 names; copies of ``T``), the
    inverse v-point map factor ``MF_VX_INV`` and inverse grid spacings ``RDX``/``RDY``
    that real.exe writes, and the
    boundary time metadata. Values are not changed.
    """
    with netCDF4.Dataset(path, "r+") as nc:
        title = nc.getncattr("TITLE") if "TITLE" in nc.ncattrs() else ""
        if " V4." not in title:
            nc.setncattr("TITLE", f"OUTPUT FROM {title} (WRF-JAX ZERO-WPS) V4.5.0")
        nc.setncattr("HYBRID_OPT", np.int32(0))
        boundary = "bdy_width" in nc.dimensions
        if not boundary:
            # Base state of wrf_case_builder: T = max(200 K, T00 + TLP ln(p/p00)), no stratospheric layer.
            for name, value in (("tiso", 200.0), ("tlp_strat", -11.0), ("p_strat", 0.0)):
                for key in (name, name.upper()):
                    if key not in nc.variables:
                        nc.createVariable(key, "f4", ("Time",))[:] = value
            for name, src in (("MAPFAC_M", "MAPFAC_MX"), ("MAPFAC_U", "MAPFAC_UX"), ("MAPFAC_V", "MAPFAC_VX"),
                              ("THM", "T")):
                if src in nc.variables and name not in nc.variables:
                    var = nc.createVariable(name, "f4", nc[src].dimensions)
                    var[:] = nc[src][:]
            # Fields real.exe writes and WRF 4 reads instead of recomputing: 1/msfvx and
            # the inverse grid spacings. Without RDX/RDY (read as zero) the acoustic step
            # divides by zero and the first time step turns the whole state into NaN.
            if "MAPFAC_VX" in nc.variables and "MF_VX_INV" not in nc.variables:
                var = nc.createVariable("MF_VX_INV", "f4", nc["MAPFAC_VX"].dimensions)
                var[:] = 1.0 / np.asarray(nc["MAPFAC_VX"][:])
            for name, attr in (("RDX", "DX"), ("RDY", "DY")):
                if name not in nc.variables and attr in nc.ncattrs():
                    nc.createVariable(name, "f4", ("Time",))[:] = 1.0 / float(nc.getncattr(attr))
        else:
            # WRF 4 reads the prognostic potential temperature boundaries as THM (dry theta' here).
            for src in [v for v in nc.variables if v.startswith("T_B")]:
                name = "THM" + src[1:]
                if name not in nc.variables:
                    nc.createVariable(name, "f4", nc[src].dimensions)[:] = nc[src][:]
            times = netCDF4.chartostring(nc["Times"][:])
            for key, shift in (("this", 0), ("next", 1)):
                name = f"md___{key}bdytimee_x_t_d_o_m_a_i_n_m_e_t_a_data_"
                if name not in nc.variables:
                    var = nc.createVariable(name, "S1", ("Time", "DateStrLen"))
                    for i in range(len(times)):
                        stamp = times[min(i + shift, len(times) - 1)]
                        if shift and i + 1 >= len(times):
                            stamp = (datetime.strptime(str(times[i]), WRF_DATE)
                                     + (datetime.strptime(str(times[i]), WRF_DATE)
                                        - datetime.strptime(str(times[i - 1]), WRF_DATE)
                                        if i else timedelta(hours=1))).strftime(WRF_DATE)
                        var[i] = netCDF4.stringtochar(np.array([str(stamp)], dtype="S19"))[0]
        for name, var in nc.variables.items():
            if name == "Times" or name.startswith("md___") or "FieldType" in var.ncattrs():
                continue
            dims = var.dimensions[1:]
            var.setncattr("FieldType", np.int32(106 if var.dtype.kind == "i" else 104))
            if boundary:
                base, side = name.split("_B")[0], name.rsplit("_", 1)[-1]
                edge = side[2:] if side.startswith("BT") else side[1:]
                order = edge + ("Z" if len(dims) == 3 else " ")
                stagger = _BDY_STAGGER.get(base, "")
            else:
                axes = [_AXIS[d] for d in dims if d in _AXIS]
                order = {0: "0  ", 1: "Z  ", 2: "XY ", 3: "XYZ"}[len(axes)]
                stagger = next((_AXIS[d] for d in dims if d.endswith("_stag")), "")
            var.setncattr("MemoryOrder", order)
            var.setncattr("description", name)
            var.setncattr("units", "")
            var.setncattr("stagger", stagger)


def match_input(text: str, wrfinput: Path) -> str:
    """Namelist entries that must equal the input file's (the land-category count)."""
    with netCDF4.Dataset(wrfinput) as nc:
        attrs = nc.ncattrs()
        # Without the attribute WRF infers the count from the land-use table name.
        defaults = {"MODIFIED_IGBP_MODIS_NOAH": 20, "USGS": 24}
        count = (int(nc.getncattr("NUM_LAND_CAT")) if "NUM_LAND_CAT" in attrs
                 else defaults.get(str(nc.getncattr("MMINLU")).strip()) if "MMINLU" in attrs else None)
        if count is not None:
            text = _set_namelist(text, "physics", {"num_land_cat": str(count)})
    return text


def _time_control(start: datetime, seconds: int, *, inputout_s: int) -> dict[str, str]:
    end = start + timedelta(seconds=seconds)
    values = {"run_days": "0", "run_hours": "0", "run_minutes": "0", "run_seconds": str(seconds)}
    for prefix, t in (("start", start), ("end", end)):
        values.update({f"{prefix}_year": f"{t.year:04d}", f"{prefix}_month": f"{t.month:02d}",
                       f"{prefix}_day": f"{t.day:02d}", f"{prefix}_hour": f"{t.hour:02d}",
                       f"{prefix}_minute": f"{t.minute:02d}", f"{prefix}_second": f"{t.second:02d}"})
    values.update({"history_interval": "100000", "write_input": ".true.",
                   "inputout_interval_s": str(inputout_s), "inputout_begin_s": str(inputout_s),
                   "input_outname": "'wrfinput_out_<date>'", "restart_interval": "100000",
                   "debug_level": "0"})
    return values


def _set_qrain(path: Path, rain_memory_order: np.ndarray) -> None:
    """Write ``(nx+1, nz, ny+1)`` padded memory-order rainwater into a wrfinput file."""
    with netCDF4.Dataset(path, "r+") as nc:
        if "QRAIN" not in nc.variables:  # the zero-WPS input carries only water vapour
            nc.createVariable("QRAIN", "f4", nc["QVAPOR"].dimensions)[:] = 0.0
        nz, ny, nx = nc["QRAIN"].shape[1:]
        nc["QRAIN"][0] = np.transpose(np.asarray(rain_memory_order)[:nx, :nz, :ny], (1, 2, 0))


def _write_ob_radar(path: Path, volume, lat_m: np.ndarray, lon_m: np.ndarray, when: datetime) -> int:
    """WRFDA radar ASCII (``da_read_obs_radar.inc``) for one site; returns reports written."""
    rlat, rlon, alt = volume.site
    dbz, dmask = np.asarray(volume.dbz), np.asarray(volume.dbz_mask)
    vr, vmask = np.asarray(volume.vr), np.asarray(volume.vr_mask)
    heights = np.asarray(volume.heights) + alt
    date = when.strftime(WRF_DATE)
    reports = []
    for i, j in zip(*np.nonzero(dmask.any(-1) | vmask.any(-1))):
        lines = [f"{'FM-128 RADAR':12s}   {date:19s}  {lat_m[i, j]:12.3f}  {lon_m[i, j]:12.3f}  "
                 f"{alt:8.1f}  {heights.size:6d}"]
        for k, h in enumerate(heights):
            rv = (vr[i, j, k], 0, RADIAL_VELOCITY_ERROR) if vmask[i, j, k] else (MISSING, -88, MISSING)
            rf = (max(float(dbz[i, j, k]), 0.0), 0, RADAR3D_ERROR_DBZ) if dmask[i, j, k] else (MISSING, -88, MISSING)
            lines.append(f"   {h:12.1f}{rv[0]:12.3f}{rv[1]:4d}{rv[2]:12.3f}  {rf[0]:12.3f}{rf[1]:4d}{rf[2]:12.3f}  ")
        reports.append("\n".join(lines))
    site = volume.provenance[0].get("site", "SYNT")
    header = (f"{'RADAR':5s}  {site:12s}{rlon:8.3f}  {rlat:8.3f}  {alt:8.1f}  {date:19s}"
              f"{len(reports):6d}{heights.size:6d}")
    sep = "#" + "-" * 79
    path.write_text("\n".join(["TOTAL NUMBER =  1", sep, sep, header, sep, sep, *reports]) + "\n")
    return len(reports)


def _wrfvar_namelist(case_namelist: str, when: datetime, *, ntmax: int, outer: int, variant: str) -> str:
    """WRFDA 3D-Var namelist: the case's domain/physics sections plus &wrfvar settings."""
    keep = []
    for section in ("time_control", "domains", "physics", "dynamics", "bdy_control"):
        match = re.search(rf"&{section}\b.*?^\s*/\s*$", case_namelist, flags=re.S | re.M | re.I)
        if match:
            keep.append(match.group(0))
    text = "\n\n".join(keep) + "\n"
    text = _set_namelist(text, "time_control", {
        **{f"start_{k}": f"{getattr(when, k):02d}" for k in ("year", "month", "day", "hour", "minute", "second")},
        **{f"end_{k}": f"{getattr(when, k):02d}" for k in ("year", "month", "day", "hour", "minute", "second")},
    })
    window = timedelta(minutes=3)
    wrfvar = {
        "wrfvar1": {"print_detail_radar": ".false."},
        "wrfvar3": {"ob_format": "2"},
        # With the generic CV3 background error WRFDA 4.5 has no hydrometeor control
        # variables (da_solve forces cloud_cv_options = 0), and it rejects direct
        # reflectivity (radar_rf_opt = 1) and hydrometeor retrieval (use_radar_rhv)
        # without them. The legal CV3 radar configurations are radial velocity ("rv")
        # and radial velocity plus water vapour retrieved from reflectivity ("rqv").
        "wrfvar4": {"use_radarobs": ".true.", "use_radar_rv": ".true.", "use_radar_rf": ".false.",
                    "use_radar_rqv": ".true." if variant == "rqv" else ".false."},
        # Same QC as the benchmark: radial velocity background check at 5 sigma, none on reflectivity.
        "wrfvar5": {"check_max_iv": ".true.", "max_error_rv": "5.0", "max_error_rf": "1000.0"},
        "wrfvar6": {"max_ext_its": str(outer), "ntmax": str(ntmax), "eps": "0.01"},
        "wrfvar7": {"cv_options": "3", "cloud_cv_options": "0"},
        "wrfvar17": {"analysis_type": "'3D-VAR'"},
        "wrfvar18": {"analysis_date": f"'{when.strftime(WRF_DATE)}.0000'"},
        "wrfvar21": {"time_window_min": f"'{(when - window).strftime(WRF_DATE)}.0000'"},
        "wrfvar22": {"time_window_max": f"'{(when + window).strftime(WRF_DATE)}.0000'"},
    }
    for i in range(1, 23):
        values = wrfvar.get(f"wrfvar{i}", {})
        text += f"\n&wrfvar{i}\n" + "".join(f" {k} = {v},\n" for k, v in values.items()) + "/\n"
    for empty in ("fdda", "grib2", "namelist_quilt", "perturbation"):
        text += f"\n&{empty}\n/\n"
    return text


#: MPI launch prefix for a dmpar build (set from --mpi-ranks); empty runs the executable directly
#: with OpenMP threads (smpar build), as in the original baseline.
_MPI_PREFIX: list[str] = []


def mpi_ranks_for(nx: int, ny: int, cores: int) -> int:
    """Largest rank count WRF accepts: patches of at least 10 cells in x and y, at most ``cores``."""
    best = 1
    for px in range(1, max(nx // 10, 1) + 1):
        for py in range(1, max(ny // 10, 1) + 1):
            if px * py <= cores:
                best = max(best, px * py)
    return best


def _run(cmd: list[str], cwd: Path, log: str, threads: int) -> float:
    if _MPI_PREFIX:
        cmd = _MPI_PREFIX + cmd
        threads = 1
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "OMP_STACKSIZE": "512M"}
    t0 = perf_counter()
    with open(cwd / log, "w") as out:
        # WRF's physics (RRTMG) needs an unlimited main-thread stack under OpenMP.
        code = subprocess.run(["bash", "-c", "ulimit -s unlimited; exec " + " ".join(cmd)], cwd=cwd,
                              stdout=out, stderr=subprocess.STDOUT, env=env).returncode
    elapsed = perf_counter() - t0
    if code != 0:
        tail = (cwd / log).read_text(errors="replace")[-3000:]
        rsl = cwd / "rsl.error.0000"
        if rsl.exists():
            tail += "\n--- rsl.error.0000 ---\n" + rsl.read_text(errors="replace")[-3000:]
        raise RuntimeError(f"{cmd[0]} failed in {cwd} ({code}):\n{tail}")
    return elapsed


def _wrf_run(run_dir: Path, wrf_run: Path, case_dir: Path, initial: Path, namelist: str, start: datetime,
             nsteps: int, dt: int, threads: int) -> tuple[Path, float]:
    """Run wrf.exe ``nsteps`` steps from ``initial``; returns the state file at the end time."""
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    for item in wrf_run.iterdir():
        if item.is_file() and not item.name.startswith(("namelist", "wrfinput", "wrfbdy")):
            (run_dir / item.name).symlink_to(item.resolve())
    shutil.copy(initial, run_dir / "wrfinput_d01")
    shutil.copy(case_dir / "wrfbdy_d01", run_dir / "wrfbdy_d01")
    mark_v4(run_dir / "wrfinput_d01")
    mark_v4(run_dir / "wrfbdy_d01")
    namelist = match_input(namelist, run_dir / "wrfinput_d01")
    seconds = nsteps * dt
    # One extra step so the input-format output alarm at the target time rings.
    text = _set_namelist(namelist, "time_control", _time_control(start, seconds + dt, inputout_s=seconds))
    (run_dir / "namelist.input").write_text(text)
    elapsed = _run(["./wrf.exe"], run_dir, "wrf.log", threads)
    target = start + timedelta(seconds=seconds)
    out = run_dir / f"wrfinput_out_{target.strftime(WRF_DATE)}"
    if not out.exists():
        raise FileNotFoundError(f"{out} not written; files: {sorted(p.name for p in run_dir.iterdir())[:40]}")
    return out, elapsed


def _longitudes_180(path: Path) -> None:
    """Wrap longitudes to [-180, 180): WRFDA's map setup rejects the 0-360 ERA5 convention."""
    with netCDF4.Dataset(path, "r+") as nc:
        for attr in ("CEN_LON", "STAND_LON"):
            if attr in nc.ncattrs():
                nc.setncattr(attr, np.float32(normalize_lon_180(float(nc.getncattr(attr)))))
        for name in ("XLONG", "XLONG_U", "XLONG_V"):
            if name in nc.variables:
                nc[name][:] = normalize_lon_180(np.asarray(nc[name][:]))


def _fill_global_attrs(path: Path, reference: Path) -> None:
    """Copy global attributes missing or empty in ``path`` (WRF output leaves MMINLU empty)."""
    with netCDF4.Dataset(path, "r+") as nc, netCDF4.Dataset(reference) as ref:
        for attr in ref.ncattrs():
            value = nc.getncattr(attr) if attr in nc.ncattrs() else None
            if value is None or (isinstance(value, str) and not value.strip()):
                nc.setncattr(attr, ref.getncattr(attr))


def _wrfvar(run_dir: Path, wrfda: Path, wrf_run: Path, background: Path, volume, lat_m, lon_m,
            when: datetime, case_namelist: str, threads: int, ntmax: int, outer: int,
            variant: str, reference: Path) -> tuple[Path, float, dict]:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "da_wrfvar.exe").symlink_to((wrfda / "var/build/da_wrfvar.exe").resolve())
    (run_dir / "be.dat").symlink_to((wrfda / "var/run/be.dat.cv3").resolve())
    for table in ("LANDUSE.TBL", "VEGPARM.TBL", "SOILPARM.TBL", "GENPARM.TBL"):
        if (wrf_run / table).exists():
            (run_dir / table).symlink_to((wrf_run / table).resolve())
    shutil.copy(background, run_dir / "fg")
    _fill_global_attrs(run_dir / "fg", reference)
    mark_v4(run_dir / "fg")
    _longitudes_180(run_dir / "fg")
    case_namelist = match_input(case_namelist, run_dir / "fg")
    n_reports = _write_ob_radar(run_dir / "ob.radar", volume, lat_m, lon_m, when)
    (run_dir / "namelist.input").write_text(_wrfvar_namelist(case_namelist, when, ntmax=ntmax, outer=outer,
                                                                     variant=variant))
    elapsed = _run(["./da_wrfvar.exe"], run_dir, "wrfvar.log", threads)
    out = run_dir / "wrfvar_output"
    if not out.exists():
        raise FileNotFoundError(f"{out} not written")
    info = {"reports": n_reports, "wall_s": elapsed}
    stats = run_dir / "statistics"
    if stats.exists():
        info["statistics_tail"] = stats.read_text(errors="replace")[-1500:]
    cost = run_dir / "cost_fn"
    if cost.exists():
        info["cost_fn"] = cost.read_text(errors="replace").strip().splitlines()[-3:]
    return out, elapsed, info


def _load_state(case_dir: Path, wrfinput: Path, scratch: Path):
    """Read a Fortran-produced input-format file into the JAX state."""
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    for name in ("namelist.input", "wrfbdy_d01"):
        shutil.copy(case_dir / name, scratch / name)
    shutil.copy(wrfinput, scratch / "wrfinput_d01")
    with netCDF4.Dataset(scratch / "wrfinput_d01", "r+") as nc:
        with netCDF4.Dataset(case_dir / "wrfinput_d01") as ref:
            # Keep the case's start time so the assembly accepts the file; scoring ignores it.
            nc["Times"][:] = ref["Times"][:]
            # Case constants (land-use table name MMINLU, ISWATER, grid metadata,
            # dates): WRF writes some of them empty in its output.
            for attr in ref.ncattrs():
                nc.setncattr(attr, ref.getncattr(attr))
    return init_state_from_assembly(assemble_runtime(scratch))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", default="great_plains,milton,case3")
    p.add_argument("--physics-mode", choices=("conus", "dynamics_only"), default="conus")
    p.add_argument("--nx", type=int, default=44)
    p.add_argument("--ny", type=int, default=44)
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--dx", type=float, default=4000.0)
    p.add_argument("--dt", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--assim-steps", type=int, default=15)
    p.add_argument("--forecast-steps", type=int, default=30)
    p.add_argument("--ntmax", type=int, default=50, help="WRFDA inner iterations")
    p.add_argument("--outer", type=int, default=1, help="WRFDA outer loops (max_ext_its)")
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--variants", default="rv,rqv",
                   help="WRFDA CV3 radar configurations: rv (radial velocity), rqv (+ retrieved water vapour)")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--mpi-ranks", default="0",
                   help="0: OpenMP (smpar build, --threads); N or 'auto': dmpar build under MPI with N ranks "
                        "('auto' = most ranks with patches >= 10 cells, at most --threads)")
    p.add_argument("--mpirun", default="mpirun --bind-to core --allow-run-as-root",
                   help="MPI launcher (with its options) for --mpi-ranks")
    p.add_argument("--wrf-run", type=Path, required=True, help="WRF/run with wrf.exe and tables")
    p.add_argument("--wrfda", type=Path, required=True, help="WRFDA source tree with var/build/da_wrfvar.exe")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ranks = (mpi_ranks_for(args.nx, args.ny, args.threads) if args.mpi_ranks == "auto"
             else int(args.mpi_ranks))
    if ranks > 0:
        _MPI_PREFIX[:] = args.mpirun.split() + ["-np", str(ranks)]
    print(f"[wrfda] launch: {'MPI ' + str(ranks) + ' ranks' if ranks else f'OpenMP {args.threads} threads'}",
          flush=True)

    for case_key in map(str.strip, args.cases.split(",")):
        case = CASES[case_key]
        data_dir = args.data_root / case.subdir
        nominal_start = _time(case.first_scan)
        nominal = [nominal_start + timedelta(minutes=m) for m in (0, 5, 15)]
        if args.offline:
            start, n_assim, n_forecast = nominal_start, args.assim_steps, args.forecast_steps
        else:
            start, n_assim, n_forecast = _observed_times(case, data_dir, nominal, args.dt)
        cut = start + timedelta(seconds=n_assim * args.dt)
        ds, era5 = _background_ds(case, data_dir, start, args.offline)
        case_dir = Path(build_case_from_era5(ds, args.cases_dir / case_key, nx=args.nx, ny=args.ny, nz=args.nz,
                                        dx=args.dx, dt=args.dt, physics_mode=args.physics_mode))
        assembly = assemble_runtime(case_dir)
        raw_state = init_state_from_assembly(assembly)
        static = extract_static_fields(assembly)
        nx, _, ny, _ = raw_state.as_dict()["moist"].shape
        lat, lon = extract_lat_lon_2d(static, nx=nx, ny=ny)
        lat_m, lon_m = np.asarray(lat).T, normalize_lon_180(np.asarray(lon)).T
        interior = np.zeros((nx, ny), dtype=bool)
        interior[5: args.nx - 5, 5: args.ny - 5] = True
        radars = [_radar_scan(case, data_dir, s, lat, lon, interior, offline=args.offline) for s in nominal]
        volumes = [_radar3d_scan(case, data_dir, s, lat, lon, interior, args.dx, offline=args.offline)
                   for s in nominal]
        h3d = _radar3d_operator(static, volumes[0], lat, lon)

        # Same seeded background as benchmark_real_cases.run_case (seed index 0).
        rng = np.random.default_rng(args.seed)
        basis = _rain_basis(raw_state, static, interior)
        rain = raw_state.as_dict()["moist"][..., 3] + RAIN_SCALE * rng.uniform(0.75, 1.25) * basis
        work = args.work_dir / case_key
        work.mkdir(parents=True, exist_ok=True)
        background = work / "wrfinput_bg"
        shutil.copy(case_dir / "wrfinput_d01", background)
        _set_qrain(background, np.asarray(rain))
        namelist = fortran_namelist((case_dir / "namelist.input").read_text())

        timings, info, methods = {}, {}, {}

        def score(name, path, verify_volume=volumes[2], verify_radar=radars[2]):
            state = _load_state(case_dir, path, work / f"score_{name}")
            scores = _radar_scores(observe_composite_reflectivity_dbz(state, static), verify_radar, args.dx)
            scores.update(_radar3d_scores(h3d, state, verify_volume))
            return scores

        print(f"[{case_key}] WRF without DA ({n_assim + n_forecast} steps)", flush=True)
        noda, timings["wrf_noda_s"] = _wrf_run(work / "noda", args.wrf_run, case_dir, background, namelist,
                                               start, n_assim + n_forecast, args.dt, args.threads)
        methods["wrf_noda"] = score("wrf_noda", noda)
        for variant in map(str.strip, args.variants.split(",")):
            name, vdir, t_v, i_v = f"wrfda_3dvar_{variant}", work / variant, {}, {}
            print(f"[{case_key}] {name}: 3D-Var at {_iso(start)}", flush=True)
            an0, t_v["wrfvar_t0_s"], i_v["t0"] = _wrfvar(vdir / "var0", args.wrfda, args.wrf_run, background,
                                                         volumes[0], lat_m, lon_m, start, namelist,
                                                         args.threads, args.ntmax, args.outer, variant,
                                                         background)
            fg1, t_v["wrf_window_s"] = _wrf_run(vdir / "window", args.wrf_run, case_dir, an0, namelist,
                                                start, n_assim, args.dt, args.threads)
            print(f"[{case_key}] {name}: 3D-Var at {_iso(cut)}", flush=True)
            an1, t_v["wrfvar_t1_s"], i_v["t1"] = _wrfvar(vdir / "var1", args.wrfda, args.wrf_run, fg1,
                                                         volumes[1], lat_m, lon_m, cut, namelist,
                                                         args.threads, args.ntmax, args.outer, variant,
                                                         background)
            final, t_v["wrf_forecast_s"] = _wrf_run(vdir / "forecast", args.wrf_run, case_dir, an1, namelist,
                                                    cut, n_forecast, args.dt, args.threads)
            t_v["da_cycle_total_s"] = t_v["wrfvar_t0_s"] + t_v["wrf_window_s"] + t_v["wrfvar_t1_s"]
            i_v["t1"]["analysis_fit_to_assimilated"] = score(f"{name}_an1", an1, volumes[1], radars[1])
            methods[name] = {**score(name, final), "timings_s": t_v, "da_info": i_v}
            timings[name] = t_v
            s = methods[name]
            print(f"  [{name}] radar RMSE={s['radar_rmse_dbz']:.3f} dBZ, dbz3d RMSE={s['dbz3d_rmse']}, "
                  f"vr3d RMSE={s['vr3d_rmse']}, cycle {t_v['da_cycle_total_s']:.1f} s", flush=True)
        report = {
            "case": case_key, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "physics_mode": args.physics_mode, "grid_shape": [args.nx, args.ny, args.nz],
            "dx_km": args.dx / 1000, "dt_s": args.dt, "assimilation_steps": n_assim,
            "forecast_steps": n_forecast, "initial_conditions": era5, "threads": args.threads,
            "mpi_ranks": ranks, "mpi_launcher": " ".join(_MPI_PREFIX),
            "cpu": subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True,
                                  text=True).stdout.strip(),
            "wrfda": {"cv_options": 3, "cloud_cv_options": 0, "use_radar_rv": True, "use_radar_rf": False,
                      "variants": {"rv": "use_radar_rv (CV3)", "rqv": "use_radar_rv + use_radar_rqv (CV3)"},
                      "not_run": "use_radar_rf / use_radar_rhv need cloud control variables (CV5/CV7 with a "
                                 "domain-specific be.dat from gen_be); WRFDA 4.5 disables them for CV3",
                      "ntmax": args.ntmax, "outer_loops": args.outer,
                      "rf_obs": "3D superobs, values below 0 dBZ passed as 0 dBZ",
                      "errors": {"rf_dbz": RADAR3D_ERROR_DBZ, "rv_ms": RADIAL_VELOCITY_ERROR}},
            "timings_s": timings, "methods": methods,
        }
        out = args.out_dir / f"wrfda_baseline_{case_key}.json"
        out.write_text(json.dumps(report, indent=2, default=float) + "\n")
        print(f"[{case_key}] {json.dumps(timings)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
