"""Twin experiment: 4D-Var estimation of spatially varying Thompson rain parameters.

The question: can radar 4D-Var through the differentiable WRF recover a
*per-column* microphysics parameter field, and does carrying the recovered field
into the forecast ("local physics at forecast time") beat a state-only analysis?

Parameters (log multipliers, one value per model column, zero = WRF Thompson):

* ``mp_log_vtr``: rain terminal velocity coefficient ``a_v`` (both moments),
* ``mp_log_evr``: rain evaporation rate (before WRF's limiters).

They live in the model state as constant 2D arrays (augmented state,
``d theta / dt = 0``), so the existing tangent-linear and adjoint steps carry
them with no new derivative code: the step's TL is the identity on ``theta``
and the adjoint accumulates the sensitivity of every later observation onto it.

Prior. ``theta = L w`` with ``w ~ N(0, I)``: a smooth Gaussian field (same
filter family as the state B) with standard deviations ``sigma_v``, ``sigma_e``
and a *negative* point correlation ``rho`` between the two. Physically, a
regime with larger drops (fewer CCN, more collision-coalescence) has both faster
fall speeds and less evaporation per unit rain mass, so the two errors are
anticorrelated. The truth field is one draw from this prior (fair twin).

Experiments (same truth, observations, first guess and B; strong constraint):

* ``noda``          first guess, ``theta = 0``,
* ``state``         4D-Var on the initial state, ``theta = 0`` (standard practice),
* ``state_param``   4D-Var on the initial state and ``theta``,
* ``oracle``        4D-Var on the initial state with ``theta = theta_true`` (upper bound).

Every analysis is then forecast with its own ``theta``; ``state_param`` is also
forecast with ``theta`` reset to zero, to separate the better initial state from
the parameter carried into the forecast. Scores are against the truth run.

Observations are 3D reflectivity on model levels in the scored interior every
``--obs-every`` steps, with Gaussian noise. Clear air is floored smoothly at
0 dBZ so precipitation-free points still say "no rain here".

Posterior. The CG coefficients give Ritz pairs ``(lambda_i, y_i)`` of the
Gauss-Newton Hessian ``A = I + J^T J`` at no extra cost (the Lanczos
connection used for the LMP preconditioner). Then
``A^{-1} ~= I - sum_i (1 - 1/lambda_i) y_i y_i^T`` and the variance reduction
of ``theta`` is ``sum_i (1 - 1/lambda_i) (L y_i^w)^2`` per column: a map of
where the radar data actually constrain the microphysics.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_real_cases as B  # noqa: E402
from wrf_jax.core.state import ModelState  # noqa: E402
from wrf_jax.da.obs_operators import observe_radar_reflectivity_dbz  # noqa: E402

PARAMS = ("mp_log_evr", "mp_log_vtr")  # sorted, like ModelState names
VT, EV = 1, 0  # theta[VT] -> mp_log_vtr, theta[EV] -> mp_log_evr
MP_ONLY = {"cu_physics": 0, "ra_lw_physics": 0, "ra_sw_physics": 0, "bl_pbl_physics": 0,
           "sf_sfclay_physics": 0, "sf_surface_physics": 0}


def with_params(state: ModelState, theta) -> ModelState:
    values = state.as_dict()
    values.update({PARAMS[0]: theta[0], PARAMS[1]: theta[1]})
    names = tuple(sorted(values))
    return ModelState(names, tuple(values[n] for n in names), state.time)


def params_of(state: ModelState):
    d = state.as_dict()
    return jnp.stack([d[PARAMS[0]], d[PARAMS[1]]])


class ParamPrior:
    """``theta = L w``: smooth, unit-variance per field, DSD-coupled cross-correlation."""

    def __init__(self, taper, sigma_cells, sigma_v, sigma_e, rho):
        self.taper = jnp.asarray(taper, jnp.float32)
        self.sigma_cells, self.sigma_v, self.sigma_e, self.rho = sigma_cells, sigma_v, sigma_e, rho
        nx, ny = self.taper.shape
        delta = jnp.zeros((1, nx, ny)).at[0, nx // 2, ny // 2].set(1.0)
        self.norm = 1.0 / float(jnp.sqrt(jnp.sum(self._blur(delta) ** 2)))

    def _blur(self, w):
        return B._gaussian_blur_1d_symmetric(B._gaussian_blur_1d_symmetric(w, self.sigma_cells, 1),
                                             self.sigma_cells, 2)

    def __call__(self, w):
        s = self._blur(w) * self.norm
        vt = self.sigma_v * s[0]
        ev = self.sigma_e * (self.rho * s[0] + np.sqrt(1.0 - self.rho ** 2) * s[1])
        out = jnp.zeros_like(s)
        out = out.at[VT].set(vt).at[EV].set(ev)
        return out * self.taper


def softfloor_dbz(state, static):
    dbz = observe_radar_reflectivity_dbz(state, static)
    return 2.0 * jax.nn.softplus(dbz / 2.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--case", default="great_plains", choices=tuple(B.CASES))
    p.add_argument("--physics", choices=("mp_only", "conus"), default="mp_only")
    p.add_argument("--nx", type=int, default=28)
    p.add_argument("--ny", type=int, default=28)
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--dx", type=float, default=4000.0)
    p.add_argument("--dt", type=int, default=20)
    p.add_argument("--spinup", type=int, default=6, help="truth steps before the window opens")
    p.add_argument("--window", type=int, default=18, help="assimilation window, steps")
    p.add_argument("--obs-every", type=int, default=3)
    p.add_argument("--forecast", type=int, default=36, help="forecast steps after the window")
    p.add_argument("--obs-error", type=float, default=5.0, help="dBZ")
    p.add_argument("--outer", type=int, default=3)
    p.add_argument("--inner", type=int, default=12)
    p.add_argument("--ritz", type=int, default=8)
    p.add_argument("--cycles", type=int, default=1, help="assimilation cycles; parameters persist between them")
    p.add_argument("--derivative-dispatch", choices=("compiled", "per_kernel", "per_stage"), default="compiled",
                   help="compiled: each step's TL/AD is one fused XLA program (fast once compiled; the conus "
                        "AD did not finish compiling in 2 h on an H100); per_kernel: differentiate through the "
                        "per-kernel jitted step, as the benchmark does without --jit-derivative; per_stage: "
                        "outside jit, but each model stage's derivative is its own compiled program "
                        "(direct_step.stage_jit)")
    p.add_argument("--physics-overrides", default="",
                   help="k=v,... namelist overrides on top of --physics conus (scheme bisection)")
    p.add_argument("--adjoint-check", type=int, default=0,
                   help="after the truth run, check one-step TL/AD finiteness on the first N truth states, "
                        "print a debug_nans traceback for the first failure, and exit")
    p.add_argument("--derivative-gate", type=int, default=0,
                   help="before assimilating, check one-step TL/AD finiteness and the dot test (rel <= 1e-5) on "
                        "the first N truth states; stop if any fails, otherwise continue")
    p.add_argument("--nystrom", type=int, default=0,
                   help="rank of a randomized Nystrom GN Hessian from one batched TL/AD sweep at outer 1; "
                        "preconditions every outer loop (including the first) and gives the posterior")
    p.add_argument("--nystrom-oversample", type=int, default=8)
    p.add_argument("--nystrom-param-probes", type=int, default=0,
                   help="how many of the Nystrom probes are drawn inside the parameter block")
    p.add_argument("--no-reorth", action="store_true",
                   help="disable full reorthogonalization of CG residuals (on by default: float32 CG on this "
                        "problem otherwise loses orthogonality and its Ritz pairs collapse into ghosts)")
    p.add_argument("--mr-gradient", choices=("fine", "coarse"), default="fine",
                   help="with --inner-grid coarse: 'fine' keeps the exact fine gradient on the right-hand side "
                        "(inconsistent quadratic model); 'coarse' uses the coarse adjoint for the observation term "
                        "too, so the inner problem is the consistent multi-incremental quadratic (Courtier et al. 1994)")
    p.add_argument("--inner-grid", choices=("fine", "coarse"), default="fine",
                   help="coarse: multi-resolution Gauss-Newton. The CG Hessian products use the TL/AD of the "
                        "same model on a 2x coarser grid (restriction R, prolongation P); the gradient, the "
                        "control and the nonlinear outer loop stay on the fine grid")
    p.add_argument("--lmp", action="store_true", help="precondition outer loops >= 2 with outer-1 Ritz pairs")
    p.add_argument("--cg-tol", type=float, default=1e-3, help="relative residual for CG termination")
    p.add_argument("--trust-region", action="store_true",
                   help="Steihaug-Toint CG: stop the inner solve at a trust radius (preconditioner norm) "
                        "adapted by the ratio of actual to predicted decrease")
    p.add_argument("--tr-radius0", type=float, default=30.0, help="initial trust radius (whitened units)")
    p.add_argument("--sigma-v", type=float, default=0.3)
    p.add_argument("--sigma-e", type=float, default=0.5)
    p.add_argument("--rho", type=float, default=-0.5)
    p.add_argument("--corr-cells", type=float, default=2.0)
    p.add_argument("--bg-error-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--debug-nans", action="store_true", help="trap the first NaN of a failing tangent step")
    p.add_argument("--rain-threshold", type=float, default=2.0e-4,
                   help="kg/kg; columns whose max qr in the window exceeds it count as rainy (seed is 1e-4)")
    p.add_argument("--experiments", default="state,state_param,oracle")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / f"twin_{args.case}_{args.physics}.json"
    report: dict = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    "hardware": [d.device_kind for d in jax.devices()]}

    def save():
        out_json.write_text(json.dumps(report, indent=1))

    t_start = perf_counter()
    # ---------------------------------------------------------------- case
    case = B.CASES[args.case]
    data_dir = args.data_root / case.subdir
    nominal_start = B._time(case.first_scan)
    nominal = [nominal_start + timedelta(minutes=m) for m in (0, 5, 15)]
    start, _, _ = B._observed_times(case, data_dir, nominal, args.dt)
    ds, era5 = B._background_ds(case, data_dir, start, False)
    case_dir = B.build_case_from_era5(
        ds, args.cases_dir / f"twin_{args.case}_{args.physics}", nx=args.nx, ny=args.ny, nz=args.nz,
        dx=args.dx, dt=args.dt, physics_mode="conus",
        physics_overrides=MP_ONLY if args.physics == "mp_only" else (
            {k: int(v) for k, v in (kv.split("=") for kv in args.physics_overrides.split(",") if kv)} or None))
    assembly = B.assemble_runtime(case_dir)
    raw = B.init_state_from_assembly(assembly)
    static = B.extract_static_fields(assembly)
    nx, _, ny, _ = raw.as_dict()["moist"].shape
    lat, lon = B.extract_lat_lon_2d(static, nx=nx, ny=ny)
    interior = np.zeros((nx, ny), dtype=bool)
    interior[5: args.nx - 5, 5: args.ny - 5] = True
    taper = np.asarray(B._gaussian_blur_1d_symmetric(
        B._gaussian_blur_1d_symmetric(jnp.asarray(interior, jnp.float32)[None], 1.0, 1), 1.0, 2)[0])
    taper = taper * interior / taper.max()  # the repo filter is variance-, not gain-normalized
    cs = B._control_space("full", raw, static, interior)
    prior = ParamPrior(taper, args.corr_cells, args.sigma_v, args.sigma_e, args.rho)
    report["case"] = {"name": case.name, "start_utc": B._iso(start), "era5": era5,
                      "grid": [nx, args.nz, ny], "physics": args.physics,
                      "state_arrays": list(raw.array_names)}
    print(f"[twin] {case.name} {args.physics} {jax.devices()} arrays={raw.array_names}", flush=True)

    per_kernel = B.make_differentiable_step(assembly, smooth_physics=True)
    step = jax.jit(per_kernel)
    tangent, adjoint = B._derivative_ops(per_kernel, compiled=args.derivative_dispatch == "compiled",
                                         stages=args.derivative_dispatch == "per_stage")
    coarse = None
    if args.inner_grid == "coarse":
        from wrf_jax.da.multires import restrict, transfer_pair
        case_c = B.build_case_from_era5(
            ds, args.cases_dir / f"twin_{args.case}_{args.physics}_coarse", nx=args.nx // 2, ny=args.ny // 2,
            nz=args.nz, dx=2 * args.dx, dt=args.dt, physics_mode="conus",
            physics_overrides=MP_ONLY if args.physics == "mp_only" else (
                {k: int(v) for k, v in (kv.split("=") for kv in args.physics_overrides.split(",") if kv)} or None))
        assembly_c = B.assemble_runtime(case_c)
        per_kernel_c = B.make_differentiable_step(assembly_c, smooth_physics=True)
        coarse = {"step": jax.jit(per_kernel_c), "ops": B._derivative_ops(
            per_kernel_c, compiled=args.derivative_dispatch == "compiled",
            stages=args.derivative_dispatch == "per_stage")}

    def h_comp(s):
        return B.observe_composite_reflectivity_dbz(s, static)

    h3 = jax.jit(lambda s: softfloor_dbz(s, static))

    @jax.jit
    def h3_tan(s, dx):
        return jax.jvp(lambda a: h3(ModelState(s.array_names, a, s.time)), (s.arrays,), (dx,))[1]

    @jax.jit
    def h3_adj(s, w):
        return jax.vjp(lambda a: h3(ModelState(s.array_names, a, s.time)), s.arrays)[1](w)[0]

    def check_derivatives(states):
        """One-step TL and AD finiteness along a trajectory; traceback for the first failure."""
        names = states[0].array_names
        key = np.random.default_rng(1)
        rows = []
        for k, st in enumerate(states):
            vec = tuple(jnp.asarray(key.standard_normal(a.shape), a.dtype) if jnp.issubdtype(a.dtype, jnp.floating)
                        else jnp.zeros_like(a) for a in st.arrays)
            g = adjoint(st, vec)
            d = tangent(st, vec)
            bad_ad = [n for n, a in zip(names, g) if not bool(jnp.all(jnp.isfinite(a)))]
            bad_tl = [n for n, a in zip(names, d) if not bool(jnp.all(jnp.isfinite(a)))]
            # Dot test <M v, v> = <v, M^T v>, accumulated in float64.
            fl = [jnp.issubdtype(a.dtype, jnp.floating) for a in vec]
            lhs = sum(float(np.vdot(np.asarray(a, np.float64), np.asarray(b, np.float64)))
                      for a, b, f in zip(d, vec, fl) if f)
            rhs = sum(float(np.vdot(np.asarray(a, np.float64), np.asarray(b, np.float64)))
                      for a, b, f in zip(vec, g, fl) if f)
            rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
            rows.append({"step": k, "adjoint_nonfinite": bad_ad, "tangent_nonfinite": bad_tl,
                         "dot_tl": lhs, "dot_ad": rhs, "dot_rel": rel})
            print(f"  [check] step {k}: adjoint non-finite {bad_ad} | tangent non-finite {bad_tl} | "
                  f"dot {lhs:.10e} vs {rhs:.10e} rel {rel:.2e}", flush=True)
            if bad_tl and not bad_ad:
                # Which input perturbation makes the tangent non-finite, then the first NaN primitive.
                for n_in in names:
                    only = tuple(a if n == n_in else jnp.zeros_like(a) for n, a in zip(names, vec))
                    out = tangent(st, only)
                    nf = [n for n, a in zip(names, out) if not bool(jnp.all(jnp.isfinite(a)))]
                    if nf:
                        print(f"    perturbation only on {n_in}: tangent non-finite {nf}", flush=True)
                zero_out = tangent(st, tuple(jnp.zeros_like(a) for a in vec))
                nz = [n for n, a in zip(names, zero_out) if not bool(jnp.all(jnp.isfinite(a)))]
                print(f"    zero perturbation: tangent non-finite {nz}", flush=True)
                import traceback
                jax.config.update("jax_debug_nans", True)
                try:
                    jax.jvp(lambda a: per_kernel(ModelState(names, a, st.time)).arrays, (st.arrays,), (vec,))
                    print("    debug_nans (tangent): no NaN raised eagerly", flush=True)
                except FloatingPointError:
                    print("    debug_nans (tangent) traceback:\n"
                          + "".join(traceback.format_exc().splitlines(True)[-80:]), flush=True)
                finally:
                    jax.config.update("jax_debug_nans", False)
                break
            if bad_ad:
                # Which incoming cotangent component makes the adjoint non-finite?
                for n_in in names:
                    only = tuple(a if n == n_in else jnp.zeros_like(a) for n, a in zip(names, vec))
                    out = adjoint(st, only)
                    nf = [n for n, a in zip(names, out) if not bool(jnp.all(jnp.isfinite(a)))]
                    if nf:
                        print(f"    cotangent only on {n_in}: non-finite {nf}", flush=True)
                import traceback
                jax.config.update("jax_debug_nans", True)
                try:
                    jax.vjp(lambda a: per_kernel(ModelState(names, a, st.time)).arrays, st.arrays)[1](vec)
                    print("    debug_nans: no NaN raised eagerly", flush=True)
                except FloatingPointError:
                    print("    debug_nans traceback:\n" + "".join(traceback.format_exc().splitlines(True)[-80:]),
                          flush=True)
                finally:
                    jax.config.update("jax_debug_nans", False)
                break
        report["derivative_check"] = rows
        save()
        return rows

    def run(state, n, keep=False):
        tape = []
        for _ in range(n):
            if keep:
                tape.append(state)
            state = step(state)
        return state, tape

    # ---------------------------------------------------------------- truth
    rng = np.random.default_rng(args.seed)
    radar0 = B._radar_scan(case, data_dir, nominal[0], lat, lon, interior, offline=False)
    # Same weak smooth rain seed as the benchmark (ERA5 has no rain and the control is a
    # log multiplier), then 3D-OI of the real radar: a realistic convective initial state.
    rain_seed = raw.as_dict()["moist"][..., 3] + B.RAIN_SCALE * B._rain_basis(raw, static, interior)
    seeded = B._oi_analysis(h_comp, B._replace_rain(raw, rain_seed), cs, radar0)
    theta_true = prior(jnp.asarray(rng.standard_normal((2, nx, ny)), jnp.float32))
    t0 = perf_counter()
    truth0, _ = run(with_params(seeded, theta_true), args.spinup)
    jax.block_until_ready(truth0.arrays)
    report["timing_s"] = {"truth_spinup_incl_compile": perf_counter() - t0}
    sc = truth0.as_dict().get("scalar")
    if sc is not None:
        report["case"]["nr_after_spinup_max"] = float(jnp.max(sc[..., 2]))
    truth_traj = [truth0]
    state = truth0
    span = args.cycles * args.window  # assimilation period; the forecast starts at its end
    for _ in range(span + args.forecast):
        state = step(state)
        truth_traj.append(state)
    obs_steps = list(range(0, args.window + 1, args.obs_every))
    mask3 = jnp.broadcast_to(jnp.asarray(interior)[:, None, :], h3(truth0).shape).astype(jnp.float32)
    # Cycle c assimilates the scans at c*W + k; a scan on a window boundary is used once.
    obs_abs = {}
    for c in range(args.cycles):
        for k in obs_steps:
            if c > 0 and k == 0:
                continue
            obs_abs[c * args.window + k] = (h3(truth_traj[c * args.window + k]) + args.obs_error
                                            * jnp.asarray(rng.standard_normal(mask3.shape), jnp.float32))
    w_obs = mask3 / args.obs_error
    n_obs = int(mask3.sum()) * len(obs_abs)
    rain_cols = np.asarray(jnp.max(jnp.stack([t.as_dict()["moist"][..., 3].max(axis=1)
                                              for t in truth_traj[: span + 1]]), axis=0) > args.rain_threshold) & interior
    report["truth"] = {"theta_rms": [float(jnp.sqrt(jnp.sum(theta_true[i] ** 2 * interior) / interior.sum()))
                                     for i in range(2)],
                       "theta_corr_vt_ev": float(np.corrcoef(np.asarray(theta_true[VT])[interior],
                                                             np.asarray(theta_true[EV])[interior])[0, 1]),
                       "rain_columns": int(rain_cols.sum()), "interior_columns": int(interior.sum()),
                       "obs_steps": obs_steps, "n_obs": n_obs}
    print(f"[twin] truth ready: {report['truth']}", flush=True)
    save()
    if args.adjoint_check:
        check_derivatives(truth_traj[: args.adjoint_check])
        raise SystemExit("adjoint check done")
    if args.derivative_gate:
        t_gate = perf_counter()
        rows = check_derivatives(truth_traj[: args.derivative_gate])
        failed = [r for r in rows if r["adjoint_nonfinite"] or r["tangent_nonfinite"] or not r["dot_rel"] <= 1e-5]
        report["derivative_gate"] = {"states": len(rows), "passed": not failed and len(rows) == args.derivative_gate,
                                     "seconds": perf_counter() - t_gate}
        save()
        print(f"[twin] derivative gate: {report['derivative_gate']}", flush=True)
        if not report["derivative_gate"]["passed"]:
            raise SystemExit("derivative gate failed")
    if rain_cols.sum() < 10:
        raise SystemExit("truth has (almost) no rain in the interior: the parameters are not observable")

    # ------------------------------------------------------- first guess
    xi = args.bg_error_scale * jnp.asarray(rng.standard_normal(cs.zeros().shape), jnp.float32)
    bg0 = with_params(cs.apply(truth0, cs.sqrt_b(xi)), jnp.zeros_like(theta_true))
    zero_theta = jnp.zeros_like(theta_true)
    n_v = cs.zeros().size
    n_w = theta_true.size
    report["controls"] = {"state": int(n_v), "parameters": int(n_w)}

    def unflat(u):
        return u[:n_v].reshape(cs.zeros().shape), u[n_v:].reshape(theta_true.shape)

    # ------------------------------------------------------------ 4D-Var
    def fit(kind, bg0, theta_mean, obs):
        """Strong-constraint incremental 4D-Var of one window; returns analysis x0 and diagnostics.

        ``bg0`` is the background at the window start, ``theta_mean`` the parameter prior
        mean (the previous cycle's estimate when cycling), ``obs`` maps window step -> scan.
        """
        estimate = kind == "state_param"
        theta_fixed = theta_true if kind == "oracle" else theta_mean

        def x0_of(u):
            v, w = unflat(u)
            theta = theta_fixed + (prior(w) if estimate else 0.0)
            return with_params(cs.apply(bg0, cs.sqrt_b(v)), theta)

        init_tan = jax.jit(lambda uu, du: jax.jvp(lambda z: x0_of(z).arrays, (uu,), (du,))[1])
        init_adj = jax.jit(lambda uu, g: jax.vjp(lambda z: x0_of(z).arrays, uu)[1](g)[0])

        def nonlinear(u):
            x = x0_of(u)
            states, deps = [x], {}
            for k in range(args.window + 1):
                if k in obs:
                    deps[k] = w_obs * (h3(x) - obs[k])
                if k < args.window:
                    x = step(x)
                    states.append(x)
            cost = 0.5 * float(jnp.vdot(u, u)) + 0.5 * sum(float(jnp.sum(d * d)) for d in deps.values())
            return cost, states, deps

        u = jnp.zeros(n_v + n_w, jnp.float32)
        cost, states, deps = nonlinear(u)
        hist, info = [cost], {"cg": [], "ritz": None}
        ritz_store, lmp = None, None
        print(f"  [{kind}] outer 0 J={cost:.6g}", flush=True)
        delta = args.tr_radius0
        for outer in range(args.outer):
            def jac(du):
                dx, out = init_tan(u, du), {}
                for k in range(args.window + 1):
                    if k in obs:
                        out[k] = w_obs * h3_tan(states[k], dx)
                    if k < args.window:
                        dx = tangent(states[k], dx)
                return out

            def jac_t(dy):
                g = tuple(jnp.zeros_like(a) for a in states[-1].arrays)
                for k in range(args.window, -1, -1):
                    if k < args.window:
                        g = adjoint(states[k], g)
                    if k in obs:
                        g = jax.tree_util.tree_map(jnp.add, g, h3_adj(states[k], w_obs * dy[k]))
                return init_adj(u, g)

            def locate_nan(state, dx):
                """Split the failing tangent by input component, then trap the first NaN."""
                names = state.array_names
                for keep in ("scalar", "moist", "t_2"):
                    only = tuple(a if n == keep else jnp.zeros_like(a) for n, a in zip(names, dx))
                    out = tangent(state, only)
                    nf = [n for n, a in zip(names, out) if not bool(jnp.all(jnp.isfinite(a)))]
                    print(f"    tangent with only d{keep}: non-finite {nf}", flush=True)
                if args.debug_nans:
                    import traceback
                    jax.config.update("jax_debug_nans", True)
                    try:
                        jax.jvp(lambda a: per_kernel(ModelState(names, a, state.time)).arrays,
                                (state.arrays,), (dx,))
                        print("    debug_nans: no NaN raised eagerly", flush=True)
                    except FloatingPointError:
                        print("    debug_nans traceback:\n" + "".join(traceback.format_exc().splitlines(True)[-60:]),
                              flush=True)
                    finally:
                        jax.config.update("jax_debug_nans", False)
                    raise SystemExit("stopped after NaN localization")

            def diagnose_tl(du):
                """Locate the first non-finite piece of the tangent-linear chain."""
                def bad(arrays, names):
                    return [n for n, a in zip(names, arrays) if not bool(jnp.all(jnp.isfinite(a)))]
                names = states[0].array_names
                dx = init_tan(u, du)
                print(f"    init_tan non-finite: {bad(dx, names)}", flush=True)
                for k in range(args.window + 1):
                    if k in obs:
                        hk = h3_tan(states[k], dx)
                        if not bool(jnp.all(jnp.isfinite(hk))):
                            print(f"    h3_tan non-finite at step {k}", flush=True)
                            return
                    if k < args.window:
                        if k == 0:
                            dx_prev = dx
                        dx_in = dx
                        dx = tangent(states[k], dx)
                        dx_prev = dx_in
                        b = bad(dx, names)
                        if b:
                            print(f"    tangent step {k} non-finite: {b}", flush=True)
                            locate_nan(states[k - 1], dx_prev)
                            return
                        dx_prev = dx
                g = jac_t({k: jnp.ones_like(v) for k, v in deps.items()})
                print(f"    tangent chain finite; adjoint finite: {bool(jnp.all(jnp.isfinite(g)))}", flush=True)

            jac_h, jac_t_h = jac, jac_t
            if coarse is not None:
                # Multi-resolution Gauss-Newton: Hessian products through the coarse TL/AD about the
                # coarse trajectory from R(x0); the right-hand side keeps the exact fine gradient.
                names = states[0].array_names
                if "rt" not in coarse:
                    like_c = restrict(names, states[0].arrays)
                    r_, rt_, p_, pt_ = transfer_pair(names, states[0].arrays, like_c)
                    coarse.update(r=jax.jit(r_), rt=jax.jit(rt_), p=jax.jit(p_), pt=jax.jit(pt_))
                xc = ModelState(names, coarse["r"](states[0].arrays), states[0].time)
                states_c = [xc]
                for _ in range(args.window):
                    xc = coarse["step"](xc)
                    states_c.append(xc)
                tan_c, adj_c = coarse["ops"]

                def jac_h(du):
                    dxc, out = coarse["r"](init_tan(u, du)), {}
                    for k in range(args.window + 1):
                        if k in obs:
                            out[k] = w_obs * h3_tan(states[k], coarse["p"](dxc))
                        if k < args.window:
                            dxc = tan_c(states_c[k], dxc)
                    return out

                def jac_t_h(dy):
                    g = tuple(jnp.zeros_like(a) for a in states_c[-1].arrays)
                    for k in range(args.window, -1, -1):
                        if k < args.window:
                            g = adj_c(states_c[k], g)
                        if k in obs:
                            g = jax.tree_util.tree_map(jnp.add, g, coarse["pt"](h3_adj(states[k], w_obs * dy[k])))
                    return init_adj(u, coarse["rt"](g))

            def hess(du):
                return du + jac_t_h(jac_h(du))

            rhs = -(u + (jac_t_h if args.mr_gradient == "coarse" else jac_t)(deps))
            if not bool(jnp.all(jnp.isfinite(rhs))):
                info["stop"] = "nonfinite_gradient"
                break
            # (P)CG from zero. Outer loop 1 is plain CG and keeps the Lanczos data
            # (q_k, alpha, beta) for Ritz pairs; with --lmp later outer loops are
            # preconditioned by those pairs (spectral LMP, Proposition 3).
            if args.nystrom and outer == 0:
                # One wide TL sweep + one wide AD sweep over all probes (vmap): rank-k
                # eigenpairs of G = J^T J. A = I + G, so (vectors, 1 + lam) is the LMP
                # preconditioner from the first outer loop on, and the posterior.
                from wrf_jax.da.fused_4dvar import nystrom_gn
                pkey = jax.random.PRNGKey(args.seed + 17)
                probes = None
                if estimate and args.nystrom_param_probes:
                    pw = jax.random.normal(jax.random.fold_in(pkey, 1), (args.nystrom_param_probes, n_w), jnp.float32)
                    probes = jnp.concatenate([jnp.zeros((args.nystrom_param_probes, n_v), jnp.float32), pw], axis=1)
                t_ny = perf_counter()
                vecs, lam = nystrom_gn(jac_h, jac_t_h, u, args.nystrom, pkey, oversample=args.nystrom_oversample,
                                       probes=probes)
                lam = jax.block_until_ready(lam)
                t_ny = perf_counter() - t_ny
                keep = np.asarray(lam) > 1e-3
                lmp = (vecs[keep], 1.0 + lam[keep]) if keep.any() else None
                ritz_store = (vecs, 1.0 + lam)
                share = [float(jnp.sum(vecs[i][n_v:] ** 2)) for i in range(vecs.shape[0])]
                info["nystrom"] = {"lam": [float(x) for x in lam], "param_share": share, "seconds": t_ny,
                                   "probes": args.nystrom + args.nystrom_oversample,
                                   "param_probes": args.nystrom_param_probes if estimate else 0}
                print(f"  [{kind}] nystrom k={args.nystrom} in {t_ny:.1f}s: lam={np.round(np.asarray(lam[:6]), 2)} "
                      f"param share={np.round(share[:6], 3)}", flush=True)
            precond = lmp if (lmp is not None and ((args.lmp and outer > 0) or args.nystrom)) else None

            def apply_p(r):
                if precond is None:
                    return r
                ys, th = precond
                ys, th = ys.astype(r.dtype), th.astype(r.dtype)   # Ritz data may be float64
                return r + ((1.0 / th - 1.0) * (ys @ r)) @ ys

            def mnorm2(x):
                # Squared norm induced by the preconditioner P (apply_p applies P^{-1}).
                if precond is None:
                    return float(jnp.vdot(x, x))
                ys, th = precond
                c = ys.astype(x.dtype) @ x
                return float(jnp.vdot(x, x) + jnp.sum((th.astype(x.dtype) - 1.0) * c * c))

            on_boundary = False
            du, r = jnp.zeros_like(u), rhs
            z = apply_p(r)
            pdir, rz, rr = z, float(jnp.vdot(r, z)), float(jnp.vdot(r, r))
            rr0, qs, alphas, betas = rr, [], [], []
            # Full reorthogonalization in the P-inner product (normalized pairs, z_j . r_j = 1).
            s0 = float(np.sqrt(rz))                  # Python float: keeps the control dtype
            rbasis, zbasis = [r / s0], [z / s0]
            t_cg = perf_counter()
            for it in range(args.inner):
                if precond is None:
                    qs.append(((-1) ** it) * r / np.sqrt(rr))
                assert pdir.dtype == u.dtype, f"CG direction dtype {pdir.dtype} != control dtype {u.dtype}"
                ap = hess(pdir)
                pap = float(jnp.vdot(pdir, ap))
                if not np.isfinite(pap) or pap <= 0:
                    print(f"  [{kind}] cg stopped: p^T A p = {pap}", flush=True)
                    if it == 0:
                        diagnose_tl(pdir)
                    break
                alpha = rz / pap
                if args.trust_region and mnorm2(du + alpha * pdir) >= delta * delta:
                    # Step to the trust-region boundary along pdir and stop (Steihaug-Toint).
                    a2 = mnorm2(pdir)
                    b2 = mnorm2(du + pdir) - mnorm2(du) - a2           # 2 <du, pdir>_M
                    c2 = mnorm2(du) - delta * delta
                    tau = (-b2 + np.sqrt(max(b2 * b2 - 4 * a2 * c2, 0.0))) / (2 * a2)
                    du, r = du + tau * pdir, r - tau * ap
                    rr, on_boundary = float(jnp.vdot(r, r)), True
                    print(f"  [{kind}] outer {outer + 1} cg {it + 1}: trust-region boundary |du|_M={delta:.4g}",
                          flush=True)
                    break
                du, r = du + alpha * pdir, r - alpha * ap
                if not args.no_reorth:
                    rb, zb = jnp.stack(rbasis), jnp.stack(zbasis)
                    for _ in range(2):
                        r = r - (zb @ r) @ rb
                rr = float(jnp.vdot(r, r))
                z = apply_p(r)
                rz_new = float(jnp.vdot(r, z))
                if not args.no_reorth and rz_new > 0:
                    rbasis.append(r / float(np.sqrt(rz_new)))
                    zbasis.append(z / float(np.sqrt(rz_new)))
                alphas.append(alpha)
                betas.append(rz_new / rz)
                print(f"  [{kind}] outer {outer + 1} {'pcg' if precond is not None else 'cg'} {it + 1}: "
                      f"|r|/|r0|={np.sqrt(rr / rr0):.3e}", flush=True)
                if rr < args.cg_tol ** 2 * rr0:
                    break
                pdir, rz = z + (rz_new / rz) * pdir, rz_new
            info["cg"].append({"iters": len(alphas), "rel": float(np.sqrt(rr / rr0)), "preconditioned": precond is not None,
                               "seconds": perf_counter() - t_cg})
            if outer == 0 and alphas and qs and not args.nystrom:
                m = min(len(alphas), len(qs))
                from wrf_jax.da.fused_4dvar import ritz_from_cg

                vecs, theta_r, bound = ritz_from_cg(jnp.stack(qs[:m]), jnp.asarray(alphas), jnp.asarray(betas),
                                                    m, min(args.ritz, m))
                vecs, theta_r = vecs.astype(u.dtype), theta_r.astype(u.dtype)
                from wrf_jax.da.fused_4dvar import orthonormal_ritz
                vecs, theta_r, kept = orthonormal_ritz(vecs, theta_r, bound)
                bound = jnp.asarray(bound)[np.asarray(kept)]
                ritz_store = (vecs, theta_r)
                good = np.asarray(theta_r) > 1.0
                lmp = (vecs[good], theta_r[good]) if good.any() else None
                info["ritz"] = {"values": [float(x) for x in theta_r], "bounds": [float(x) for x in bound]}
            # Gauss-Newton quadratic model along the step: q(s) = -s rhs.du + s^2/2 du.A du, with
            # A du = rhs - r (CG from zero). The ratio of actual to predicted decrease measures how
            # far the linearization holds. Backtrack while J keeps falling (not just until it
            # first falls): each trial costs one forward window, far less than the inner loop.
            g_du = -float(jnp.vdot(rhs, du))
            du_a_du = float(jnp.vdot(du, rhs - r))
            accepted, best, steps = False, None, []
            for scale in (1.0, 0.5, 0.25, 0.125):
                trial = u + scale * du
                c, st, dp = nonlinear(trial)
                pred = scale * g_du + 0.5 * scale * scale * du_a_du
                ratio = (c - cost) / pred if pred < 0 else float("nan")
                steps.append({"scale": scale, "J": c, "predicted_dJ": pred, "ratio": ratio})
                print(f"  [{kind}] outer {outer + 1} step {scale}: J={c:.6g} predicted dJ={pred:.4g} "
                      f"actual dJ={c - cost:.4g} ratio={ratio:.3f}", flush=True)
                if not np.isfinite(c):
                    continue
                if best is not None and c >= best[0]:
                    break                                   # J rose again: keep the previous scale
                if c < cost:
                    best = (c, trial, st, dp, scale)
                    if ratio > 0.75:
                        break                               # linear model trusted: take the step
            if args.trust_region:
                rho1 = steps[0]["ratio"]
                step_m = float(np.sqrt(mnorm2(du)))
                if not (np.isfinite(rho1) and rho1 > 0.25):
                    delta = 0.25 * step_m
                elif rho1 > 0.75 and on_boundary:
                    delta = 2.0 * delta
                print(f"  [{kind}] outer {outer + 1} trust radius -> {delta:.4g} (ratio {rho1:.3f}, "
                      f"boundary {on_boundary})", flush=True)
                info.setdefault("trust_radius", []).append(delta)
            if best is not None:
                cost, u, states, deps, _ = best
                accepted = True
            info.setdefault("steps", []).append({"step_norm": float(jnp.linalg.norm(du)), "trials": steps,
                                                 "accepted_scale": best[4] if best else None})
            hist.append(cost)
            if not accepted:
                info["stop"] = "no_descent"
                break
        info["cost"] = hist
        info["obs_term_final"] = 0.5 * sum(float(jnp.sum(d * d)) for d in deps.values())
        _, w = unflat(u)
        theta_hat = theta_fixed + (prior(w) if estimate else 0.0)
        post = None
        if estimate and ritz_store is not None:
            vecs, lam = ritz_store
            red = jnp.zeros_like(theta_true)
            for i in range(vecs.shape[0]):
                li = float(lam[i])
                if li > 1.0:
                    red = red + (1.0 - 1.0 / li) * prior(unflat(vecs[i])[1]) ** 2
            post = red
        return states[0], theta_hat, info, post

    def scores(traj, label):
        """Errors vs truth over the forecast, every obs_every steps after the assimilation period."""
        rows = []
        for k in range(0, args.forecast + 1, args.obs_every):
            s, t = traj[k], truth_traj[span + k]
            dz = (h3(s) - h3(t)) * mask3
            echo = mask3 * ((h3(t) > 15) | (h3(s) > 15))
            th_err = (s.as_dict()["t_2"][:, 0, :] - t.as_dict()["t_2"][:, 0, :]) * interior
            qr_err = (s.as_dict()["moist"][..., 3] - t.as_dict()["moist"][..., 3]) * mask3
            comp = (h_comp(s) - h_comp(t)) * interior
            rows.append({
                "lead_min": k * args.dt / 60.0,
                "dbz3d_rmse": float(jnp.sqrt(jnp.sum(dz ** 2) / mask3.sum())),
                "dbz3d_echo_rmse": float(jnp.sqrt(jnp.sum((dz * echo) ** 2) / jnp.maximum(echo.sum(), 1))),
                "composite_rmse": float(jnp.sqrt(jnp.sum(comp ** 2) / interior.sum())),
                "theta_sfc_rmse": float(jnp.sqrt(jnp.sum(th_err ** 2) / interior.sum())),
                "qr_rmse_gkg": 1e3 * float(jnp.sqrt(jnp.sum(qr_err ** 2) / mask3.sum())),
            })
        print(f"  [{label}] " + " ".join(f"{r['lead_min']:.0f}m:{r['dbz3d_rmse']:.2f}" for r in rows), flush=True)
        return rows

    def forecast_from(x0, theta, label, start=0):
        """Run from ``x0`` (valid at truth step ``start``) to the end of the assimilation period, then forecast."""
        x = with_params(x0, theta)
        x, _ = run(x, span - start)
        traj = [x]
        for _ in range(args.forecast):
            x = step(x)
            traj.append(x)
        return scores(traj, label)

    def theta_scores(theta_hat, post):
        out = {}
        for name, i in (("vt", VT), ("ev", EV)):
            for region, m in (("interior", interior), ("rain", rain_cols)):
                if m.sum() < 3:
                    continue
                tt, th = np.asarray(theta_true[i])[m], np.asarray(theta_hat[i])[m]
                out[f"{name}_{region}"] = {"rmse_prior": float(np.sqrt(np.mean(tt ** 2))),
                                           "rmse_post": float(np.sqrt(np.mean((th - tt) ** 2))),
                                           "corr": float(np.corrcoef(tt, th)[0, 1]) if th.std() > 0 else None}
                if post is not None:
                    prior_var = np.asarray(prior_var_map[i])[m]
                    out[f"{name}_{region}"]["posterior_var_reduction_frac"] = float(
                        np.mean(np.asarray(post[i])[m] / np.maximum(prior_var, 1e-12)))
        return out

    # Pointwise prior variance diag(L L^T): unit-variance filter times sigma^2 and the taper.
    prior_var_map = jnp.zeros_like(theta_true)
    prior_var_map = prior_var_map.at[VT].set(args.sigma_v ** 2 * jnp.asarray(taper) ** 2)
    prior_var_map = prior_var_map.at[EV].set(args.sigma_e ** 2 * jnp.asarray(taper) ** 2)

    report["forecast"] = {"noda": forecast_from(bg0, zero_theta, "noda")}
    report["forecast"]["truth_x0_theta0"] = forecast_from(truth0, zero_theta, "truth_x0_theta0")
    save()
    maps = {"theta_true": np.asarray(theta_true), "interior": interior, "rain_cols": rain_cols}
    report["analysis"] = {}
    for kind in args.experiments.split(","):
        t0 = perf_counter()
        bg, theta_mean, cycles_info = bg0, zero_theta, []
        for c in range(args.cycles):
            obs_c = {k: obs_abs[c * args.window + k] for k in obs_steps if c * args.window + k in obs_abs}
            x0_hat, theta_hat, info, post = fit(kind, bg, theta_mean, obs_c)
            info["theta"] = theta_scores(theta_hat, post)
            cycles_info.append(info)
            print(f"  [{kind}] cycle {c + 1}/{args.cycles} theta: {json.dumps(info['theta'])}", flush=True)
            if c + 1 < args.cycles:
                # Parameters persist (prior mean = this estimate); the state is re-analysed.
                bg, _ = run(x0_hat, args.window)
                theta_mean = theta_hat if kind == "state_param" else theta_mean
        info = dict(cycles_info[-1])
        info["cycles"] = cycles_info if args.cycles > 1 else None
        info["seconds"] = perf_counter() - t0
        report["analysis"][kind] = info
        start = (args.cycles - 1) * args.window
        report["forecast"][kind] = forecast_from(x0_hat, theta_hat, kind, start)
        if kind == "state_param":
            report["forecast"]["state_param_theta0"] = forecast_from(x0_hat, zero_theta, "state_param_theta0", start)
            maps["theta_hat"] = np.asarray(theta_hat)
            if post is not None:
                maps["posterior_var_reduction"] = np.asarray(post)
        save()
        np.savez_compressed(args.out_dir / f"twin_{args.case}_{args.physics}_maps.npz", **maps)
    report["timing_s"]["total"] = perf_counter() - t_start
    save()
    print(f"[twin] results written to {out_json}", flush=True)


if __name__ == "__main__":
    main()
