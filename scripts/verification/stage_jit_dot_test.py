"""Whole-step dot test of per-stage derivative dispatch (``direct_step.stage_jit``) on a real case.

Builds a case, spins it up, then at two states compares the per-stage tangent and adjoint of one
model step with eager (uncompiled) execution and checks <TL v, w> = <v, AD w>. The stage cache is
warmed at the first state and reused at the second (three steps later), so a stage program that
bakes in anything of the state it was traced at shows up at the second state. The pullbacks are
called outside the step's contexts, as in a 4D-Var gradient.

With ``--bisect``, if the dot test fails at the second state, the stage calls of one step are
bisected: only a subset of the calls runs through stage_jit (the others run eagerly), and the
search returns the smallest call sets whose per-stage derivatives fail the dot test.

  python scripts/verification/stage_jit_dot_test.py --physics conus --nx 12 --bisect \
      --data-root DATA --cases-dir CASES --out results/cpu_stage_jit/dot_test_conus_nx12.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import benchmark_real_cases as B  # noqa: E402
import wrf_jax.core.direct_step as DS  # noqa: E402

_FULL = DS._stage_jit_call


class _Selective:
    """Route only the stage calls in ``subset`` (indices within one step) through stage_jit."""

    def __init__(self):
        self.subset = None  # None: every call
        self.count = 0
        self.names: list[str] = []

    def __call__(self, fn, state):
        index = self.count
        self.count += 1
        if len(self.names) <= index:
            self.names.append(getattr(fn, "__name__", str(fn)))
        if self.subset is None or index in self.subset:
            return _FULL(fn, state)
        return fn(state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="great_plains")
    p.add_argument("--physics", default="dynamics_only", choices=("dynamics_only", "conus"))
    p.add_argument("--nx", type=int, default=12)
    p.add_argument("--nz", type=int, default=None)
    p.add_argument("--spinup", type=int, default=1, help="compiled steps before the first state")
    p.add_argument("--bisect", action="store_true", help="bisect the stage calls if the second state fails")
    p.add_argument("--tol", type=float, default=1e-5, help="dot-test tolerance for the bisection")
    p.add_argument("--x1-only", action="store_true",
                   help="skip the first state and the cache-reuse check: only the state the bisection uses, "
                        "with the eager derivatives computed and saved first")
    p.add_argument("--resume", type=Path, default=None,
                   help="directory for partial results: a rerun with the same arguments skips the main dot "
                        "test and every bisection step already done (for runs split into time-limited segments)")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    nz = args.nz or (10 if args.physics == "dynamics_only" else 20)
    t_start = perf_counter()

    case = B.CASES[args.case]
    ds, _ = B._background_ds(case, args.data_root / case.subdir, B._time(case.first_scan), False)
    d = B.build_case_from_era5(ds, args.cases_dir / f"dot_{args.physics}_{args.nx}", nx=args.nx, ny=args.nx, nz=nz,
                               dx=4000.0, dt=20.0, physics_mode=args.physics)
    asm = B.assemble_runtime(d)
    x = B.init_state_from_assembly(asm)
    kern = B.make_differentiable_step(asm, smooth_physics=True)
    stepj = jax.jit(kern)
    for _ in range(args.spinup):
        x = stepj(x)
    x0 = x
    x1 = stepj(stepj(stepj(x0)))
    del stepj

    rng = np.random.default_rng(1)
    floating = lambda a: jnp.issubdtype(a.dtype, jnp.floating)  # noqa: E731

    def rnd(xs):
        return tuple(jnp.asarray(rng.standard_normal(a.shape), a.dtype) if floating(a)
                     else np.zeros(a.shape, jax.dtypes.float0) for a in xs.arrays)

    v, w = rnd(x0), rnd(x0)
    names = list(x0.array_names)
    selective = _Selective()
    DS._stage_jit_call = selective

    def F(xs):
        return lambda arrs: kern(type(xs)(xs.array_names, arrs, xs.time)).arrays

    def tl(xs, stage):
        selective.count = 0
        if stage:
            with DS.stage_jit("tangent"):
                return jax.jvp(F(xs), (xs.arrays,), (v,))[1]
        return jax.jvp(F(xs), (xs.arrays,), (v,))[1]

    def ad(xs, stage):
        selective.count = 0
        if stage:
            with DS.stage_jit("adjoint"):
                pull = jax.vjp(F(xs), xs.arrays)[1]
        else:
            pull = jax.vjp(F(xs), xs.arrays)[1]
        return pull(w)[0]  # called outside every context of the step

    def host(t):
        return [np.asarray(a, np.float64) if a.dtype != jax.dtypes.float0 else None for a in t]

    def dot(a, b):
        return sum(float(np.vdot(p_, q)) for p_, q in zip(a, b) if p_ is not None and q is not None)

    def rel(a, b):
        num = sum(float(np.sum((p_ - q) ** 2)) for p_, q in zip(a, b) if q is not None)
        den = sum(float(np.sum(q ** 2)) for q in b if q is not None)
        return (num / den) ** 0.5

    def worst(a, b, k=6):
        rows = []
        for n, p_, q in zip(names, a, b):
            if q is not None and np.any(q):
                rows.append((float(np.linalg.norm(p_ - q) / np.linalg.norm(q)), n))
        return [[n, r] for r, n in sorted(rows, reverse=True)[:k]]

    vh, wh = host(v), host(w)

    def dot_rel(t, a):
        lhs, rhs = dot(t, wh), dot(vh, a)
        return abs(lhs - rhs) / max(abs(lhs), abs(rhs))

    resume = args.resume
    if resume is not None:
        resume.mkdir(parents=True, exist_ok=True)
    main_file = resume / "main.json" if resume is not None else None
    eager_file = resume / "eager_x1.npz" if resume is not None else None
    if main_file is not None and main_file.exists() and eager_file.exists():
        res = json.loads(main_file.read_text())
        z = np.load(eager_file)
        n = len(names)
        eager1 = ([None if f"te{i}" not in z.files else z[f"te{i}"] for i in range(n)],
                  [None if f"ae{i}" not in z.files else z[f"ae{i}"] for i in range(n)])
        print("[stage-dot] resumed main results " + json.dumps(
            {k: {m: r[m] for m in ("dot_rel_stage", "tl_vs_eager", "ad_vs_eager")} for k, r in res.items()}), flush=True)
    elif args.x1_only:
        part = (lambda n: resume / f"{n}.npz") if resume is not None else (lambda n: None)

        def saved(n, compute):
            f = part(n)
            if f is not None and f.exists():
                z = np.load(f)
                return [z[f"a{i}"] if f"a{i}" in z.files else None for i in range(len(names))]
            out = host(compute())
            if f is not None:
                np.savez(f, **{f"a{i}": a for i, a in enumerate(out) if a is not None})
            print(f"[stage-dot] {n} done", flush=True)
            return out

        te, ae = saved("eager_tl", lambda: tl(x1, False)), saved("eager_ad", lambda: ad(x1, False))
        t, a = saved("stage_tl", lambda: tl(x1, True)), saved("stage_ad", lambda: ad(x1, True))
        res = {"x1_reused_cache": {"dot_rel_stage": dot_rel(t, a), "tl_vs_eager": rel(t, te), "ad_vs_eager": rel(a, ae),
                                   "dot_rel_eager": dot_rel(te, ae), "tl_worst_fields": worst(t, te),
                                   "ad_worst_fields": worst(a, ae)}}
        print("[stage-dot] x1 " + json.dumps(res["x1_reused_cache"]), flush=True)
        eager1 = (te, ae)
        del t, a
        if resume is not None:
            arrays = {f"te{i}": q for i, q in enumerate(te) if q is not None}
            arrays.update({f"ae{i}": q for i, q in enumerate(ae) if q is not None})
            np.savez(eager_file, **arrays)
            main_file.write_text(json.dumps(res))
    else:
        tl(x0, True), ad(x0, True)  # warm the stage cache at x0
        res = {}
        eager1 = None
        for name, xs in (("x0_after_warm", x0), ("x1_reused_cache", x1)):
            t, a = host(tl(xs, True)), host(ad(xs, True))
            te, ae = host(tl(xs, False)), host(ad(xs, False))
            res[name] = {"dot_rel_stage": dot_rel(t, a), "tl_vs_eager": rel(t, te), "ad_vs_eager": rel(a, ae),
                         "dot_rel_eager": dot_rel(te, ae), "tl_worst_fields": worst(t, te),
                         "ad_worst_fields": worst(a, ae)}
            print("[stage-dot] " + name + " " + json.dumps(res[name]), flush=True)
            eager1 = (te, ae)
            del t, a
        if resume is not None:
            arrays = {f"te{i}": a for i, a in enumerate(eager1[0]) if a is not None}
            arrays.update({f"ae{i}": a for i, a in enumerate(eager1[1]) if a is not None})
            np.savez(eager_file, **arrays)
            main_file.write_text(json.dumps(res))
    report = {"case": args.case, "physics": args.physics, "nx": args.nx, "nz": nz, "spinup": args.spinup,
              "results": res, "stage_calls": list(selective.names)}

    if not selective.names:  # resumed: record the stage calls of one step (all run eagerly)
        selective.subset, selective.count = set(), 0
        with DS.stage_jit("plain"):
            kern(x1)
        selective.subset = None
    if args.bisect and res["x1_reused_cache"]["dot_rel_stage"] > args.tol:
        cache_file = resume / "bisect_cache.json" if resume is not None else None
        cache = ({tuple(json.loads(k)): v for k, v in json.loads(cache_file.read_text()).items()}
                 if cache_file is not None and cache_file.exists() else {})
        if cache:
            print(f"[stage-bisect] resumed {len(cache)} evaluations", flush=True)

        def failing(calls):
            key = tuple(sorted(calls))
            if key not in cache:
                selective.subset = set(calls)
                t, a = host(tl(x1, True)), host(ad(x1, True))
                cache[key] = {"dot_rel": dot_rel(t, a), "tl_vs_eager": rel(t, eager1[0]),
                              "ad_vs_eager": rel(a, eager1[1])}
                print(f"[stage-bisect] {len(key)} calls {key[0]}..{key[-1]}: {json.dumps(cache[key])}", flush=True)
                if cache_file is not None:
                    cache_file.write_text(json.dumps({json.dumps(list(k)): v for k, v in cache.items()}))
            return cache[key]["dot_rel"] > args.tol

        def find(calls):
            if not failing(calls):
                return []
            if len(calls) == 1:
                return [calls]
            half = len(calls) // 2
            found = find(calls[:half]) + find(calls[half:])
            return found or [calls]  # the halves pass alone: the failure needs calls from both

        culprits = find(list(range(len(selective.names))))
        selective.subset = None
        report["bisect"] = {"tol": args.tol,
                            "culprits": [{"calls": c, "stages": [selective.names[i] for i in c],
                                          **cache[tuple(sorted(c))]} for c in culprits],
                            "evaluations": len(cache)}
        print("[stage-bisect] culprits " + json.dumps(report["bisect"]["culprits"]), flush=True)

    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent).stdout.strip()
    except OSError:
        sha = ""
    report.update({"source_commit": sha, "device": str(jax.devices()[0].device_kind),
                   "jax_version": jax.__version__, "seconds": round(perf_counter() - t_start, 1)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
