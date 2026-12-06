#!/usr/bin/env python3
"""Find the step stage whose tangent-linear map is non-finite.

One model step is run eagerly with ``direct_step._apply`` patched: before each stage
updates the state, the stage is linearized on its own (``jax.jvp`` of the stage
function with respect to every floating-point array of the state, with random
finite tangents). Stages whose output tangents (or primal outputs) are non-finite
are printed with the offending output names. Memory stays small because only one
stage is linearized at a time.

Usage (GPU or CPU)::

    PYTHONPATH=src:scripts python scripts/verification/stage_tangent_probe.py \
        --physics-mode conus --nx 28 --spinup 6 --data-root ... --cases-dir ... --out probe.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_real_cases as B  # noqa: E402
import wrf_jax.core.direct_step as DS  # noqa: E402


def _is_float_array(v):
    return hasattr(v, "dtype") and hasattr(v, "shape") and len(v.shape) > 0 and jnp.issubdtype(v.dtype, jnp.floating)


def isolate_stage(fn, state, snap):
    """Re-run one stage with the chain's actual incoming tangent, outside the outer trace.

    Reports which incoming tangent fields alone make the output non-finite, their sizes,
    and the traceback of the first primitive that produces a NaN (``jax_debug_nans``).
    """
    import traceback
    from jax.interpreters import ad

    base = {k: v for k, v in state.items() if not isinstance(v, ad.JVPTracer)}
    floats = {k: (p, t) for k, (p, t) in snap.items()
              if not isinstance(t, ad.Zero) and hasattr(t, "dtype") and jnp.issubdtype(t.dtype, jnp.floating)}
    prim = {k: p for k, (p, _) in floats.items()}
    tan = {k: t for k, (_, t) in floats.items()}
    for k, (p, _) in snap.items():
        if k not in prim:
            base[k] = p

    def f(fl):
        st = dict(base)
        st.update(fl)
        out = fn(st) or {}
        return {k: v for k, v in out.items() if _is_float_array(v)}

    def nonfinite(t):
        return sorted(k for k, v in t.items() if not bool(jnp.all(jnp.isfinite(v))))

    out = {"incoming_tangent_absmax": {k: f"{float(jnp.max(jnp.abs(v))):.3e}" for k, v in tan.items()
                                       if float(jnp.max(jnp.abs(v))) > 0}}
    out["incoming_primal_absmax"] = {k: f"{float(jnp.max(jnp.abs(prim[k]))):.3e}" for k in out["incoming_tangent_absmax"]}
    # Eager linearization: compiling the whole stage's tangent at once can exceed host memory.
    def tl(pr, tn):
        with jax.disable_jit():
            return jax.jvp(f, (pr,), (tn,))[1]

    if os.environ.get("PROBE_TRAP_ONLY"):
        biggest_skip = True
    else:
        biggest_skip = False
    out["all_inputs"] = [] if biggest_skip else nonfinite(tl(prim, tan))
    print("[probe] all inputs -> non-finite " + json.dumps(out["all_inputs"]), flush=True)
    # Does it scale? A non-finite result that persists with a tiny tangent is an inf/NaN
    # partial derivative (0 x inf), not float32 overflow of a large tangent.
    for scale in (() if biggest_skip else (1e-6, 1e-12)):
        out[f"all_inputs_scaled_{scale:g}"] = nonfinite(tl(prim, {k: v * scale for k, v in tan.items()}))
        print(f"[probe] tangent x {scale:g} -> non-finite " + json.dumps(out[f"all_inputs_scaled_{scale:g}"]),
              flush=True)
    biggest = [] if biggest_skip else sorted(tan, key=lambda k: -float(jnp.max(jnp.abs(tan[k]))))[:12]
    causing = {}
    for k in biggest:
        only = {kk: (tan[kk] if kk == k else jnp.zeros_like(tan[kk])) for kk in tan}
        nf = nonfinite(tl(prim, only))
        print(f"[probe] only d{k} (|t|max {float(jnp.max(jnp.abs(tan[k]))):.2e}, |x|max "
              f"{float(jnp.max(jnp.abs(prim[k]))):.2e}) -> non-finite {nf}", flush=True)
        if nf:
            causing[k] = nf
    out["single_input_causing"] = causing
    print("[probe] isolated: " + json.dumps(out)[:4000], flush=True)
    jax.clear_caches()
    # NaN usually comes from inf - inf or 0 * inf downstream of an overflow, so trap the
    # first inf (jax_debug_infs) as well as the first NaN.
    for flag in ("jax_debug_infs", "jax_debug_nans"):
        with jax.disable_jit():
            jax.config.update(flag, True)
            try:
                jax.jvp(f, (prim,), (tan,))
                out[flag] = "nothing raised"
            except FloatingPointError:
                out[flag] = "".join(traceback.format_exc().splitlines(True)[-40:])
            finally:
                jax.config.update(flag, False)
        print(f"[probe] {flag}:\n" + out[flag], flush=True)
    return out


def replay_stage(kern, x, args):
    """Run the step's primal (eagerly) up to stage ``--stage-index``; there, isolate the stage
    with the tangent saved by ``--chain --dump-tangent``. Fresh process, so little memory."""
    saved = dict(np.load(args.replay_tangent))
    counter, result = {"n": 0}, {}
    orig_apply = DS._apply

    def replay_apply(fn, state, **context):
        if context:
            state.update(context)
        if fn is not None:
            counter["n"] += 1
            if counter["n"] == args.stage_index:
                name = DS._stage_profile_name(fn, context)
                print(f"[probe] replaying stage {counter['n']}: {name}", flush=True)
                snap = {k: (state[k], jnp.asarray(saved[k], state[k].dtype)) for k in saved
                        if k in state and hasattr(state[k], "shape") and np.shape(state[k]) == saved[k].shape}
                missing = sorted(set(saved) - set(snap))
                if missing:
                    print(f"[probe] saved fields not matched in the state: {missing}", flush=True)
                result.update(isolate_stage(fn, state, snap))
                raise SystemExit(0)
        orig_apply(fn, state)

    DS._apply = replay_apply
    try:
        with jax.disable_jit():
            kern(x)
    except SystemExit:
        pass
    finally:
        DS._apply = orig_apply
    return result


def chain_probe(kern, x, args):
    """Whole-step tangent, eagerly, with the tangent's size logged after every stage.

    Each stage can be finite on its own while the chain is not: the tangent entering a
    stage is the previous stages' output, which can be far larger than a unit probe.
    """
    from jax.interpreters import ad

    rng = np.random.default_rng(1)
    vec = tuple(jnp.asarray(rng.standard_normal(a.shape), a.dtype) if jnp.issubdtype(a.dtype, jnp.floating)
                else jnp.zeros_like(a) for a in x.arrays)
    names = x.array_names
    if args.rescale:
        # What B._derivative_ops now does: power-of-two rescaling of the step's direction.
        from wrf_jax.differentiable.scaled_linear import _ldexp_tree, direction_exponent
        k = direction_exponent(vec)
        vec = _ldexp_tree(vec, -k)
        print(f"[probe] direction rescaled by 2**{-int(k)}", flush=True)
    rows, counter = [], {"n": 0, "first_bad": None}
    orig_apply = DS._apply

    def logging_apply(fn, state, **context):
        if context:
            state.update(context)
        incoming = {k: v for k, v in state.items() if isinstance(v, ad.JVPTracer)}
        snap = {k: (v.primal, v.tangent) for k, v in incoming.items()}
        orig_apply(fn, state)
        if fn is None:
            return
        name = DS._stage_profile_name(fn, context)
        counter["n"] += 1
        big, bad = [], []
        for k, v in state.items():
            if isinstance(v, ad.JVPTracer):
                t = v.tangent
                if isinstance(t, ad.Zero) or not hasattr(t, "dtype") or not jnp.issubdtype(t.dtype, jnp.floating):
                    continue
                fin = bool(jnp.all(jnp.isfinite(t)))
                m = float(jnp.max(jnp.where(jnp.isfinite(t), jnp.abs(t), 0.0)))
                if not fin:
                    bad.append(k)
                big.append((m, k))
        big.sort(reverse=True)
        row = {"i": counter["n"], "stage": name, "nonfinite": sorted(bad),
               "largest": [[k, f"{m:.3e}"] for m, k in big[:3]]}
        rows.append(row)
        if bad and counter["first_bad"] is None:
            counter["first_bad"] = row
            print("[probe] FIRST NON-FINITE TANGENT " + json.dumps(row), flush=True)
            if args.dump_tangent:
                tans = {k: np.asarray(t) for k, (_, t) in snap.items()
                        if not isinstance(t, ad.Zero) and hasattr(t, "dtype") and jnp.issubdtype(t.dtype, jnp.floating)}
                np.savez(args.dump_tangent, **tans)
                print(f"[probe] saved incoming tangent of {name} ({len(tans)} fields) to {args.dump_tangent}", flush=True)
                raise SystemExit(0)
            row["isolated"] = isolate_stage(fn, state, snap)
        elif counter["n"] % 10 == 0 or (big and big[0][0] > 1e20):
            print("[probe] chain " + json.dumps(row), flush=True)

    DS._apply = logging_apply
    try:
        with jax.disable_jit():
            _, out = jax.jvp(lambda a: kern(B.ModelState(names, a, x.time)).arrays, (x.arrays,), (vec,))
        bad_out = [n for n, a in zip(names, out) if not bool(jnp.all(jnp.isfinite(a)))]
        print(f"[probe] chain done: {counter['n']} stages; step output tangent non-finite: {bad_out}", flush=True)
    finally:
        DS._apply = orig_apply
    return rows


def scan_probe(kern, x, args):
    """Zero-cotangent pullback of one physics column scan (``--scan-probe`` names the scan body or the
    function that calls it), at the scan's actual input from one eager model step. A NaN here does not
    depend on the cotangent; the unrolled re-run under ``jax_debug_nans`` names the primitive and the
    line in the scan body."""
    import inspect
    import traceback
    from wrf_jax.core import column_scan as CS
    import wrf_jax.physics.module_cu_tiedtke as CT
    orig = CT.scan_columns
    rows = []

    def hooked(body, initial, inputs, parameter=None, *, reverse=False):
        caller = inspect.stack()[1].function
        name = f"{caller}:{getattr(body, '__qualname__', type(body).__name__)}"
        if args.scan_probe in name and len(rows) < args.scan_probe_max:
            leaves, tree = jax.tree.flatten((initial, inputs))
            leaves = [jnp.asarray(v) for v in leaves]
            isf = [jnp.issubdtype(v.dtype, jnp.floating) for v in leaves]
            fl = [v for v, b in zip(leaves, isf) if b]

            def g(fl_):
                it = iter(fl_)
                ini, inp = jax.tree.unflatten(tree, [next(it) if b else v for v, b in zip(leaves, isf)])
                out = CS._ordinary(body, ini, inp, parameter, reverse=reverse)
                return [v for v in jax.tree.leaves(out) if jnp.issubdtype(v.dtype, jnp.floating)]

            outs, pull = jax.vjp(g, fl)
            ct = [jnp.zeros_like(o) for o in outs]
            (gin,) = pull(ct)
            bad = [i for i, v in enumerate(gin) if not bool(jnp.all(jnp.isfinite(v)))]
            row = {"scan": name, "n_float_inputs": len(fl), "nonfinite_input_cotangents": bad,
                   "nonfinite_counts": [int(jnp.sum(~jnp.isfinite(gin[i]))) for i in bad],
                   "outputs_finite": all(bool(jnp.all(jnp.isfinite(o))) for o in outs)}
            if bad:
                jax.config.update("jax_debug_nans", True)
                try:
                    with jax.disable_jit():
                        jax.vjp(g, fl)[1](ct)
                    row["debug_nans"] = "no NaN trapped on unrolled re-run"
                except FloatingPointError:
                    row["debug_nans"] = traceback.format_exc()[-8000:]
                finally:
                    jax.config.update("jax_debug_nans", False)
                print("[probe] debug_nans:\n" + row["debug_nans"], flush=True)
            rows.append(row)
            print("[probe] scan " + json.dumps({k: v for k, v in row.items() if k != "debug_nans"}), flush=True)
        return orig(body, initial, inputs, parameter, reverse=reverse)

    CT.scan_columns = hooked
    try:
        with jax.disable_jit():
            kern(x)
    finally:
        CT.scan_columns = orig
    return rows


def _median_seconds(fn, *a, repeats=5):
    out = fn(*a)
    jax.block_until_ready(out)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*a))
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), out


def stage_timing(kern, x, args):
    """Per-stage cost of one model step: each stage's forward, tangent (jvp) and adjoint (vjp) are
    compiled as three separate small programs and timed at the stage's actual input. The sums are what
    a stage-by-stage compiled derivative would cost (no whole-step compilation); the ranking shows where
    the derivative time goes."""
    rows, counter = [], {"n": 0}
    orig_apply = DS._apply
    rng = np.random.default_rng(0)

    def timing_apply(fn, state, **context):
        if context:
            state.update(context)
        if fn is not None:
            name = DS._stage_profile_name(fn, context)
            counter["n"] += 1
            arrs = {k: v for k, v in state.items() if isinstance(v, jax.Array)}
            static = {k: v for k, v in state.items() if k not in arrs}
            fl = {k: v for k, v in arrs.items() if _is_float_array(v)}
            other = {k: v for k, v in arrs.items() if k not in fl}

            def f(fl_, other_):
                st = dict(static)
                st.update(other_)
                st.update(fl_)
                out = fn(st) or {}
                return {k: v for k, v in out.items() if _is_float_array(v)}

            row = {"i": counter["n"], "stage": name, "float_inputs": len(fl)}
            skip = [t for t in args.ad_skip.split(",") if t]
            if counter["n"] < args.ad_from or counter["n"] > args.stage_to or any(t in name for t in skip):
                orig_apply(fn, state)
                return
            try:
                fwd = jax.jit(f)
                t0 = time.perf_counter()
                jax.block_until_ready(fwd(fl, other))
                row["compile_fwd_s"] = round(time.perf_counter() - t0, 2)
                row["fwd_ms"], outs = _median_seconds(fwd, fl, other)
                dx = {k: jnp.asarray(rng.standard_normal(v.shape), v.dtype) for k, v in fl.items()}
                ct = {k: jnp.asarray(rng.standard_normal(v.shape), v.dtype) for k, v in outs.items()}
                from wrf_jax.core.column_scan import derivative_kernels
                tmode, amode = ("tangent", "adjoint") if args.column_kernels else ("off", "off")

                def tl_(a, o, d):
                    with derivative_kernels(tmode):
                        return jax.jvp(lambda z: f(z, o), (a,), (d,))[1]

                def ad_(a, o, g):
                    with derivative_kernels(amode):
                        return jax.vjp(lambda z: f(z, o), a)[1](g)[0]

                tl, ad = jax.jit(tl_), jax.jit(ad_)
                t0 = time.perf_counter()
                jax.block_until_ready(tl(fl, other, dx))
                row["compile_tl_s"] = round(time.perf_counter() - t0, 2)
                row["tl_ms"], _ = _median_seconds(tl, fl, other, dx)
                t0 = time.perf_counter()
                jax.block_until_ready(ad(fl, other, ct))
                row["compile_ad_s"] = round(time.perf_counter() - t0, 2)
                row["ad_ms"], _ = _median_seconds(ad, fl, other, ct)
                for k in ("fwd_ms", "tl_ms", "ad_ms"):
                    row[k] = round(1e3 * row[k], 3)
                if args.column_kernels:
                    # Same stage with the default (lax.scan) derivative: timing and agreement.
                    tl_ref = jax.jit(lambda a, o, d: jax.jvp(lambda z: f(z, o), (a,), (d,))[1])
                    ad_ref = jax.jit(lambda a, o, g: jax.vjp(lambda z: f(z, o), a)[1](g)[0])
                    t_ref, tl_ref_out = _median_seconds(tl_ref, fl, other, dx)
                    a_ref, ad_ref_out = _median_seconds(ad_ref, fl, other, ct)
                    _, tl_out = _median_seconds(tl, fl, other, dx, repeats=1)
                    _, ad_out = _median_seconds(ad, fl, other, ct, repeats=1)

                    def rel(u, v):
                        num = sum(float(jnp.sum((jnp.asarray(u[k], jnp.float64) - jnp.asarray(v[k], jnp.float64)) ** 2))
                                  for k in v)
                        den = sum(float(jnp.sum(jnp.asarray(v[k], jnp.float64) ** 2)) for k in v)
                        return (num / den) ** 0.5 if den > 0 else num ** 0.5

                    row.update(tl_ref_ms=round(1e3 * t_ref, 3), ad_ref_ms=round(1e3 * a_ref, 3),
                               tl_rel_diff=rel(tl_out, tl_ref_out), ad_rel_diff=rel(ad_out, ad_ref_out),
                               tl_finite=all(bool(jnp.all(jnp.isfinite(v))) for v in tl_out.values()),
                               ad_finite=all(bool(jnp.all(jnp.isfinite(v))) for v in ad_out.values()),
                               tl_ref_finite=all(bool(jnp.all(jnp.isfinite(v))) for v in tl_ref_out.values()),
                               ad_ref_finite=all(bool(jnp.all(jnp.isfinite(v))) for v in ad_ref_out.values()))
            except Exception as exc:  # report and keep going: one stage must not hide the others
                row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            rows.append(row)
            print("[probe] stage-time " + json.dumps(row), flush=True)
            if args.ad_clear_caches:
                jax.clear_caches()
                gc.collect()
        orig_apply(fn, state)

    DS._apply = timing_apply
    try:
        kern(x)
    finally:
        DS._apply = orig_apply
    ok = [r for r in rows if "error" not in r]
    keys = ["fwd_ms", "tl_ms", "ad_ms", "compile_fwd_s", "compile_tl_s", "compile_ad_s"]
    if args.column_kernels:
        keys += ["tl_ref_ms", "ad_ref_ms"]
    tot = {k: round(sum(r.get(k, 0.0) for r in ok), 2) for k in keys}
    if args.column_kernels:
        tot["max_tl_rel_diff"] = max((r.get("tl_rel_diff", 0.0) for r in ok), default=0.0)
        tot["max_ad_rel_diff"] = max((r.get("ad_rel_diff", 0.0) for r in ok), default=0.0)
        tot["all_finite"] = all(r.get("tl_finite", True) and r.get("ad_finite", True) for r in ok)
        tot["all_ref_finite"] = all(r.get("tl_ref_finite", True) and r.get("ad_ref_finite", True) for r in ok)
        # A kernel failure only counts where the default derivative of the same stage is finite.
        tot["kernel_only_nonfinite"] = [r["i"] for r in ok if (r.get("tl_ref_finite", True) and not r.get("tl_finite", True))
                                        or (r.get("ad_ref_finite", True) and not r.get("ad_finite", True))]
    by_name: dict = {}
    for r in ok:
        base = r["stage"].split(" ")[0]
        agg = by_name.setdefault(base, {"calls": 0, "fwd_ms": 0.0, "tl_ms": 0.0, "ad_ms": 0.0})
        agg["calls"] += 1
        for k in ("fwd_ms", "tl_ms", "ad_ms", "tl_ref_ms", "ad_ref_ms"):
            if k in r:
                agg[k] = round(agg.get(k, 0.0) + r[k], 3)
    ranked = sorted(by_name.items(), key=lambda kv: -(kv[1]["tl_ms"] + kv[1]["ad_ms"]))
    summary = {"stages": len(rows), "errors": len(rows) - len(ok), "totals": tot, "by_stage_function": ranked}
    print("[probe] stage-timing totals " + json.dumps(tot), flush=True)
    for name, agg in ranked[:15]:
        print(f"[probe] top {name}: " + json.dumps(agg), flush=True)
    return {"summary": summary, "rows": rows}


def ad_stage_probe(kern, x, args):
    """Reverse-mode NaN that does not depend on the cotangent: pull a zero cotangent back through each
    stage on its own, at the stage's actual input, and trap the first NaN-producing primitive."""
    import traceback
    skip = [t for t in args.ad_skip.split(",") if t]
    rows, counter = [], {"n": 0, "traced": False}
    orig_apply = DS._apply

    def probing_apply(fn, state, **context):
        if context:
            state.update(context)
        if fn is not None:
            name = DS._stage_profile_name(fn, context)
            counter["n"] += 1
            if counter["n"] >= args.ad_from and not any(t in name for t in skip):
                fl = {k: v for k, v in state.items() if _is_float_array(v)}
                base = {k: v for k, v in state.items() if k not in fl}

                def f(d):
                    st = dict(base)
                    st.update(d)
                    out = fn(st) or {}
                    return {k: v for k, v in out.items() if _is_float_array(v)}

                t0 = time.time()
                outs, pull = jax.vjp(f, fl)
                zero = {k: jnp.zeros_like(v) for k, v in outs.items()}
                (g,) = pull(zero)
                bad = sorted(k for k, v in g.items() if not bool(jnp.all(jnp.isfinite(v))))
                row = {"i": counter["n"], "stage": name, "nonfinite_input_cotangents": bad,
                       "seconds": round(time.time() - t0, 1)}
                if bad and not counter["traced"]:
                    counter["traced"] = True
                    jax.config.update("jax_debug_nans", True)
                    try:
                        pull(zero)
                        row["debug_nans"] = "no NaN trapped on re-run"
                    except FloatingPointError:
                        row["debug_nans"] = traceback.format_exc()[-6000:]
                    finally:
                        jax.config.update("jax_debug_nans", False)
                    print("[probe] debug_nans:\n" + row["debug_nans"], flush=True)
                rows.append(row)
                del outs, pull, zero, g
                if args.ad_clear_caches:
                    # Eager mode compiles and caches one executable per primitive and shape; on a 16 GB
                    # host that cache, not the stage residuals, is what runs out of memory.
                    jax.clear_caches()
                    gc.collect()
                if bad or counter["n"] % 10 == 0:
                    print("[probe] ad-stage " + json.dumps({k: v for k, v in row.items() if k != "debug_nans"}),
                          flush=True)
        orig_apply(fn, state)

    DS._apply = probing_apply
    try:
        with jax.disable_jit():
            kern(x)
    finally:
        DS._apply = orig_apply
    print(f"[probe] ad-stages done: {counter['n']} stages, "
          f"{sum(1 for r in rows if r['nonfinite_input_cotangents'])} with non-finite cotangents", flush=True)
    return rows


def window_chain(kern, x, n_steps):
    """Propagate one random direction through ``n_steps`` model steps with the per-step rescaled TL
    (eager on CPU), relinearizing about the nonlinear trajectory as the 4D-Var window does."""
    from wrf_jax.differentiable.scaled_linear import enabled, rescale_tangent
    tan, _ = B._derivative_ops(kern, compiled=False)
    tan = rescale_tangent(tan)
    step = jax.jit(kern)
    rng = np.random.default_rng(5)
    names = x.array_names
    fl = [jnp.issubdtype(a.dtype, jnp.floating) for a in x.arrays]
    dx = tuple(jnp.asarray(rng.standard_normal(a.shape), a.dtype) if f else jnp.zeros_like(a)
               for a, f in zip(x.arrays, fl))
    rows = []
    for k in range(n_steps):
        t0 = time.time()
        with jax.disable_jit():
            dx = tan(x, dx)
        x = step(x)
        bad = [n for n, a, f in zip(names, dx, fl) if f and not bool(jnp.all(jnp.isfinite(a)))]
        big = sorted(((float(jnp.max(jnp.where(jnp.isfinite(a), jnp.abs(a), 0.0))), n)
                      for n, a, f in zip(names, dx, fl) if f), reverse=True)[:3]
        row = {"step": k + 1, "nonfinite": bad, "largest": [[n, f"{m:.3e}"] for m, n in big],
               "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print("[probe] window " + json.dumps(row), flush=True)
        if bad:
            break
    return {"rescale": enabled(), "steps": rows}


def dot_test(kern, x):
    """Whole-step dot-product test with the per-step operators of the benchmark and twin (rescaled when
    WRF_JAX_TLAD_RESCALE is on), run eagerly (a whole-step Thompson jit exceeds host memory on CPU)."""
    from wrf_jax.differentiable.scaled_linear import enabled, rescale_adjoint, rescale_tangent
    tan, adj = B._derivative_ops(kern, compiled=False)
    tan, adj = rescale_tangent(tan), rescale_adjoint(adj)
    rng = np.random.default_rng(3)
    names = x.array_names
    fl = [jnp.issubdtype(a.dtype, jnp.floating) for a in x.arrays]
    rnd = lambda: tuple(jnp.asarray(rng.standard_normal(a.shape), a.dtype) if f else jnp.zeros_like(a)  # noqa: E731
                        for a, f in zip(x.arrays, fl))
    dx, w = rnd(), rnd()
    t0 = time.time()
    with jax.disable_jit():
        tdx = tan(x, dx)
        print(f"[probe] eager TL done in {time.time() - t0:.0f} s", flush=True)
        t1 = time.time()
        atw = adj(x, w)
        print(f"[probe] eager AD done in {time.time() - t1:.0f} s", flush=True)
    bad = lambda arrs: [n for n, a, f in zip(names, arrs, fl) if f and not bool(jnp.all(jnp.isfinite(a)))]  # noqa: E731
    dot = lambda u, v: sum(float(np.vdot(np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()))  # noqa: E731
                           for a, b, f in zip(u, v, fl) if f)
    lhs, rhs = dot(tdx, w), dot(dx, atw)
    out = {"rescale": enabled(), "tl_nonfinite": bad(tdx), "ad_nonfinite": bad(atw),
           "lhs_TLdx_w": lhs, "rhs_dx_ADw": rhs, "rel": abs(lhs - rhs) / max(abs(lhs), 1e-300)}
    print("[probe] dot test " + json.dumps(out), flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="great_plains")
    p.add_argument("--physics-mode", default="conus")
    p.add_argument("--override", default="", help="k=v,... physics flag overrides")
    p.add_argument("--nx", type=int, default=28)
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--dx", type=float, default=4000.0)
    p.add_argument("--dt", type=float, default=20.0)
    p.add_argument("--spinup", type=int, default=6)
    p.add_argument("--max-report", type=int, default=6)
    p.add_argument("--rain-seed", type=float, default=0.0,
                   help="add this many times the twin's rain seed (RAIN_SCALE x a 1.5 km Gaussian profile in "
                        "the interior) before spin-up; ERA5 starts dry, and some derivatives only fail with rain")
    p.add_argument("--full-step", type=int, default=0,
                   help="1: also linearize the whole jitted step; 2: and the whole step eagerly")
    p.add_argument("--chain", action="store_true",
                   help="instead of per-stage probes, run the whole-step tangent eagerly and log the tangent's "
                        "size after every stage (finds where a chain of finite stages overflows)")
    p.add_argument("--dump-tangent", type=Path, default=None,
                   help="with --chain: save the first failing stage's incoming tangent (npz) and stop")
    p.add_argument("--replay-tangent", type=Path, default=None,
                   help="load a tangent saved by --dump-tangent and isolate stage --stage-index with it")
    p.add_argument("--stage-index", type=int, default=0, help="1-based stage counter, as printed by --chain")
    p.add_argument("--rescale", action="store_true", help="with --chain: rescale the step's direction as "
                   "wrf_jax.differentiable.scaled_linear does")
    p.add_argument("--dot-test", action="store_true",
                   help="eager rescaled TL and AD of the whole step (as the benchmark/twin use them): "
                        "finiteness and the dot-product test <TL dx, w> vs <dx, AD w>, then exit")
    p.add_argument("--window-steps", type=int, default=0,
                   help="chain the rescaled per-step TL (as the twin/benchmark use it) over this many steps "
                        "from a random unit direction; log finiteness and the largest entry after each step")
    p.add_argument("--ad-stages", action="store_true",
                   help="run one step eagerly and, for every stage, pull back an exactly zero cotangent through "
                        "that stage alone; report stages whose input cotangents are non-finite (reverse-mode "
                        "0*inf) and the first NaN primitive (jax_debug_nans)")
    p.add_argument("--stage-timing", action="store_true",
                   help="compile and time each stage's forward, jvp and vjp separately (GPU profiling)")
    p.add_argument("--column-kernels", action="store_true",
                   help="in --stage-timing, run column-scan derivatives as column kernels (CUDA)")
    p.add_argument("--stage-to", type=int, default=10**9, help="last stage index for --stage-timing")
    p.add_argument("--scan-probe", default="", help="zero-cotangent pullback of Tiedtke column scans whose "
                   "'caller:body' name contains this substring, e.g. cuasc_new")
    p.add_argument("--scan-probe-max", type=int, default=4)
    p.add_argument("--ad-from", type=int, default=1, help="in --ad-stages, probe only stages from this index on")
    p.add_argument("--ad-clear-caches", action="store_true",
                   help="in --ad-stages, clear JAX caches after each stage (bounds host memory in eager mode)")
    p.add_argument("--ad-skip", default="", help="comma-separated substrings of stage names to skip in --ad-stages")
    p.add_argument("--margin", type=int, default=3, help="interior margin (columns) for the rain seed")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    over = dict(kv.split("=") for kv in args.override.split(",") if kv) or None
    case = B.CASES[args.case]
    ds, _ = B._background_ds(case, args.data_root / case.subdir, B._time(case.first_scan), False)
    d = B.build_case_from_era5(ds, args.cases_dir / f"probe_{args.physics_mode}_{args.nx}", nx=args.nx, ny=args.nx,
                               nz=args.nz, dx=args.dx, dt=args.dt, physics_mode=args.physics_mode,
                               physics_overrides={k: int(v) for k, v in over.items()} if over else None)
    asm = B.assemble_runtime(d)
    x = B.init_state_from_assembly(asm)
    if args.rain_seed:
        static = B.extract_static_fields(asm)
        mx, _, my, _ = x.as_dict()["moist"].shape
        interior = np.zeros((mx, my), dtype=bool)
        interior[args.margin: mx - args.margin, args.margin: my - args.margin] = True
        rain = x.as_dict()["moist"][..., 3] + args.rain_seed * B.RAIN_SCALE * B._rain_basis(x, static, interior)
        x = B._replace_rain(x, rain)
    kern = B.make_differentiable_step(asm, smooth_physics=True)
    step = jax.jit(kern)
    for _ in range(args.spinup):
        x = step(x)
    print(f"[probe] spun up {args.spinup} steps; state finite:",
          all(bool(jnp.all(jnp.isfinite(a))) for a in x.arrays if jnp.issubdtype(a.dtype, jnp.floating)), flush=True)
    mo = x.as_dict()["moist"]
    print("[probe] max mixing ratios by moist index:", [f"{float(jnp.max(mo[..., i])):.2e}" for i in range(mo.shape[-1])],
          flush=True)
    if args.full_step:
        # Whole-step linearization, jitted and eager, before the per-stage probe.
        rngf = np.random.default_rng(1)
        vec = tuple(jnp.asarray(rngf.standard_normal(a.shape), a.dtype) if jnp.issubdtype(a.dtype, jnp.floating)
                    else jnp.zeros_like(a) for a in x.arrays)
        tan, adj = B._derivative_ops(kern, compiled=True)
        names = x.array_names
        bad = lambda arrs: [n for n, a in zip(names, arrs) if not bool(jnp.all(jnp.isfinite(a)))]  # noqa: E731
        print("[probe] full step jit: tangent non-finite", bad(tan(x, vec)), "| adjoint non-finite",
              bad(adj(x, vec)), flush=True)
        if args.full_step > 1:
            tan_e, adj_e = B._derivative_ops(kern, compiled=False)
            with jax.disable_jit():
                print("[probe] full step eager: tangent non-finite", bad(tan_e(x, vec)), flush=True)
                print("[probe] full step eager: adjoint non-finite", bad(adj_e(x, vec)), flush=True)

    if args.stage_timing:
        out = stage_timing(kern, x, args)
        out["device"] = str(jax.devices()[0].device_kind)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": {k: str(v) for k, v in vars(args).items()}, **out}, indent=1))
        return
    if args.scan_probe:
        out = scan_probe(kern, x, args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": {k: str(v) for k, v in vars(args).items()}, "scans": out},
                                       indent=1))
        return
    if args.ad_stages:
        out = ad_stage_probe(kern, x, args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": {k: str(v) for k, v in vars(args).items()}, "ad_stages": out},
                                       indent=1))
        return
    if args.window_steps:
        out = window_chain(kern, x, args.window_steps)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": {k: str(v) for k, v in vars(args).items()}, "window": out},
                                       indent=1))
        return
    if args.dot_test:
        out = dot_test(kern, x)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": {k: str(v) for k, v in vars(args).items()}, "dot_test": out},
                                       indent=1))
        return
    if args.replay_tangent:
        out = replay_stage(kern, x, args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": {k: str(v) for k, v in vars(args).items()}, "isolated": out},
                                       indent=1))
        return
    if args.chain:
        chain_rows = chain_probe(kern, x, args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": {k: str(v) for k, v in vars(args).items()}, "chain": chain_rows},
                                       indent=1))
        return

    rng = np.random.default_rng(0)
    rows, counter = [], {"n": 0}
    orig_apply = DS._apply

    def probing_apply(fn, state, **context):
        if fn is not None:
            if context:
                state.update(context)
            name = DS._stage_profile_name(fn, context)
            keys = [k for k, v in state.items() if _is_float_array(v) and not isinstance(v, jax.core.Tracer)]
            prim = {k: state[k] for k in keys}
            tan = {k: jnp.asarray(rng.standard_normal(np.shape(v)), v.dtype) for k, v in prim.items()}

            def f(fl):
                st = dict(state)
                st.update(fl)
                out = fn(st) or {}
                return {k: v for k, v in out.items() if _is_float_array(v)}

            try:
                out_p, out_t = jax.jvp(f, (prim,), (tan,))
                bad_p = sorted(k for k, v in out_p.items() if not bool(jnp.all(jnp.isfinite(v))))
                bad_t = sorted(k for k, v in out_t.items() if not bool(jnp.all(jnp.isfinite(v))))
                bad_in = []
                if bad_t:
                    # Which single input tangent makes the output tangent non-finite?
                    for k in keys:
                        only = {kk: (tan[kk] if kk == k else jnp.zeros_like(tan[kk])) for kk in keys}
                        _, t1 = jax.jvp(f, (prim,), (only,))
                        if any(not bool(jnp.all(jnp.isfinite(v))) for v in t1.values()):
                            bad_in.append(k)
                    _, t0 = jax.jvp(f, (prim,), ({kk: jnp.zeros_like(v) for kk, v in tan.items()},))
                    zero_bad = sorted(k for k, v in t0.items() if not bool(jnp.all(jnp.isfinite(v))))
                else:
                    zero_bad = []
                row = {"stage": name, "outputs": len(out_p), "nonfinite_primal": bad_p,
                       "nonfinite_tangent": bad_t, "inputs_causing": bad_in, "nonfinite_with_zero_tangent": zero_bad}
            except Exception as exc:  # stage not linearizable as written
                row = {"stage": name, "error": repr(exc)[:300]}
            counter["n"] += 1
            if row.get("nonfinite_tangent") or row.get("nonfinite_primal") or row.get("error"):
                rows.append(row)
                print("[probe] " + json.dumps(row), flush=True)
            elif counter["n"] % 10 == 0:
                print(f"[probe] {counter['n']} stages ok (last: {name})", flush=True)
            if len(rows) >= args.max_report:
                raise SystemExit("[probe] enough failing stages reported")
        orig_apply(fn, state)

    DS._apply = probing_apply
    try:
        with jax.disable_jit():
            kern(x)
    except SystemExit as e:
        print(e, flush=True)
    finally:
        DS._apply = orig_apply
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": {k: str(v) for k, v in vars(args).items()}, "stages_checked": counter["n"],
                                    "failing": rows}, indent=1))
    print(f"[probe] done: {counter['n']} stages checked, {len(rows)} failing", flush=True)


if __name__ == "__main__":
    main()
