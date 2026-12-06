"""Time one warm per-stage tangent and adjoint step of the WRF step (direct_step.stage_jit).

  SRC=<src dir to test> python scripts/verification/stage_jit_warm_step.py SCRATCH NX TAG

SCRATCH holds mr/event_inputs (staged inputs) and receives the case under adc_local/pcases.
Prints TAG and a JSON line: cold and best-of-3 warm seconds, float64 sums of the outputs, and the
mean number of inputs per stage program. PHYS=dyn (default) or conus.
Results: results/cpu_stage_jit/warm_step_inputs.json.
"""
import sys, os, time, json
sys.path.insert(0, os.environ.get("SRC", "/home/user/jax_wrf/src")); sys.path.insert(0, "/home/user/jax_wrf/scripts")
import jax, jax.numpy as jnp, numpy as np
import benchmark_real_cases as B
import wrf_jax.core.direct_step as DS
from pathlib import Path
PHYS = os.environ.get("PHYS", "dyn"); S = Path(sys.argv[1]); nx = int(sys.argv[2]); tag = sys.argv[3]
case = B.CASES["great_plains"]
ds, _ = B._background_ds(case, S / "mr/event_inputs" / case.subdir, B._time(case.first_scan), False)
pm = "dynamics_only" if PHYS == "dyn" else "conus"
d = B.build_case_from_era5(ds, S / f"adc_local/pcases/ub_{PHYS}_{nx}", nx=nx, ny=nx, nz=10, dx=4000.0, dt=20.0, physics_mode=pm)
asm = B.assemble_runtime(d); x = B.init_state_from_assembly(asm)
kern = B.make_differentiable_step(asm, smooth_physics=True)
x = jax.jit(kern)(x)
rng = np.random.default_rng(1)
w = tuple(jnp.asarray(rng.standard_normal(a.shape), a.dtype) if jnp.issubdtype(a.dtype, jnp.floating) else np.zeros(a.shape, jax.dtypes.float0) for a in x.arrays)
dx = tuple(jnp.asarray(rng.standard_normal(a.shape), a.dtype) if jnp.issubdtype(a.dtype, jnp.floating) else np.zeros(a.shape, jax.dtypes.float0) for a in x.arrays)
res = {}
fa = lambda arrs: kern(type(x)(x.array_names, arrs, x.time)).arrays
def ad():
    with DS.stage_jit("adjoint"):
        _, pb = jax.vjp(fa, x.arrays)
        g = pb(w)[0]
    jax.block_until_ready([l for l in jax.tree.leaves(g) if l.dtype != jax.dtypes.float0]); return g
def tl():
    with DS.stage_jit("tangent"):
        o, t = jax.jvp(fa, (x.arrays,), (dx,))
    jax.block_until_ready([l for l in jax.tree.leaves(t) if l.dtype != jax.dtypes.float0]); return t
for name, f in (("tl", tl), ("ad", ad)):
    t0 = time.perf_counter(); out = f(); res[name + "_first_s"] = time.perf_counter() - t0
    ts = []
    for _ in range(3):
        t0 = time.perf_counter(); out = f(); ts.append(time.perf_counter() - t0)
    res[name + "_warm_s"] = min(ts)
    res[name + "_sum"] = float(sum(np.sum(np.asarray(l, np.float64)) for l in jax.tree.leaves(out) if l.dtype != jax.dtypes.float0 and np.isfinite(np.asarray(l)).all()))
ents = list(DS._STAGE_JIT_CACHE.values())
if ents and len(ents[0]) > 2:
    res["used_inputs_mean"] = float(np.mean([len(e[2]) for e in ents])); res["stages"] = len(ents)
print(tag, json.dumps(res), flush=True)
