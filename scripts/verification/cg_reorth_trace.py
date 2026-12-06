#!/usr/bin/env python3
"""Float32 CG convergence on a radar-like stiff Gauss-Newton problem, with and without reorthogonalization.

The problem is the one in ``tests/unit/test_ritz_ghosts.py``: ``J`` is 80 x 160, with one
singular value of 1.4e4 (an eigenvalue of about 2e8 in ``I + J^T J``) above a decaying
spectrum. For each iteration count ``m`` the solver ``gn_solve_lmp`` is run from zero
for ``m`` iterations. CG is deterministic, so the result is the m-th iterate. The true
residual and A-norm error are computed in float64 against a float64 solve.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from wrf_jax.da.fused_4dvar import gn_solve_lmp


def stiff(seed=1):
    rng = np.random.default_rng(seed)
    m, n = 80, 160
    u, _ = np.linalg.qr(rng.standard_normal((m, m)))
    w, _ = np.linalg.qr(rng.standard_normal((n, m)))
    sing = np.concatenate([[1.4e4], 30.0 * np.exp(-0.1 * np.arange(m - 1))])
    jfull = u @ np.diag(sing) @ w.T
    jmat = jnp.asarray(jfull.astype(np.float32))
    d = (jnp.asarray(rng.standard_normal(m), jnp.float32),)
    a = np.eye(n) + jfull.T @ jfull
    b = jfull.T @ np.asarray(d[0], float)
    exact = np.linalg.solve(a, -b)
    ops = (lambda p: (jmat @ p[0],)), (lambda q: (jmat.T @ q[0],))
    return ops, (jnp.zeros(n, jnp.float32),), d, a, b, exact


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--out", type=Path, default=Path("results/reorth_demo/cg_reorth_float32.json"))
    args = p.parse_args()
    (jac, jac_t), v, d, a, b, exact = stiff()
    lam = np.linalg.eigvalsh(a)
    out = {"problem": {"n": 160, "m": 80, "lambda_max": float(lam[-1]), "lambda_min": float(lam[0]),
                       "kappa": float(lam[-1] / lam[0]), "dtype": "float32"},
           "script": "scripts/verification/cg_reorth_trace.py"}
    for name, reorth in (("plain", False), ("reorth", True)):
        res, err = [], []
        for m in range(1, args.iters + 1):
            dv = gn_solve_lmp(jac, jac_t, v, d, m, rtol=0.0, reorth=reorth)[0]
            x = np.asarray(dv[0], float)
            e = x - exact
            res.append(float(np.linalg.norm(a @ x + b) / np.linalg.norm(b)))
            err.append(float(np.sqrt(e @ a @ e / (exact @ a @ exact))))
        out[name], out[name + "_anorm_error"] = res, err
        print(name, "residual", f"{res[-1]:.3e}", "A-norm error", f"{err[-1]:.3e}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
