#!/usr/bin/env python3
"""Nyström preconditioners on a float64 problem with the twin's spectral shape.

``G = J J^T`` has eigenvalues 2e8, 4e6 and then 7e5 exp(-0.29 i) plus a slowly decaying
floor, as measured by the Nyström sketch of the twin (Section 7). CG on
``(I + G) x = -b`` is run unpreconditioned, with the rank-24 Nyström pairs deflated to
1 (the LMP form), and with the Frangella-Tropp-Udell scaling. Reported per
iteration: relative A-norm error, true relative residual, and the fraction of the
optimal quadratic-model decrease achieved, q(x)/q(x*).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def run(seed, k=24, ell=32, iters=40):
    rng = np.random.default_rng(seed)
    n = m = 1500
    w, _ = np.linalg.qr(rng.standard_normal((n, m)))
    i = np.arange(m - 2)
    eig = np.concatenate([[2e8, 4e6], 7e5 * np.exp(-0.29 * i) + 0.5 * np.exp(-0.002 * i)])
    jm = w * np.sqrt(eig)
    a_full = np.eye(n) + jm @ jm.T
    b = jm @ rng.standard_normal(m)
    xs = np.linalg.solve(a_full, -b)
    om, _ = np.linalg.qr(rng.standard_normal((n, ell)))
    y = jm @ (jm.T @ om)
    nu = np.finfo(float).eps * np.sqrt(n) * np.linalg.norm(y)
    y = y + nu * om
    c = np.linalg.cholesky(om.T @ y)
    bb = np.linalg.solve(c, y.T).T
    u, sv, _ = np.linalg.svd(bb, full_matrices=False)
    lam = np.maximum(sv ** 2 - nu, 0)[:k]
    u = u[:, :k]
    qs = 0.5 * xs @ a_full @ xs + b @ xs
    precs = {"plain": lambda r: r,
             "deflate_to_1": lambda r: r + u @ ((1 / (1 + lam) - 1) * (u.T @ r)),
             "ftu": lambda r: r + u @ (((1 + lam[-1]) / (1 + lam) - 1) * (u.T @ r))}
    out = {}
    for name, pinv in precs.items():
        x = np.zeros(n)
        r = -b - a_full @ x
        z = pinv(r)
        p = z.copy()
        rz = r @ z
        rows = []
        for _ in range(iters):
            ap = a_full @ p
            al = rz / (p @ ap)
            x += al * p
            r -= al * ap
            z = pinv(r)
            rzn = r @ z
            p = z + rzn / rz * p
            rz = rzn
            e = x - xs
            rows.append({"a_norm_error": float(np.sqrt(e @ a_full @ e / (xs @ a_full @ xs))),
                         "residual": float(np.linalg.norm(a_full @ x + b) / np.linalg.norm(b)),
                         "q_fraction": float((0.5 * x @ a_full @ x + b @ x) / qs)})
        out[name] = rows
    return {"nystrom_lam_head": lam[:4].tolist(), "nystrom_lam_tail": lam[-3:].tolist(), "runs": out}


def main():
    res = {"script": "scripts/verification/nystrom_precond_toy.py", "precision": "float64",
           "seeds": {str(s): run(s) for s in (0, 1)}}
    out = Path("results/reorth_demo/nystrom_precond_toy.json")
    out.write_text(json.dumps(res, indent=1))
    for s, r in res["seeds"].items():
        for it in (19, 39):
            print(s, it + 1, {k: round(v[it]["q_fraction"], 4) for k, v in r["runs"].items()})


if __name__ == "__main__":
    main()
