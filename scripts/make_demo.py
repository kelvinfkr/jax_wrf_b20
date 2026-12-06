#!/usr/bin/env python3
"""Build the interactive results page ``docs/demo/index.html`` from committed result files.

Nothing is computed here except reading and reshaping: every number the page shows comes
from a file under ``results/`` and each panel names its file. Sections whose result file
is missing are left out, so the page can be rebuilt as results land.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "demo" / "index.html"


def _load(rel):
    p = RES / rel
    return json.loads(p.read_text()) if p.exists() else None


def twin_section(stem):
    js = _load(f"twin_a100/{stem}.json")
    npz = RES / "twin_a100" / f"{stem}_maps.npz"
    if js is None or not npz.exists():
        return None
    z = np.load(npz)
    r2 = lambda a: np.round(np.asarray(a, float), 3).tolist()  # noqa: E731
    an = js["analysis"]
    return {
        "source": f"results/twin_a100/{stem}.json",
        "maps_source": f"results/twin_a100/{stem}_maps.npz",
        "config": {k: js["config"][k] for k in ("nx", "ny", "nz", "window", "obs_every", "outer", "inner")},
        "hardware": js.get("hardware"),
        "truth": js["truth"],
        "theta_true": r2(z["theta_true"]),
        "theta_hat": r2(z["theta_hat"]),
        "rain": z["rain_cols"].astype(int).tolist(),
        "interior": z["interior"].astype(int).tolist(),
        "cost": {k: v["cost"] for k, v in an.items()},
        "cg": {k: [c["rel"] for c in v["cg"]] for k, v in an.items()},
        "theta_scores": an.get("state_param", {}).get("theta"),
        "forecast": {k: [[e["lead_min"], round(e["dbz3d_rmse"], 3)] for e in v] for k, v in js["forecast"].items()},
    }


def main():
    data = {
        "fused": _load("fused_l4/fused_check_dynamics.json"),
        "multires": _load("multires/multires_hvp_dynamics_cpu_nx28_w3.json"),
        "batched": {k: _load(f"batched_tlad/time_batched_tlad_{k}.json") for k in ("dyn", "mp_only", "conus")},
        "reorth": _load("reorth_demo/cg_reorth_float32.json"),
        "twin": None,
    }
    for stem in ("twin_great_plains_mp_only_v5_outer10_inner12", "twin_great_plains_mp_only_v2_lmp_inner40"):
        t = twin_section(stem)
        if t:
            data["twin"] = t
            break
    data["batched"] = {k: v for k, v in data["batched"].items() if v}
    html = (Path(__file__).with_name("demo_template.html")).read_text()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":"))))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
