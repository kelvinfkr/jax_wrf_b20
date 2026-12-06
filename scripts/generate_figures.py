#!/usr/bin/env python3
"""Generate publication-grade figures (PDF + 300-DPI PNG) from measured JSON benchmarks.

Reads ONLY real measured results under ``results/`` and ``docs/benchmarks/``;
never fabricates numbers. Styled for Nature Computational Science.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
BENCH_DIR = REPO_ROOT / "docs" / "benchmarks"
FIG_DIR = REPO_ROOT / "docs" / "figures"

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#666666",
}


def _apply_ncs_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[figures] Saved {FIG_DIR / stem}.{{png,pdf}}")


def _load_json(*candidates: Path) -> dict[str, Any] | None:
    for p in candidates:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def make_fig1_phase1_ad_remat() -> bool:
    data = _load_json(RESULTS_DIR / "phase1_grad_remat.json", BENCH_DIR / "phase1_grad_remat.json")
    if not data:
        print("[figures] Skipping Fig 1 (phase1_grad_remat.json not found)")
        return False

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))

    # Panel (a): Backprop horizon XLA temp memory (remat=False vs remat=True)
    ax = axes[0]
    runs = data.get("horizon_vram_benchmark", {}).get("runs", {})
    remat_t = {int(r["n_steps"]): r for r in runs.get("remat_true", [])}
    remat_f = {int(r["n_steps"]): r for r in runs.get("remat_false", [])}
    horizons = sorted(set(remat_t) & set(remat_f))

    if horizons and remat_t and remat_f:
        y_t = [remat_t[h]["xla_temp_mb"] for h in horizons]
        y_f = [remat_f[h]["xla_temp_mb"] for h in horizons]
        ax.plot(horizons, y_f, "o-", color=PALETTE["vermillion"], lw=2.0, label="No checkpointing (O(N))")
        ax.plot(horizons, y_t, "s-", color=PALETTE["blue"], lw=2.0, label="Nested jax.remat (O(√N))")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(horizons)
        ax.set_xticklabels([str(h) for h in horizons])
        ax.set_xlabel("Backpropagation horizon (RK3 time steps)")
        ax.set_ylabel("XLA temporary memory (MB)")
        ax.set_title("a  Adjoint memory scaling on A100")
        ratio = y_f[-1] / max(y_t[-1], 1e-9)
        ax.annotate(
            f"{ratio:.1f}× reduction\n({y_f[-1]:.0f} → {y_t[-1]:.1f} MB)",
            xy=(horizons[-1], y_t[-1]),
            xytext=(horizons[-3], y_t[-1] * 4.5),
            arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
            fontsize=8,
            color=PALETTE["blue"],
            fontweight="bold",
        )
        ax.legend(frameon=False, loc="upper left")

    # Panel (b): Steady value_and_grad latency + kernel speedup annotation
    ax2 = axes[1]
    if horizons and remat_t and remat_f:
        ms_t = [remat_t[h]["steady_state_ms"] for h in horizons]
        ms_f = [remat_f[h]["steady_state_ms"] for h in horizons]
        ax2.plot(horizons, ms_f, "o--", color=PALETTE["vermillion"], lw=1.8, label="No checkpointing")
        ax2.plot(horizons, ms_t, "s-", color=PALETTE["green"], lw=2.0, label="Nested jax.remat")
        ax2.set_xscale("log", base=2)
        ax2.set_xticks(horizons)
        ax2.set_xticklabels([str(h) for h in horizons])
        ax2.set_xlabel("Backpropagation horizon (RK3 time steps)")
        ax2.set_ylabel("Steady value_and_grad latency (ms)")
        ax2.set_title("b  Adjoint compute overhead on A100")
        ax2.legend(frameon=False, loc="upper left")

        comp = data.get("kernel_benchmark", {}).get("comp_t_fr_the", {})
        if comp:
            sp = comp.get("speedup_ratio", 0)
            ax2.text(
                0.97,
                0.08,
                f"Implicit JVP kernel:\n{sp:.1f}× faster ({comp.get('legacy_100step_scan_ms', 0):.1f} → {comp.get('implicit_1step_ms', 0):.2f} ms)",
                transform=ax2.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.5,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F5F7FA", "edgecolor": "#CCCCCC"},
            )

    fig.tight_layout()
    _save(fig, "fig1_phase1_ad_remat")
    return True


def make_fig2_phase2_da() -> bool:
    data = _load_json(RESULTS_DIR / "phase2_da_benchmark.json", BENCH_DIR / "phase2_da_benchmark.json")
    if not data:
        print("[figures] Skipping Fig 2 (phase2_da_benchmark.json not found)")
        return False

    res = data.get("results", {})
    methods = [
        ("unassimilated", "Unassimilated", PALETTE["grey"]),
        ("static_nudging", "Static Nudging/OI", PALETTE["orange"]),
        ("observer_pde", "Observer PDE", PALETTE["blue"]),
        ("direct_inference", "Direct Inference", PALETTE["green"]),
        ("unrolled_var", "Unrolled 4D-Var", PALETTE["purple"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))

    # Panel (a): Normalized RMSE across T, U, V
    ax = axes[0]
    x = np.arange(len(methods))
    width = 0.25
    t_vals = [res[m]["rmse_t"] for m, _, _ in methods]
    u_vals = [res[m]["rmse_u"] for m, _, _ in methods]
    v_vals = [res[m]["rmse_v"] for m, _, _ in methods]

    ax.bar(x - width, t_vals, width, label="T (K)", color=PALETTE["blue"])
    ax.bar(x, u_vals, width, label="U (m/s)", color=PALETTE["green"])
    ax.bar(x + width, v_vals, width, label="V (m/s)", color=PALETTE["orange"])
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in methods], rotation=20, ha="right")
    ax.set_ylabel("Forecast RMSE")
    ax.set_title("a  5-way DA forecast error (US Great Plains)")
    ax.legend(frameon=False)

    # Panel (b): Gain vs Unassimilated vs Inference Latency
    ax2 = axes[1]
    for key, lbl, col in methods[2:]:
        row = res[key]
        lat = row.get("inference_ms", 0.0)
        gain = row.get("vs_unassim_pct", 0.0)
        ax2.scatter([lat], [gain], s=95, color=col, zorder=5, label=lbl)
        ax2.annotate(
            f"{lbl}\n({gain:+.1f}%, {lat:.1f} ms)",
            xy=(lat, gain),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=7.5,
            color=col,
            fontweight="bold",
        )
    static_gain = res.get("static_nudging", {}).get("vs_unassim_pct", 0.0)
    ax2.axhline(static_gain, color=PALETTE["orange"], linestyle="--", lw=1.2, label=f"Static Nudging ({static_gain:+.1f}%)")
    ax2.set_xlabel("Analysis + forecast inference latency (ms)")
    ax2.set_ylabel("RMSE reduction vs unassimilated (%)")
    ax2.set_title("b  Accuracy vs. latency Pareto front")
    ax2.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    _save(fig, "fig2_phase2_da_comparison")
    return True


def make_fig3_multiregion() -> bool:
    data = _load_json(RESULTS_DIR / "multiregion_da_benchmark.json", BENCH_DIR / "multiregion_da_benchmark.json")
    if not data:
        print("[figures] Skipping Fig 3 (multiregion_da_benchmark.json not found)")
        return False

    regions = data.get("regions", [])
    if not regions:
        return False

    short_names = {
        "us_great_plains": "US Great\nPlains",
        "east_asian_typhoon": "East Asian\nTyphoon",
        "tibetan_steep_terrain": "Tibetan\nTerrain",
        "maritime_continent": "Maritime\nContinent",
    }
    labels = [short_names.get(r["id"], r["id"]) for r in regions]
    x = np.arange(len(regions))
    width = 0.2

    da_specs = [
        ("static_nudging", "Static Nudging/OI", PALETTE["orange"]),
        ("observer_pde", "Observer PDE", PALETTE["blue"]),
        ("direct_inference", "Direct Inference", PALETTE["green"]),
        ("unrolled_var", "Unrolled 4D-Var", PALETTE["purple"]),
    ]

    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    for i, (key, lbl, col) in enumerate(da_specs):
        vals = [r["methods"][key]["vs_unassim_pct"] for r in regions]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=lbl, color=col)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.8,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Forecast RMSE reduction vs. unassimilated (%)")
    ax.set_title("Cross-regime generalization across four characteristic meteorological domains")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    _save(fig, "fig3_multiregion_generalization")
    return True


def main() -> None:
    _apply_ncs_style()
    made = []
    if make_fig1_phase1_ad_remat():
        made.append("fig1_phase1_ad_remat")
    if make_fig2_phase2_da():
        made.append("fig2_phase2_da_comparison")
    if make_fig3_multiregion():
        made.append("fig3_multiregion_generalization")
    print(f"[figures] Done. Generated {len(made)} figure(s): {made}")


if __name__ == "__main__":
    main()
