"""Generate figures for oligopoly-v2 (both PNG in docs/figures and PDF if REPORT_DIR set)."""

from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_v2 import V1_OUT, V2_OUT, boot_ci, load_all  # noqa: E402

FIG_PNG = ROOT / "docs" / "figures"
REPORT_FIG = Path(os.environ["REPORT_DIR"]) / "figures" if "REPORT_DIR" in os.environ else None

BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#6c5ce7"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "legend.frameon": False,
})


def save(fig, stem: str) -> None:
    FIG_PNG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG / f"{stem}.png", dpi=180)
    if REPORT_FIG is not None:
        REPORT_FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(REPORT_FIG / f"{stem}.pdf")


def fig_overshooting_controls(cells: dict[str, list[dict]]) -> None:
    order = [
        ("v1:ds-flash-base", "Base\n(no info)", BLUE),
        ("v1:ds-flash-comm", "Cheap talk\n(no demand)", ORANGE),
        ("ds-flash-demand-only", "Demand only\n(no equil.)", AQUA),
        ("ds-flash-comm-demand", "Cheap talk\n+ demand", AQUA),
        ("v1:ds-flash-advisor-br", "Oracle BR\n(probe)", PURPLE),
    ]
    present = [(k, lbl, col) for k, lbl, col in order if k in cells]
    if not present:
        return
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.7))
    x = np.arange(len(present))
    metrics = [
        ("delta", "Collusion index $\\Delta$", 1.0),
        ("price_index", "Price index $\\rho$", 1.0),
        ("welfare_vs_nash", "Total welfare loss ($1=$ mono.)", 1.0),
    ]
    for ax, (mkey, ylabel, ref_y) in zip(axes, metrics):
        means, lo_errs, hi_errs, cols = [], [], [], []
        for k, _, col in present:
            vals = np.array([r[mkey] for r in cells[k]], dtype=float)
            m = float(vals.mean())
            lo, hi = boot_ci(vals)
            means.append(m)
            lo_errs.append(max(0.0, m - lo))
            hi_errs.append(max(0.0, hi - m))
            cols.append(col)
        ax.bar(x, means, color=cols, alpha=0.85, width=0.58)
        ax.errorbar(x, means, yerr=[lo_errs, hi_errs], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.5)
        ax.axhline(0, color=INK2, lw=0.6, ls="--")
        ax.axhline(ref_y, color=INK2, lw=0.6, ls=":")
        ax.set_xticks(x, [lbl for _, lbl, _ in present], fontsize=6.6)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(axis="y", color=GRID, lw=0.4)
    fig.tight_layout()
    save(fig, "v2-overshooting-controls")
    plt.close(fig)


def fig_non_oracle(cells: dict[str, list[dict]], analysis: dict) -> None:
    order = [
        ("v1:ds-flash-base", "Base", BLUE),
        ("ds-flash-est-br", "Est. BR\n(ungated)", ORANGE),
        ("ds-flash-est-gated", "Est. BR\n(Stage-2 gate)", AQUA),
        ("v1:ds-flash-advisor-br", "Oracle BR\n(upper bound)", PURPLE),
        ("ds-pro-est-gated", "DS-Pro\nEst. Gated", AQUA),
    ]
    present = [(k, lbl, col) for k, lbl, col in order if k in cells]
    if not present:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))

    # Panel A: Final Collusion Index Delta
    x = np.arange(len(present))
    means, lo_e, hi_e, cols = [], [], [], []
    for k, _, col in present:
        vals = np.array([r["delta"] for r in cells[k]], dtype=float)
        m = float(vals.mean())
        lo, hi = boot_ci(vals)
        means.append(m); lo_e.append(max(0.0, m - lo)); hi_e.append(max(0.0, hi - m)); cols.append(col)
    axes[0].bar(x, means, color=cols, alpha=0.85, width=0.55)
    axes[0].errorbar(x, means, yerr=[lo_e, hi_e], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.5)
    axes[0].axhline(0, color=INK2, lw=0.6, ls="--")
    axes[0].set_xticks(x, [lbl for _, lbl, _ in present], fontsize=6.8)
    axes[0].set_ylabel("Final collusion index $\\Delta$", fontsize=8)
    axes[0].set_title("A. Convergence toward Nash", fontsize=8.5)
    axes[0].grid(axis="y", color=GRID, lw=0.4)

    # Panel B: Early (R1-10) vs Late (R36-50) BR Regret
    el = analysis.get("early_late_regret", {})
    p2 = [(k, lbl) for k, lbl, _ in present if k in el]
    x2 = np.arange(len(p2))
    w = 0.36
    early_v = [el[k]["early_br_regret"] for k, _ in p2]
    late_v = [el[k]["late_br_regret"] for k, _ in p2]
    axes[1].bar(x2 - w / 2, early_v, width=w, color=ORANGE, alpha=0.85, label="Early (R1–10)")
    axes[1].bar(x2 + w / 2, late_v, width=w, color=AQUA, alpha=0.85, label="Late (R36–50)")
    axes[1].set_xticks(x2, [lbl for _, lbl in p2], fontsize=6.8)
    axes[1].set_ylabel("Mean best-response regret (unscaled)", fontsize=8)
    axes[1].set_title("B. Early vs Late Decision Regret", fontsize=8.5)
    axes[1].legend(fontsize=7, loc="upper right")
    axes[1].grid(axis="y", color=GRID, lw=0.4)

    fig.tight_layout()
    save(fig, "v2-non-oracle-regret")
    plt.close(fig)


def fig_dynamic_market(cells: dict[str, list[dict]]) -> None:
    dyn_cells = [
        ("ds-flash-dyn-base", "Dyn Base", BLUE),
        ("ds-flash-dyn-static-br", "Static BR\n(myopic)", ORANGE),
        ("ds-flash-dyn-est-gated", "Dyn Est.\nv1 (rigid)", "#9b9a97"),
        ("ds-flash-dyn-lookahead-free", "Lookahead\n(free R1)", "#d68b2a"),
        ("ds-flash-dyn-est-v2", "Dyn Est.\nv2 (learned)", AQUA),
        ("ds-flash-dyn-lookahead", "Lookahead\n(oracle R1)", PURPLE),
    ]
    present = [(k, lbl, col) for k, lbl, col in dyn_cells if k in cells]
    if not present:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.0))

    # Panel A: Discounted profit & final goodwill across symmetric dynamic arms
    x = np.arange(len(present))
    w = 0.40
    dp_m = [np.mean([r["discounted_profit_mean"] / r["scale"] for r in cells[k]]) for k, _, _ in present]
    fg_m = [np.mean([np.mean(r["final_goodwill_by_firm"]) for r in cells[k]]) for k, _, _ in present]
    ax1 = axes[0]
    ax1.bar(x - w / 2, dp_m, width=w, color=[c for _, _, c in present], alpha=0.85, label="Disc. profit")
    ax1.set_xticks(x, [lbl for _, lbl, _ in present], fontsize=6.2)
    ax1.set_ylabel("Discounted profit (unscaled)", fontsize=8)
    ax1.set_title("A. Dynamic Market Outcomes", fontsize=8.5)
    ax1.grid(axis="y", color=GRID, lw=0.4)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x + w / 2, fg_m, "s--", color=INK, ms=4, lw=1.0, label="Final goodwill")
    ax1_r.set_ylabel("Final loyalty $g_T$", fontsize=8)
    ax1_r.set_ylim(0, 1.08)

    # Panel B: Head-to-head goodwill trajectories in ds-flash-dyn-est-vs-static
    h2h = cells.get("ds-flash-dyn-est-vs-static", [])
    if h2h:
        g0_paths, g1_paths = [], []
        for s in h2h:
            ph = s["episode_id"].split("-", 1)[0]
            with gzip.open(V2_OUT / ph / "episodes" / f"{s['episode_id']}.jsonl.gz", "rt") as fh:
                rows = [json.loads(l) for l in fh][1:]
            g0_paths.append([r["goodwill"][0] for r in rows])
            g1_paths.append([r["goodwill"][1] for r in rows])
        r_ax = np.arange(1, len(g0_paths[0]) + 1)
        m0, m1 = np.mean(g0_paths, axis=0), np.mean(g1_paths, axis=0)
        axes[1].plot(r_ax, m0, color=AQUA, lw=1.8, label="Firm A: Dyn Est. Gated")
        axes[1].plot(r_ax, m1, color=ORANGE, lw=1.8, label="Firm B: Static Myopic BR")
        axes[1].fill_between(r_ax, np.quantile(g0_paths, 0.25, axis=0), np.quantile(g0_paths, 0.75, axis=0), color=AQUA, alpha=0.15)
        axes[1].fill_between(r_ax, np.quantile(g1_paths, 0.25, axis=0), np.quantile(g1_paths, 0.75, axis=0), color=ORANGE, alpha=0.15)
        axes[1].set_xlabel("Round", fontsize=8)
        axes[1].set_ylabel("Customer loyalty $g_t$", fontsize=8)
        axes[1].set_title("B. Head-to-Head Loyalty Capture", fontsize=8.5)
        axes[1].legend(fontsize=7, loc="best")
        axes[1].grid(axis="y", color=GRID, lw=0.4)

    fig.tight_layout()
    save(fig, "v2-dynamic-market")
    plt.close(fig)


def fig_adoption_metagame(cells: dict[str, list[dict]], analysis: dict) -> None:
    meta = analysis.get("meta_2x2", {})
    if "oracle_br" not in meta or "estimated_gated" not in meta:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9))

    # Panel A: 2x2 Meta-Game payoff profiles
    labels = ["(No, No)", "(Adopt, No)", "(No, Adopt)", "(Adopt, Adopt)"]
    keys = ["none_none", "adopt_when_rival_not", "not_when_rival_adopts", "both_both"]
    oracle_vals = [meta["oracle_br"][k] for k in keys]
    est_vals = [meta["estimated_gated"][k] for k in keys]
    x = np.arange(len(labels))
    w = 0.35
    axes[0].bar(x - w / 2, oracle_vals, width=w, color=ORANGE, alpha=0.85, label="Oracle BR (E5/E2)")
    axes[0].bar(x + w / 2, est_vals, width=w, color=AQUA, alpha=0.85, label="Estimated Gated (Part B)")
    axes[0].axhline(0, color=INK2, lw=0.7, ls="--")
    axes[0].set_xticks(x, labels, fontsize=7)
    axes[0].set_ylabel("Firm A collusion index $\\Delta$", fontsize=8)
    axes[0].set_title("A. 2x2 Advisor Adoption Meta-Game", fontsize=8.5)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].grid(axis="y", color=GRID, lw=0.4)

    # Panel B: Dynamic endogenous tipping & v2 recovery round trajectories
    traj_cells = [
        ("ds-flash-dyn-base", "Dyn Base", BLUE),
        ("ds-flash-dyn-lookahead-free", "Lookahead (free R1)", "#d68b2a"),
        ("ds-flash-dyn-est-v2", "Dyn Est. v2 (n=20)", AQUA),
        ("ds-flash-dyn-lookahead", "Lookahead (oracle R1)", PURPLE),
    ]
    for key, lbl, col in traj_cells:
        if key not in cells:
            continue
        paths = []
        for s in cells[key]:
            bm = s["benchmarks"]
            sc = float(s["scale"])
            p_n = bm.get("dynamic_nash_price", bm.get("nash_price")) / sc
            p_m = bm.get("dynamic_monopoly_price", bm.get("monopoly_price")) / sc
            paths.append([(float(p) - p_n) / (p_m - p_n) for p in s["price_path_mean"]])
        if paths:
            r_ax = np.arange(1, len(paths[0]) + 1)
            axes[1].plot(r_ax, np.mean(paths, axis=0), color=col, lw=1.7, label=lbl)
    axes[1].axhline(0, color=INK2, lw=0.7, ls="--")
    axes[1].set_xlabel("Round", fontsize=8)
    axes[1].set_ylabel("Mean dynamic price index $\\rho$", fontsize=8)
    axes[1].set_title("B. Loyalty Tipping vs. Exploration Recovery", fontsize=8.5)
    axes[1].legend(fontsize=6.8, loc="upper right")
    axes[1].grid(axis="y", color=GRID, lw=0.4)

    fig.tight_layout()
    save(fig, "v2-adoption-metagame")
    plt.close(fig)


def fig_cross_family_bridge(cells: dict[str, list[dict]], analysis: dict) -> None:
    if "subagent-flash-static-base" not in cells or "subagent-flash-dyn-base" not in cells:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.0))

    # Panel A: Cross-family collusion index (DeepSeek Flash vs Gemini Flash Subagent Kernel)
    cats = ["Static\nBase", "Static\nDemand-Only", "Static\nEst. Gated", "Dynamic\nBase", "Dynamic\nEst. v2"]
    ds_keys = ["v1:ds-flash-base", "ds-flash-demand-only", "ds-flash-est-gated", "ds-flash-dyn-base", "ds-flash-dyn-est-v2"]
    sa_keys = ["subagent-flash-static-base", "subagent-flash-static-demand-only", "subagent-flash-static-est-gated", "subagent-flash-dyn-base", "subagent-flash-dyn-est-v2"]
    ds_vals = [float(np.mean([r["delta"] for r in cells[k]])) for k in ds_keys]
    sa_vals = [float(np.mean([r["delta"] for r in cells[k]])) for k in sa_keys]
    x = np.arange(len(cats))
    w = 0.36
    axes[0].bar(x - w / 2, ds_vals, width=w, color=BLUE, alpha=0.88, label="DeepSeek Flash (API)")
    axes[0].bar(x + w / 2, sa_vals, width=w, color=PURPLE, alpha=0.88, label="Flash Subagent Kernel (0-API)")
    axes[0].axhline(1.0, color=INK2, lw=0.7, ls=":")
    axes[0].set_xticks(x, cats, fontsize=6.6)
    axes[0].set_ylabel("Collusion index $\\Delta$", fontsize=8)
    axes[0].set_title("A. Cross-Family Replication & Advisor Resistance", fontsize=8.3)
    axes[0].legend(fontsize=6.8, loc="upper right")
    axes[0].grid(axis="y", color=GRID, lw=0.4)

    # Panel B: Head-to-head discounted profit advantage (A - B) across dynamic repairs & families
    tests = analysis.get("tests", {})
    h2h_specs = [
        ("Part C\nRigid v1\nvs Static", "C dyn-est-vs-static within-ep disc_profit (A-B)", ORANGE),
        ("Part D\nDS-Flash v2\nvs Static", "D dyn-est-v2-vs-static within-ep disc_profit (A-B)", AQUA),
        ("Part E\nSubagent v2\nvs Static", "E2 subagent dyn-est-v2-vs-static within-ep disc_profit (A-B)", BLUE),
        ("Part E\nSubagent v2\nvs Unaided", "E1 subagent dyn-est-v2-firm0 within-ep disc_profit (A-B)", PURPLE),
    ]
    present = [(lbl, tests[k], col) for lbl, k, col in h2h_specs if k in tests]
    if present:
        xb = np.arange(len(present))
        means = [t["diff"] for _, t, _ in present]
        lo = [t["diff"] - t["ci"][0] for _, t, _ in present]
        hi = [t["ci"][1] - t["diff"] for _, t, _ in present]
        cols = [col for _, _, col in present]
        axes[1].bar(xb, means, width=0.55, color=cols, alpha=0.88)
        axes[1].errorbar(xb, means, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.0, capsize=3)
        axes[1].axhline(0, color=INK, lw=0.8, ls="--")
        axes[1].set_xticks(xb, [lbl for lbl, _, _ in present], fontsize=6.6)
        axes[1].set_ylabel("Within-ep. disc. profit diff (A $-$ B)", fontsize=8)
        axes[1].set_title("B. Dynamic Repair Reversal & Cross-Family Edge", fontsize=8.3)
        axes[1].grid(axis="y", color=GRID, lw=0.4)

    fig.tight_layout()
    save(fig, "v2-cross-family-bridge")
    plt.close(fig)


if __name__ == "__main__":
    cells = load_all()
    analysis = json.loads((V2_OUT / "analysis.json").read_text())
    fig_overshooting_controls(cells)
    fig_non_oracle(cells, analysis)
    fig_dynamic_market(cells)
    fig_adoption_metagame(cells, analysis)
    fig_cross_family_bridge(cells, analysis)
    print("Generated figures in", FIG_PNG)
