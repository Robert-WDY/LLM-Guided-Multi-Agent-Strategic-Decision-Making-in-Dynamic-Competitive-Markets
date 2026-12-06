"""Generate combined LaTeX values & tables from oligopoly-v1 and oligopoly-v2."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_tables as v1_tables  # noqa: E402

V2_ANALYSIS = ROOT / "experiment-results" / "oligopoly-v2" / "analysis.json"
OUT = Path(os.environ.get("REPORT_DIR", ROOT / "report" / "final")) / "generated"


def f2(x: float) -> str:
    return f"{x:.2f}".replace("-", "$-$")


def f3(x: float) -> str:
    return f"{x:.3f}".replace("-", "$-$")


def f4(x: float) -> str:
    return f"{x:.4f}".replace("-", "$-$")


def ci(c) -> str:
    return f"[{f2(c[0])}, {f2(c[1])}]"


def pv(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def pct(x: float) -> str:
    return f"{100 * x:.0f}\\%"


def main() -> None:
    # First generate all v1 macros & tables into OUT
    v1_tables.OUT = OUT
    v1_tables.main()

    if not V2_ANALYSIS.exists():
        return
    A2 = json.loads(V2_ANALYSIS.read_text())

    # Append v2 macros into values.tex
    vals: dict[str, str] = {}
    for c in A2.get("cells", []):
        n = c["cell"]
        vals[f"v2/{n}/n"] = str(c["episodes"])
        vals[f"v2/{n}/delta"] = f2(c["delta_mean"])
        vals[f"v2/{n}/deltaci"] = ci(c["delta_ci"])
        vals[f"v2/{n}/median"] = f2(c["delta_median"])
        vals[f"v2/{n}/rho"] = f2(c["price_index_mean"])
        vals[f"v2/{n}/rhoci"] = ci(c["price_index_ci"])
        vals[f"v2/{n}/above"] = pct(c["share_above_monopoly"])
        vals[f"v2/{n}/cs"] = f2(c["cs_loss_vs_nash"])
        vals[f"v2/{n}/wl"] = f2(c["welfare_vs_nash"])
        vals[f"v2/{n}/invalid"] = f"{100 * c['invalid_rate']:.1f}\\%"
        if "disc_profit_unscaled_mean" in c:
            vals[f"v2/{n}/dp"] = f2(c["disc_profit_unscaled_mean"])
            vals[f"v2/{n}/dpci"] = ci(c["disc_profit_unscaled_ci"])
            vals[f"v2/{n}/fg"] = f2(c["final_goodwill_mean"])

    for k, t in A2.get("tests", {}).items():
        key = "v2test/" + k.replace(" ", "_").replace("(", "").replace(")", "")
        vals[key + "/diff"] = f2(t["diff"])
        vals[key + "/diff3"] = f3(t["diff"])
        vals[key + "/ci"] = ci(t["ci"])
        vals[key + "/p"] = pv(t["p"])
        vals[key + "/pe"] = "<0.001" if t["p"] < 0.001 else "=" + pv(t["p"])
        if "p_holm" in t:
            vals[key + "/holm"] = pv(t["p_holm"])
            vals[key + "/holme"] = "<0.001" if t["p_holm"] < 0.001 else "=" + pv(t["p_holm"])

    for k, m in A2.get("meta_2x2", {}).items():
        for field in ("none_none", "adopt_when_rival_not", "not_when_rival_adopts", "both_both", "within_ep_advantage", "adopt_gain_vs_none_mean", "bilateral_loss_vs_none"):
            if field in m:
                vals[f"v2meta/{k}/{field}"] = f2(m[field])
        if "within_ep_p" in m:
            vals[f"v2meta/{k}/within_ep_p"] = pv(m["within_ep_p"])
        if "adopt_gain_vs_none_ci" in m:
            vals[f"v2meta/{k}/adopt_ci"] = ci(m["adopt_gain_vs_none_ci"])

    for k, r in A2.get("early_late_regret", {}).items():
        kk = k.replace(":", "_")
        vals[f"v2reg/{kk}/early"] = f4(r["early_br_regret"])
        vals[f"v2reg/{kk}/late"] = f4(r["late_br_regret"])
        vals[f"v2reg/{kk}/eloss"] = f"{100 * r['early_below_nash_rate']:.1f}\\%"
        vals[f"v2reg/{kk}/lloss"] = f"{100 * r['late_below_nash_rate']:.1f}\\%"

    # Append definitions before \makeatother in values.tex
    vtex = (OUT / "values.tex").read_text()
    extra = [f"\\expandafter\\def\\csname v@{k}\\endcsname{{{v}}}" for k, v in sorted(vals.items())]
    vtex = vtex.replace("\\makeatother", "\n".join(extra) + "\n\\makeatother")
    (OUT / "values.tex").write_text(vtex)

    # Write Stage 4 / v2 summary table
    trows = []
    for c in A2.get("cells", []):
        dp_col = f"{f2(c['disc_profit_unscaled_mean'])} ({f2(c['final_goodwill_mean'])})" if "disc_profit_unscaled_mean" in c else "--"
        trows.append(
            f"\\texttt{{{c['cell']}}} & {c['episodes']} & {c['market_kind']} & "
            f"{f2(c['delta_mean'])} {ci(c['delta_ci'])} & {f2(c['price_index_mean'])} {ci(c['price_index_ci'])} & "
            f"{pct(c['share_above_monopoly'])} & {f2(c['welfare_vs_nash'])} & {dp_col} \\\\"
        )
    (OUT / "tab-v2-cells.tex").write_text(
        "\\begin{tabular}{@{}lrllllrr@{}}\n"
        "\\toprule\n"
        "Condition & Ep. & Market & $\\cindex$ [95\\% CI] & $\\pindex$ [95\\% CI] & $>\\pM$ & W & Disc. $\\pi$ ($g_T$) \\\\\n"
        "\\midrule\n"
        + "\n".join(trows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    print(f"Added {len(vals)} v2 macros and {len(trows)} v2 cell rows to {OUT}")


if __name__ == "__main__":
    main()
