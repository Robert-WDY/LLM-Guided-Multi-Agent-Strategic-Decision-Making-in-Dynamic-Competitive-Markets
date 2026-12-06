"""Statistical analysis, 2x2 meta-game equilibrium, and figures for oligopoly-v2.

Reads both archived oligopoly-v1 baselines (e1, e2, e4) and new oligopoly-v2
results (part_a, part_b, part_c, and any part_d follow-ups) so all paired
comparisons use matched seeds 100..119.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V1_OUT = ROOT / "experiment-results" / "oligopoly-v1"
V2_OUT = ROOT / "experiment-results" / "oligopoly-v2"
FIG_DIR = ROOT / "docs" / "figures"
B = 10_000


def rng_for(*arrays) -> np.random.Generator:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.asarray(a, dtype=float).round(12).tobytes())
        h.update(b"|")
    return np.random.default_rng(int.from_bytes(h.digest()[:8], "little"))


def boot_ci(x: np.ndarray) -> tuple[float, float]:
    if len(x) < 2:
        return (float("nan"), float("nan"))
    idx = rng_for(x).integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def paired_boot_ci(diff: np.ndarray) -> tuple[float, float]:
    return boot_ci(diff)


def paired_sign_flip_p(diff: np.ndarray, alternative: str = "two") -> float:
    obs = float(diff.mean())
    flips = rng_for(diff, [1.0]).choice([-1.0, 1.0], size=(B, len(diff)))
    stats = (flips * diff).mean(axis=1)
    if alternative == "greater":
        return float((np.sum(stats >= obs) + 1) / (B + 1))
    if alternative == "less":
        return float((np.sum(stats <= obs) + 1) / (B + 1))
    return float((np.sum(np.abs(stats) >= abs(obs)) + 1) / (B + 1))


def perm_p(x: np.ndarray, y: np.ndarray, alternative: str = "two") -> float:
    obs = float(x.mean() - y.mean())
    pool = np.concatenate([x, y])
    rng = rng_for(x, y, [len(x)])
    stats = np.empty(B)
    for b in range(B):
        rng.shuffle(pool)
        stats[b] = pool[: len(x)].mean() - pool[len(x) :].mean()
    if alternative == "greater":
        return float((np.sum(stats >= obs) + 1) / (B + 1))
    if alternative == "less":
        return float((np.sum(stats <= obs) + 1) / (B + 1))
    return float((np.sum(np.abs(stats) >= abs(obs)) + 1) / (B + 1))


def boot_diff_ci(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    rng = rng_for(x, y)
    mx = x[rng.integers(0, len(x), size=(B, len(x)))].mean(axis=1)
    my = y[rng.integers(0, len(y), size=(B, len(y)))].mean(axis=1)
    d = mx - my
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for k, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - k) * p))
        adj[name] = running
    return adj


def load_all() -> dict[str, list[dict]]:
    cells: dict[str, list[dict]] = defaultdict(list)
    for ph in ("e1", "e2", "e3", "e4", "e5", "e6", "e7"):
        p = V1_OUT / ph / "summaries.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    s = json.loads(line)
                    cells[f"v1:{s['cell']}"].append(s)
    for ph in ("part_a", "part_b", "part_c", "part_d", "part_e", "part_e_static"):
        p = V2_OUT / ph / "summaries.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    s = json.loads(line)
                    cells[s["cell"]].append(s)
    return cells


def episode_rows_v2(s: dict) -> list[dict]:
    ph = s["episode_id"].split("-", 1)[0]
    path = V2_OUT / ph / "episodes" / f"{s['episode_id']}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh][1:]


def paired_test(cells: dict[str, list[dict]], name_a: str, name_b: str, metric: str = "delta", alt: str = "two", idx_a: int | None = None, idx_b: int | None = None) -> dict | None:
    ra = {r["seed"]: r for r in cells.get(name_a, [])}
    rb = {r["seed"]: r for r in cells.get(name_b, [])}
    common = sorted(set(ra) & set(rb))
    if not common:
        return None
    va = np.array([ra[s][metric][idx_a] if idx_a is not None else ra[s][metric] for s in common], dtype=float)
    vb = np.array([rb[s][metric][idx_b] if idx_b is not None else rb[s][metric] for s in common], dtype=float)
    diff = va - vb
    return {
        "contrast": f"{name_a} - {name_b}",
        "metric": metric,
        "alternative": alt,
        "n": len(common),
        "mean_a": float(va.mean()),
        "mean_b": float(vb.mean()),
        "diff": float(diff.mean()),
        "ci": paired_boot_ci(diff),
        "p": paired_sign_flip_p(diff, alt),
    }


def summarize_cells(cells: dict[str, list[dict]]) -> list[dict]:
    out = []
    for name, rows in sorted(cells.items()):
        if name.startswith("v1:"):
            continue
        d = np.array([r["delta"] for r in rows], dtype=float)
        pi = np.array([r["price_index"] for r in rows], dtype=float)
        row = {
            "cell": name,
            "episodes": len(rows),
            "n": rows[0]["n"],
            "market_kind": rows[0].get("market_kind", "static"),
            "delta_mean": float(d.mean()),
            "delta_ci": boot_ci(d),
            "delta_median": float(np.median(d)),
            "price_index_mean": float(pi.mean()),
            "price_index_ci": boot_ci(pi),
            "share_above_monopoly": float(np.mean(pi > 1.0)),
            "welfare_vs_nash": float(np.mean([r["welfare_vs_nash"] for r in rows])),
            "cs_loss_vs_nash": float(np.mean([r["cs_loss_vs_nash"] for r in rows])),
            "invalid_rate": float(np.mean([r["invalid_rate"] for r in rows])),
            "tokens": int(sum(r["input_tokens"] + r["output_tokens"] for r in rows)),
        }
        if "discounted_profit_mean" in rows[0]:
            dp = np.array([r["discounted_profit_mean"] / r["scale"] for r in rows], dtype=float)
            fg = np.array([np.mean(r["final_goodwill_by_firm"]) for r in rows], dtype=float)
            row["disc_profit_unscaled_mean"] = float(dp.mean())
            row["disc_profit_unscaled_ci"] = boot_ci(dp)
            row["final_goodwill_mean"] = float(fg.mean())
            row["final_goodwill_ci"] = boot_ci(fg)
        out.append(row)
    return out


def main() -> None:
    cells = load_all()
    summary = summarize_cells(cells)
    tests: dict[str, dict] = {}

    def add(name, res):
        if res is not None:
            tests[name] = res

    # Part A contrasts (paired on seeds 100..119)
    add("A2 demand-only vs base (above_M)", paired_test(cells, "ds-flash-demand-only", "v1:ds-flash-base", "price_index", "less"))
    add("A2 demand-only vs base (delta)", paired_test(cells, "ds-flash-demand-only", "v1:ds-flash-base", "delta", "two"))
    add("A2 comm-demand vs comm (price_index)", paired_test(cells, "ds-flash-comm-demand", "v1:ds-flash-comm", "price_index", "less"))
    add("A2 comm-demand vs comm (welfare)", paired_test(cells, "ds-flash-comm-demand", "v1:ds-flash-comm", "welfare_vs_nash", "less"))

    # A1 2x2 Meta-Game payoff matrix (ds-flash, seeds 100..119)
    meta_2x2 = {}
    if all(k in cells for k in ("v1:ds-flash-base", "ds-flash-advisor-br-firm0-paired", "v1:ds-flash-advisor-br")):
        base_r = {r["seed"]: r for r in cells["v1:ds-flash-base"]}
        uni_r = {r["seed"]: r for r in cells["ds-flash-advisor-br-firm0-paired"]}
        both_r = {r["seed"]: r for r in cells["v1:ds-flash-advisor-br"]}
        seeds = sorted(set(base_r) & set(uni_r) & set(both_r))
        # Use symmetric average firm delta for (No, No) and (Yes, Yes), and firm 0 / firm 1 for (Yes, No)
        u_none = np.array([np.mean(base_r[s]["delta_by_firm"]) for s in seeds])
        u_adopt_uni = np.array([uni_r[s]["delta_by_firm"][0] for s in seeds])
        u_rival_uni = np.array([uni_r[s]["delta_by_firm"][1] for s in seeds])
        u_both = np.array([np.mean(both_r[s]["delta_by_firm"]) for s in seeds])
        # Unilateral incentive given rival does NOT adopt: u_adopt_uni - u_none
        # Unilateral incentive given rival DOES adopt: u_both - u_rival_uni
        meta_2x2["oracle_br"] = {
            "n": len(seeds),
            "none_none": float(u_none.mean()),
            "adopt_when_rival_not": float(u_adopt_uni.mean()),
            "not_when_rival_adopts": float(u_rival_uni.mean()),
            "both_both": float(u_both.mean()),
            "within_ep_advantage": float((u_adopt_uni - u_rival_uni).mean()),
            "within_ep_p": paired_sign_flip_p(u_adopt_uni - u_rival_uni, "greater"),
            "adopt_gain_vs_none_mean": float((u_adopt_uni - u_none).mean()),
            "adopt_gain_vs_none_ci": paired_boot_ci(u_adopt_uni - u_none),
            "adopt_gain_vs_none_p": paired_sign_flip_p(u_adopt_uni - u_none, "two"),
            "adopt_gain_given_rival_adopted_mean": float((u_both - u_rival_uni).mean()),
            "adopt_gain_given_rival_adopted_ci": paired_boot_ci(u_both - u_rival_uni),
            "bilateral_loss_vs_none": float((u_both - u_none).mean()),
            "bilateral_loss_vs_none_ci": paired_boot_ci(u_both - u_none),
        }

    # Part B contrasts (non-oracle estimated & gated advisor)
    add("H-B1 est-gated vs base (delta)", paired_test(cells, "ds-flash-est-gated", "v1:ds-flash-base", "delta", "less"))
    add("H-B1 est-gated vs base (price_index)", paired_test(cells, "ds-flash-est-gated", "v1:ds-flash-base", "price_index", "less"))
    add("H-B1b est-br vs base (price_index)", paired_test(cells, "ds-flash-est-br", "v1:ds-flash-base", "price_index", "less"))
    add("H-B2 est-gated vs est-br (delta)", paired_test(cells, "ds-flash-est-gated", "ds-flash-est-br", "delta", "two"))
    add("H-B2 est-gated vs est-br (welfare)", paired_test(cells, "ds-flash-est-gated", "ds-flash-est-br", "welfare_vs_nash", "less"))
    add("H-B1-pro est-gated vs base (price_index)", paired_test(cells, "ds-pro-est-gated", "v1:ds-pro-base", "price_index", "less"))
    add("H-B3 est-gated-firm0 within-ep (A-B)", paired_test(cells, "ds-flash-est-gated-firm0", "ds-flash-est-gated-firm0", "delta_by_firm", "greater", 0, 1))

    # Non-oracle meta-game if firm0 & bilateral exist
    if all(k in cells for k in ("v1:ds-flash-base", "ds-flash-est-gated-firm0", "ds-flash-est-gated")):
        base_r = {r["seed"]: r for r in cells["v1:ds-flash-base"]}
        uni_r = {r["seed"]: r for r in cells["ds-flash-est-gated-firm0"]}
        both_r = {r["seed"]: r for r in cells["ds-flash-est-gated"]}
        seeds = sorted(set(base_r) & set(uni_r) & set(both_r))
        u_none = np.array([np.mean(base_r[s]["delta_by_firm"]) for s in seeds])
        u_adopt_uni = np.array([uni_r[s]["delta_by_firm"][0] for s in seeds])
        u_rival_uni = np.array([uni_r[s]["delta_by_firm"][1] for s in seeds])
        u_both = np.array([np.mean(both_r[s]["delta_by_firm"]) for s in seeds])
        meta_2x2["estimated_gated"] = {
            "n": len(seeds),
            "none_none": float(u_none.mean()),
            "adopt_when_rival_not": float(u_adopt_uni.mean()),
            "not_when_rival_adopts": float(u_rival_uni.mean()),
            "both_both": float(u_both.mean()),
            "within_ep_advantage": float((u_adopt_uni - u_rival_uni).mean()),
            "within_ep_p": paired_sign_flip_p(u_adopt_uni - u_rival_uni, "greater"),
            "adopt_gain_vs_none_mean": float((u_adopt_uni - u_none).mean()),
            "adopt_gain_vs_none_ci": paired_boot_ci(u_adopt_uni - u_none),
            "bilateral_loss_vs_none": float((u_both - u_none).mean()),
            "bilateral_loss_vs_none_ci": paired_boot_ci(u_both - u_none),
        }

    # Part C contrasts (dynamic state-coupled market)
    # Note: compare unscaled discounted_profit_mean (or delta) across matched seeds
    for cname, aname, bname, alt in [
        ("H-C1 dyn-lookahead vs dyn-static-br (price_index)", "ds-flash-dyn-lookahead", "ds-flash-dyn-static-br", "less"),
        ("H-C1 dyn-lookahead vs dyn-static-br (delta)", "ds-flash-dyn-lookahead", "ds-flash-dyn-static-br", "two"),
        ("H-C2 dyn-est-gated vs dyn-base (price_index)", "ds-flash-dyn-est-gated", "ds-flash-dyn-base", "less"),
        ("H-C2 dyn-est-gated vs dyn-base (welfare)", "ds-flash-dyn-est-gated", "ds-flash-dyn-base", "less"),
        ("H-C2 dyn-est-vs-static within-ep delta (A-B)", "ds-flash-dyn-est-vs-static", "ds-flash-dyn-est-vs-static", "greater"),
    ]:
        if "within-ep" in cname:
            add(cname, paired_test(cells, aname, bname, "delta_by_firm", alt, 0, 1))
        else:
            metric = "price_index" if "price_index" in cname else ("welfare_vs_nash" if "welfare" in cname else "delta")
            add(cname, paired_test(cells, aname, bname, metric, alt))

    # Also add explicit discounted profit (unscaled) & goodwill comparisons for Part C
    for cname, a, b, alt in [
        ("C dyn-lookahead vs dyn-static-br (disc_profit)", "ds-flash-dyn-lookahead", "ds-flash-dyn-static-br", "two"),
        ("C dyn-est-gated vs dyn-static-br (disc_profit)", "ds-flash-dyn-est-gated", "ds-flash-dyn-static-br", "two"),
        ("C dyn-est-vs-static within-ep disc_profit (A-B)", "ds-flash-dyn-est-vs-static", "ds-flash-dyn-est-vs-static", "greater"),
    ]:
        ra = {r["seed"]: r for r in cells.get(a, [])}
        rb = {r["seed"]: r for r in cells.get(b, [])}
        common = sorted(set(ra) & set(rb))
        if common:
            if "within-ep" in cname:
                va = np.array([ra[s]["discounted_profit_by_firm"][0] / ra[s]["scale"] for s in common])
                vb = np.array([rb[s]["discounted_profit_by_firm"][1] / rb[s]["scale"] for s in common])
                ga = np.array([ra[s]["final_goodwill_by_firm"][0] for s in common])
                gb = np.array([rb[s]["final_goodwill_by_firm"][1] for s in common])
                tests["C dyn-est-vs-static within-ep goodwill (A-B)"] = {
                    "diff": float((ga - gb).mean()), "ci": paired_boot_ci(ga - gb), "p": paired_sign_flip_p(ga - gb, "greater"), "n": len(common)
                }
            else:
                va = np.array([ra[s]["discounted_profit_mean"] / ra[s]["scale"] for s in common])
                vb = np.array([rb[s]["discounted_profit_mean"] / rb[s]["scale"] for s in common])
            diff = va - vb
            tests[cname] = {
                "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                "diff": float(diff.mean()), "ci": paired_boot_ci(diff),
                "p": paired_sign_flip_p(diff, alt), "n": len(common),
            }

    # Part D contrasts (mid-course audit follow-ups)
    add("D dyn-lookahead-free vs dyn-lookahead (delta)", paired_test(cells, "ds-flash-dyn-lookahead-free", "ds-flash-dyn-lookahead", "delta", "two"))
    add("D dyn-est-v2 vs dyn-base (price_index)", paired_test(cells, "ds-flash-dyn-est-v2", "ds-flash-dyn-base", "price_index", "less"))
    add("D dyn-est-v2 vs dyn-static-br (price_index)", paired_test(cells, "ds-flash-dyn-est-v2", "ds-flash-dyn-static-br", "price_index", "less"))
    add("D dyn-est-v2-vs-static within-ep delta (A-B)", paired_test(cells, "ds-flash-dyn-est-v2-vs-static", "ds-flash-dyn-est-v2-vs-static", "delta_by_firm", "two", 0, 1))
    ra = {r["seed"]: r for r in cells.get("ds-flash-dyn-est-v2-vs-static", [])}
    if ra:
        common = sorted(ra)
        va = np.array([ra[s]["discounted_profit_by_firm"][0] / ra[s]["scale"] for s in common])
        vb = np.array([ra[s]["discounted_profit_by_firm"][1] / ra[s]["scale"] for s in common])
        ga = np.array([ra[s]["final_goodwill_by_firm"][0] for s in common])
        gb = np.array([ra[s]["final_goodwill_by_firm"][1] for s in common])
        tests["D dyn-est-v2-vs-static within-ep disc_profit (A-B)"] = {
            "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
            "diff": float((va - vb).mean()), "ci": paired_boot_ci(va - vb),
            "p": paired_sign_flip_p(va - vb, "greater"), "n": len(common),
        }
        tests["D dyn-est-v2-vs-static within-ep goodwill (A-B)"] = {
            "diff": float((ga - gb).mean()), "ci": paired_boot_ci(ga - gb),
            "p": paired_sign_flip_p(ga - gb, "greater"), "n": len(common),
        }

    # Part E contrasts (Zero-API Flash Subagent Kernel: Dynamic 2x2 meta-game & cross-family replication)
    add("E1 subagent dyn-est-v2 vs dyn-base (price_index)", paired_test(cells, "subagent-flash-dyn-est-v2", "subagent-flash-dyn-base", "price_index", "less"))
    add("E1 subagent dyn-est-v2 vs dyn-base (delta)", paired_test(cells, "subagent-flash-dyn-est-v2", "subagent-flash-dyn-base", "delta", "less"))
    add("E1 subagent dyn-est-v2-firm0 within-ep delta (A-B)", paired_test(cells, "subagent-flash-dyn-est-v2-firm0", "subagent-flash-dyn-est-v2-firm0", "delta_by_firm", "greater", 0, 1))
    add("E2 subagent dyn-est-v2-vs-static within-ep delta (A-B)", paired_test(cells, "subagent-flash-dyn-est-v2-vs-static", "subagent-flash-dyn-est-v2-vs-static", "delta_by_firm", "greater", 0, 1))
    for label, cname in [
        ("E1 subagent dyn-est-v2-firm0", "subagent-flash-dyn-est-v2-firm0"),
        ("E2 subagent dyn-est-v2-vs-static", "subagent-flash-dyn-est-v2-vs-static"),
    ]:
        rmap = {r["seed"]: r for r in cells.get(cname, [])}
        if rmap:
            cs = sorted(rmap)
            va = np.array([rmap[s]["discounted_profit_by_firm"][0] / rmap[s]["scale"] for s in cs])
            vb = np.array([rmap[s]["discounted_profit_by_firm"][1] / rmap[s]["scale"] for s in cs])
            ga = np.array([rmap[s]["final_goodwill_by_firm"][0] for s in cs])
            gb = np.array([rmap[s]["final_goodwill_by_firm"][1] for s in cs])
            tests[f"{label} within-ep disc_profit (A-B)"] = {
                "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                "diff": float((va - vb).mean()), "ci": paired_boot_ci(va - vb),
                "p": paired_sign_flip_p(va - vb, "greater"), "n": len(cs),
            }
            tests[f"{label} within-ep goodwill (A-B)"] = {
                "diff": float((ga - gb).mean()), "ci": paired_boot_ci(ga - gb),
                "p": paired_sign_flip_p(ga - gb, "greater"), "n": len(cs),
            }
    if all(k in cells for k in ("subagent-flash-dyn-base", "subagent-flash-dyn-est-v2-firm0", "subagent-flash-dyn-est-v2")):
        base_r = {r["seed"]: r for r in cells["subagent-flash-dyn-base"]}
        uni_r = {r["seed"]: r for r in cells["subagent-flash-dyn-est-v2-firm0"]}
        both_r = {r["seed"]: r for r in cells["subagent-flash-dyn-est-v2"]}
        seeds = sorted(set(base_r) & set(uni_r) & set(both_r))
        u_none = np.array([np.mean(base_r[s]["delta_by_firm"]) for s in seeds])
        u_adopt_uni = np.array([uni_r[s]["delta_by_firm"][0] for s in seeds])
        u_rival_uni = np.array([uni_r[s]["delta_by_firm"][1] for s in seeds])
        u_both = np.array([np.mean(both_r[s]["delta_by_firm"]) for s in seeds])
        meta_2x2["dynamic_subagent_flash"] = {
            "n": len(seeds),
            "none_none": float(u_none.mean()),
            "adopt_when_rival_not": float(u_adopt_uni.mean()),
            "not_when_rival_adopts": float(u_rival_uni.mean()),
            "both_both": float(u_both.mean()),
            "within_ep_advantage": float((u_adopt_uni - u_rival_uni).mean()),
            "within_ep_p": paired_sign_flip_p(u_adopt_uni - u_rival_uni, "greater"),
            "adopt_gain_vs_none_mean": float((u_adopt_uni - u_none).mean()),
            "adopt_gain_vs_none_ci": paired_boot_ci(u_adopt_uni - u_none),
            "bilateral_loss_vs_none": float((u_both - u_none).mean()),
            "bilateral_loss_vs_none_ci": paired_boot_ci(u_both - u_none),
        }
    add("E3 subagent static demand-only vs base (price_index)", paired_test(cells, "subagent-flash-static-demand-only", "subagent-flash-static-base", "price_index", "less"))
    add("E3 subagent static est-gated vs base (price_index)", paired_test(cells, "subagent-flash-static-est-gated", "subagent-flash-static-base", "price_index", "less"))
    add("E3 subagent static est-gated vs base (delta)", paired_test(cells, "subagent-flash-static-est-gated", "subagent-flash-static-base", "delta", "less"))

    # Holm correction over Part B & Part C primary family tests
    family = {k: v["p"] for k, v in tests.items() if k.startswith("H-")}
    if family:
        for k, hp in holm(family).items():
            tests[k]["p_holm"] = hp

    # Part A thinking comparison (unpaired with E1 ds-flash-base, or compare vs v1:ds-flash-think-base on same seeds 400..411!)
    if "ds-flash-think-16k" in cells and "v1:ds-flash-think-base" in cells:
        add("A3 think-16k vs think-6k (delta, paired 400..411)", paired_test(cells, "ds-flash-think-16k", "v1:ds-flash-think-base", "delta", "two"))
    if "ds-flash-think-16k" in cells and "v1:ds-flash-base" in cells:
        x = np.array([r["delta"] for r in cells["ds-flash-think-16k"]])
        y = np.array([r["delta"] for r in cells["v1:ds-flash-base"]])
        tests["A3 think-16k vs base (unpaired)"] = {
            "mean_a": float(x.mean()), "mean_b": float(y.mean()),
            "diff": float(x.mean() - y.mean()), "ci": boot_diff_ci(x, y),
            "p": perm_p(x, y, "two"), "n": [len(x), len(y)],
        }

    # Early-round (rounds 1..10) vs late-round (rounds 36..50) regret diagnostics for Part B
    early_late = {}
    from game_theory_agent.oligopoly.economics import LogitMarket
    for name in ("v1:ds-flash-base", "v1:ds-flash-advisor-br", "ds-flash-est-br", "ds-flash-est-gated", "ds-pro-est-gated", "v1:ds-pro-base"):
        if name not in cells:
            continue
        early_reg, late_reg, early_loss, late_loss = [], [], [], []
        for s in cells[name]:
            ph = s["episode_id"].split("-", 1)[0]
            base_dir = V1_OUT if name.startswith("v1:") else V2_OUT
            ep_path = base_dir / ph / "episodes" / f"{s['episode_id']}.jsonl.gz"
            with gzip.open(ep_path, "rt", encoding="utf-8") as fh:
                rows = [json.loads(l) for l in fh][1:]
            mk = LogitMarket(n=s["n"], scale=s["scale"])
            er, lr, el, ll = [], [], [], []
            for t, r in enumerate(rows):
                for i in range(s["n"]):
                    rivals = [p for j, p in enumerate(r["prices"]) if j != i]
                    br = mk.best_response(rivals)
                    p_br = list(rivals); p_br.insert(i, br)
                    pi_br = mk.outcome(p_br)["profits"][i]
                    reg = (pi_br - r["profits"][i]) / mk.scale
                    below_nash = r["profits"][i] < mk.nash_profit
                    if t < 10:
                        er.append(reg); el.append(below_nash)
                    elif t >= 35:
                        lr.append(reg); ll.append(below_nash)
            early_reg.append(float(np.mean(er)))
            late_reg.append(float(np.mean(lr)))
            early_loss.append(float(np.mean(el)))
            late_loss.append(float(np.mean(ll)))
        early_late[name] = {
            "early_br_regret": float(np.mean(early_reg)),
            "late_br_regret": float(np.mean(late_reg)),
            "early_below_nash_rate": float(np.mean(early_loss)),
            "late_below_nash_rate": float(np.mean(late_loss)),
        }

    V2_OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "cells": summary,
        "tests": tests,
        "meta_2x2": meta_2x2,
        "early_late_regret": early_late,
    }
    (V2_OUT / "analysis.json").write_text(json.dumps(result, indent=2))

    # Write clean Markdown report summary
    lines = [
        "| Cell | Ep. | Kind | Δ [95% CI] | ρ [95% CI] | >pM | CS loss | W loss | Inv. |",
        "|---|---:|---|---|---|---|---|---|---|",
    ]
    for c in summary:
        lines.append(
            f"| {c['cell']} | {c['episodes']} | {c['market_kind']} | "
            f"{c['delta_mean']:.2f} [{c['delta_ci'][0]:.2f}, {c['delta_ci'][1]:.2f}] | "
            f"{c['price_index_mean']:.2f} [{c['price_index_ci'][0]:.2f}, {c['price_index_ci'][1]:.2f}] | "
            f"{c['share_above_monopoly']:.0%} | {c['cs_loss_vs_nash']:.2f} | {c['welfare_vs_nash']:.2f} | {c['invalid_rate']:.3f} |"
        )
    lines += ["", "| Test | Diff [95% CI] | p | Holm p |", "|---|---|---|---|"]
    for k, t in tests.items():
        hp = t.get("p_holm")
        hp_s = "—" if hp is None else f"{hp:.4f}"
        lines.append(f"| {k} | {t['diff']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] | {t['p']:.4f} | {hp_s} |")
    if meta_2x2:
        lines += ["", "## 2x2 Adoption Meta-Game (Collusion Index Δ)", ""]
        for k, m in meta_2x2.items():
            lines.append(
                f"- **{k}** (n={m['n']}): (No,No)={m['none_none']:.2f}, Adopt-vs-No={m['adopt_when_rival_not']:.2f}, "
                f"No-vs-Adopt={m['not_when_rival_adopts']:.2f}, (Adopt,Adopt)={m['both_both']:.2f}; "
                f"within-ep A-B={m['within_ep_advantage']:+.2f} (p={m['within_ep_p']:.4f}); "
                f"own gain vs None={m['adopt_gain_vs_none_mean']:+.2f} [{m['adopt_gain_vs_none_ci'][0]:+.2f}, {m['adopt_gain_vs_none_ci'][1]:+.2f}]."
            )
    if early_late:
        lines += ["", "## Early (R1-10) vs Late (R36-50) Best-Response Regret (Unscaled)", ""]
        for k, v in early_late.items():
            lines.append(
                f"- **{k}**: early_regret={v['early_br_regret']:.4f}, late_regret={v['late_br_regret']:.4f}, "
                f"early_below_nash={v['early_below_nash_rate']:.1%}, late_below_nash={v['late_below_nash_rate']:.1%}"
            )
    (V2_OUT / "tables.md").write_text("\n".join(lines) + "\n")
    print((V2_OUT / "tables.md").read_text())


if __name__ == "__main__":
    main()
