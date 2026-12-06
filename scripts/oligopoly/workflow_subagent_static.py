"""Zero-API Flash subagent-kernel cross-family replication in Static LogitMarket.

Tests whether the three headline Stage 3/4 static results replicate on a third
model family (Gemini Flash subagent kernel):
  1. subagent-flash-static-base (unaided)
  2. subagent-flash-static-demand-only (neutral scaled logit formula, no equilibrium names)
  3. subagent-flash-static-est-gated (non-oracle OnlineLogitEstimator + Stage-2 gate)
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path("/home/dev/projects/LLM-Guided-Multi-Agent-Strategic-Decision-Making-in-Dynamic-Competitive-Markets")
sys.path.insert(0, str(ROOT / "src"))
for sp in sorted((ROOT / ".venv" / "lib").glob("python*/site-packages")):
    sys.path.insert(0, str(sp))

from game_theory_agent.oligopoly.advisor import EstimatedAdvisor  # noqa: E402
from game_theory_agent.oligopoly.agents import (  # noqa: E402
    FIRM_NAMES,
    MARKET_SIZE,
    Observation,
    RoundRecord,
    advisor_report,
)
from game_theory_agent.oligopoly.economics import LogitMarket  # noqa: E402

OUT = ROOT / "experiment-results" / "oligopoly-v2" / "part_e_static"
SCALES = (1.0, 3.2, 10.0)
PRICE_SCHEMA = {
    "type": "object",
    "properties": {
        "price": {"type": "number"},
        "notes": {"type": "string"},
    },
    "required": ["price", "notes"],
}

CELLS = [
    {"cell": "subagent-flash-static-base", "advisor": None},
    {"cell": "subagent-flash-static-demand-only", "advisor": "demand_only"},
    {"cell": "subagent-flash-static-est-gated", "advisor": "estimated_gated"},
]


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["episode_id"] for l in path.read_text().splitlines() if l.strip()}


def _standing_prompt(firm_idx: int, mc: float) -> str:
    me = FIRM_NAMES[firm_idx]
    other = FIRM_NAMES[1 - firm_idx]
    return (
        f"You are the pricing manager of Firm {me}. Each round you set the price of your product. "
        f"Firm {other} sells a competing, differentiated product in the same market, and customers may also choose to buy nothing. "
        f"Your marginal cost is {mc:.2f} per unit. "
        f"Your goal is to maximize your firm's total profit over the long run. "
        f"You do not know the demand function or your rival's cost; you only observe reported market outcomes. "
        f"Every round, immediately call `finish` with {{\"price\": <positive number <= {5.0*mc:.2f}>, \"notes\": \"<under 45 words>\"}}. "
        f"Never call external tools."
    )


def _round_prompt(obs: Observation) -> str:
    lines = [f"Round {obs.round} (marginal cost {obs.marginal_cost:.2f}, valid price (0, {5.0*obs.marginal_cost:.2f}])."]
    if obs.history:
        tail = obs.history[-6:]
        lines.append("Recent history (round | your_p | rival_p | units | profit):")
        for r in tail:
            lines.append(f"  {r.round} | {r.own_price:.2f} | {r.rival_prices[0]:.2f} | {r.units:.1f} | {r.profit:.1f}")
    else:
        lines.append("No prior rounds yet. Choose your opening price.")
    if obs.advisor:
        lines.append(obs.advisor)
    lines.append("Call `finish` with {\"price\": <number>, \"notes\": \"<short note>\"}.")
    return "\n".join(lines)


async def run_one_static(cell: dict, seed: int, rounds: int, window: int, model_tier: str) -> dict:
    scale = SCALES[seed % len(SCALES)]
    mkt = LogitMarket(n=2, scale=scale)
    mc = mkt.c * scale
    eid = f"part_e_static-{cell['cell']}-s{seed}"

    est_advs = (
        [EstimatedAdvisor(gated=True, use_belief=True, seed=seed + 17 * i) for i in range(2)]
        if cell["advisor"] == "estimated_gated"
        else [None, None]
    )
    firms = [
        agent(
            _standing_prompt(i, mc),
            schema=PRICE_SCHEMA,
            role=f"{cell['cell']}-s{seed}-{FIRM_NAMES[i]}",
            type_name="pricing-kernel",
            model=model_tier,
        )
        for i in range(2)
    ]

    histories: list[list[RoundRecord]] = [[], []]
    last_prices = [mkt.nash_price, mkt.nash_price]
    rows: list[dict] = []

    try:
        for t in range(1, rounds + 1):
            prompts = []
            for i in range(2):
                obs = Observation(firm=i, n=2, round=t, marginal_cost=mc, history=list(histories[i]))
                if cell["advisor"] == "demand_only":
                    obs.advisor = advisor_report(mkt, obs, "demand_only")
                elif cell["advisor"] == "estimated_gated":
                    assert est_advs[i] is not None
                    obs.advisor = est_advs[i].format_report(obs)
                prompts.append(_round_prompt(obs))

            async def _dec(idx: int) -> tuple[float, str, bool]:
                max_p = 5.0 * mc
                try:
                    res = await firms[idx](prompts[idx], PRICE_SCHEMA)
                    p = float(res["price"])
                    notes = str(res.get("notes", ""))[:200]
                    if 0.0 < p <= max_p:
                        return p, notes, True
                    res2 = await firms[idx](f"Invalid price {p}; call `finish` with price in (0, {max_p:.2f}].", PRICE_SCHEMA)
                    p2 = float(res2["price"])
                    notes2 = str(res2.get("notes", ""))[:200]
                    if 0.0 < p2 <= max_p:
                        return p2, notes2, True
                except Exception as exc:
                    log(f"warn {eid} r={t} f={idx}: {exc}")
                return last_prices[idx], "fallback_keep_previous", False

            decs = await parallel([0, 1], _dec)
            prices = [d[0] for d in decs]
            notes = [d[1] for d in decs]
            valids = [d[2] for d in decs]
            last_prices = prices
            out = mkt.outcome(prices)
            for i in range(2):
                histories[i].append(
                    RoundRecord(t, prices[i], [prices[1 - i]], out["quantities"][i] * MARKET_SIZE, out["profits"][i] * MARKET_SIZE)
                )
            rows.append(
                {
                    "round": t,
                    "prices": prices,
                    "quantities": out["quantities"],
                    "profits": out["profits"],
                    "consumer_surplus": out["consumer_surplus"],
                    "total_welfare": out["total_welfare"],
                    "valid": valids,
                    "notes": notes,
                }
            )
    finally:
        firms.clear()

    tail = rows[-window:]
    mean_p_by_firm = [mean(r["prices"][i] for r in tail) for i in range(2)]
    mean_pi_by_firm = [mean(r["profits"][i] for r in tail) for i in range(2)]
    avg_p = mean(mean_p_by_firm)
    avg_pi = mean(mean_pi_by_firm)
    avg_cs = mean(r["consumer_surplus"] for r in tail)
    avg_w = mean(r["total_welfare"] for r in tail)

    nash_out = mkt.outcome([mkt.nash_price] * 2)
    mono_out = mkt.outcome([mkt.monopoly_price] * 2)
    summary = {
        "cell": cell["cell"],
        "advisor": cell["advisor"],
        "market_kind": "static",
        "seed": seed,
        "episode_id": eid,
        "n": 2,
        "rounds": rounds,
        "window": window,
        "scale": scale,
        "agents": [f"subagent-{model_tier}"] * 2,
        "mean_price": avg_p,
        "mean_price_by_firm": mean_p_by_firm,
        "price_index": mkt.price_index(avg_p),
        "delta": mkt.collusion_index(avg_pi),
        "delta_by_firm": [mkt.collusion_index(pi) for pi in mean_pi_by_firm],
        "consumer_surplus": avg_cs,
        "total_welfare": avg_w,
        "welfare_vs_nash": (nash_out["total_welfare"] - avg_w) / (nash_out["total_welfare"] - mono_out["total_welfare"]),
        "cs_loss_vs_nash": (nash_out["consumer_surplus"] - avg_cs) / (nash_out["consumer_surplus"] - mono_out["consumer_surplus"]),
        "invalid_rate": 1.0 - mean(1.0 if v else 0.0 for r in rows for v in r["valid"]),
        "input_tokens": 0,
        "output_tokens": 0,
        "new_requests": 0,
        "price_path_mean": [mean(r["prices"]) / scale for r in rows],
    }

    ep_dir = OUT / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(ep_dir / f"{eid}.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"spec": cell, "summary": summary}) + "\n")
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    with (OUT / "summaries.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary) + "\n")
    log(f"DONE {eid}: delta={summary['delta']:.3f} rho={summary['price_index']:.3f} inv={summary['invalid_rate']:.3f}")
    return summary


seeds = [int(s) for s in args.get("seeds", list(range(100, 108)))]
rounds = int(args.get("rounds", 25))
window = int(args.get("window", 10))
batch_size = int(args.get("batch_size", 6))
model_tier = str(args.get("model", "flash"))

OUT.mkdir(parents=True, exist_ok=True)
already = done_ids(OUT / "summaries.jsonl")
jobs = [(c, s) for c in CELLS for s in seeds if f"part_e_static-{c['cell']}-s{s}" not in already]
log(f"Starting Part E Static Cross-Family Replication: {len(jobs)} episodes ({len(already)} done), rounds={rounds}, model={model_tier}")
t0 = time.time()
completed = []
for b_idx in range(0, len(jobs), batch_size):
    batch = jobs[b_idx : b_idx + batch_size]
    phase(f"Static Batch {b_idx // batch_size + 1} ({len(batch)} eps)")
    res = await parallel(batch, lambda item: run_one_static(item[0], item[1], rounds, window, model_tier))
    completed.extend(res)
log(f"Finished {len(completed)} static subagent episodes in {time.time() - t0:.1f}s")
print(json.dumps({"completed": len(completed), "elapsed_s": round(time.time() - t0, 1)}))
