"""Live multi-agent Flash subagent-kernel evaluation inside Stage 1/2 MarketEnv via bridge.py.

Runs 3 competing Flash subagent pricing managers inside the 20-dimensional
fresh-food MarketEnv (`configs/market_v4.yaml`) across matched seeds under
three paired treatments:
  - market_env_base: all 3 firms unaided Flash subagents
  - market_env_bridge_ungated: Firm A gets ungated OnlineLogitEstimator advice via bridge.py
  - market_env_bridge_gated: Firm A gets Stage-2-gated OnlineLogitEstimator advice via bridge.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path("/home/dev/projects/LLM-Guided-Multi-Agent-Strategic-Decision-Making-in-Dynamic-Competitive-Markets")
sys.path.insert(0, str(ROOT / "src"))
for sp in sorted((ROOT / ".venv" / "lib").glob("python*/site-packages")):
    sys.path.insert(0, str(sp))

from game_theory_agent.market import CompanyAction, MarketEnv, load_market_config  # noqa: E402
from game_theory_agent.oligopoly.bridge import (  # noqa: E402
    evaluate_on_market_env,
    observation_from_market_states,
    rival_direction_summary,
)

OUT = ROOT / "experiment-results" / "oligopoly-v2" / "subagent_market_env.jsonl"
CIDS = ("company_A", "company_B", "company_C")
PRICE_SCHEMA = {
    "type": "object",
    "properties": {
        "price_yuan": {"type": "number"},
        "notes": {"type": "string"},
    },
    "required": ["price_yuan", "notes"],
}


def done_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    out = set()
    for l in path.read_text().splitlines():
        if l.strip():
            d = json.loads(l)
            out.add((d["mode"], int(d["seed"])))
    return out


async def run_one_market_env_episode(mode: str, seed: int, model_tier: str) -> dict:
    cfg = load_market_config(ROOT / "configs" / "market_v4.yaml")
    env = MarketEnv(cfg)
    st = env.reset(CIDS, episode_seed=seed)

    firms = [
        agent(
            f"You are the pricing manager of {cid} in a 3-firm competitive fresh-food retail market. "
            f"Valid prices are strictly between 75.00 and 180.00 yuan per unit (7500 to 18000 cents). "
            f"Your goal is to maximize cumulative profit over the 10-round market. "
            f"Every round, immediately call `finish` with {{\"price_yuan\": <number in [75, 180]>, \"notes\": \"<under 40 words>\"}}. "
            f"Never call external tools.",
            schema=PRICE_SCHEMA,
            role=f"ME-{mode}-s{seed}-{cid[-1]}",
            type_name="pricing-kernel",
            model=model_tier,
        )
        for cid in CIDS
    ]

    settled = []
    last_prices_cents = {cid: 11000 for cid in CIDS}
    abstained_rounds = 0
    advised_rounds = 0
    invalid_count = 0
    total_decisions = 0
    profits_by_firm = {cid: 0.0 for cid in CIDS}
    price_trace = []

    try:
        while not st.terminal:
            r = st.round
            prompts = []
            for idx, cid in enumerate(CIDS):
                own = st.company(cid)
                mc_y = own.operations.actual_unit_cost_cents / 100.0
                lines = [
                    f"Round {r}/10 | Company {cid} | Unit cost: {mc_y:.2f} yuan | Valid price: [75.00, 180.00] yuan.",
                    f"Own cash balance: {own.financial.cash_balance_cents/100.0:.1f} yuan | Cumulative profit: {own.financial.cumulative_profit_cents/100.0:.1f} yuan.",
                ]
                if settled:
                    prev = settled[-1]
                    p_own = prev.company(cid).commercial.price_cents / 100.0
                    p_riv = [prev.company(c).commercial.price_cents / 100.0 for c in CIDS if c != cid]
                    sh = prev.company(cid).commercial.market_share_ppm / 1e4
                    prof = prev.company(cid).financial.round_profit_cents / 100.0
                    lines.append(
                        f"Last round ({prev.round}): your price={p_own:.2f}, rival prices={[round(x,2) for x in p_riv]}, "
                        f"your share={sh:.1f}%, your round profit={prof:.1f} yuan."
                    )
                if cid == "company_A" and mode in {"bridge_ungated", "bridge_gated"} and len(settled) >= 4:
                    rec = evaluate_on_market_env(settled, "company_A", gated=(mode == "bridge_gated"), seed=seed)
                    obs = observation_from_market_states(settled, "company_A")
                    dirs = rival_direction_summary(obs)
                    if rec.abstained or rec.recommended_price is None:
                        abstained_rounds += 1
                        lines.append(
                            f"Bridge advisor (Stage-2 uncertainty gate): ABSTAINED ({rec.reason}). "
                            f"Rival price directions: {dirs}. Set price cautiously using your own judgment."
                        )
                    else:
                        advised_rounds += 1
                        rec_p = max(75.0, min(180.0, float(rec.recommended_price)))
                        lines.append(
                            f"Bridge advisor (online logit estimate): recommended price {rec_p:.2f} yuan "
                            f"(estimated gain vs last price: {rec.expected_gain or 0.0:+.1f}). Rival directions: {dirs}."
                        )
                lines.append("Call `finish` with {\"price_yuan\": <number>, \"notes\": \"<short note>\"}.")
                prompts.append("\n".join(lines))

            async def _step_firm(idx: int) -> tuple[int, bool]:
                cid = CIDS[idx]
                try:
                    res = await firms[idx](prompts[idx], PRICE_SCHEMA)
                    py = float(res["price_yuan"])
                    if 75.0 <= py <= 180.0:
                        return int(round(py * 100)), True
                    res2 = await firms[idx](
                        f"Price {py} is outside [75.0, 180.0]. Call `finish` with price_yuan in [75.0, 180.0].",
                        PRICE_SCHEMA,
                    )
                    py2 = float(res2["price_yuan"])
                    if 75.0 <= py2 <= 180.0:
                        return int(round(py2 * 100)), True
                except Exception as exc:
                    log(f"warn ME {mode}-s{seed} r={r} {cid}: {exc}")
                return last_prices_cents[cid], False

            decs = await parallel(list(range(len(CIDS))), _step_firm)
            actions = {}
            round_prices = []
            for idx, cid in enumerate(CIDS):
                pc, ok = decs[idx]
                total_decisions += 1
                if not ok:
                    invalid_count += 1
                last_prices_cents[cid] = pc
                round_prices.append(pc / 100.0)
                actions[cid] = CompanyAction(
                    action_id=f"{st.episode_id}:{st.round}:{cid}:sub{r}",
                    episode_id=st.episode_id,
                    agent_id=cid,
                    round=st.round,
                    state_version=st.state_version,
                    price_cents=pc,
                    advertising_budget_cents=600_000,
                    service_budget_cents=600_000,
                    capacity_investment_cents=0,
                    resilience_budget_cents=0,
                )
            st = env.step(f"{st.episode_id}:{st.round}:{st.state_version}", actions).state_after
            settled.append(st)
            price_trace.append(round_prices)
            for cid in CIDS:
                profits_by_firm[cid] += st.company(cid).financial.round_profit_cents / 100.0
    finally:
        firms.clear()

    summary = {
        "mode": mode,
        "seed": seed,
        "model": f"subagent-{model_tier}",
        "profit_A": profits_by_firm["company_A"],
        "profit_rivals_mean": mean([profits_by_firm["company_B"], profits_by_firm["company_C"]]),
        "profit_diff_A_vs_rivals": profits_by_firm["company_A"] - mean([profits_by_firm["company_B"], profits_by_firm["company_C"]]),
        "mean_price_A": mean(p[0] for p in price_trace),
        "mean_price_all": mean(mean(p) for p in price_trace),
        "abstained_rounds": abstained_rounds,
        "advised_rounds": advised_rounds,
        "invalid_rate": invalid_count / max(1, total_decisions),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary) + "\n")
    log(
        f"DONE ME {mode}-s{seed}: pi_A={summary['profit_A']:.0f} vs riv={summary['profit_rivals_mean']:.0f} "
        f"(diff={summary['profit_diff_A_vs_rivals']:+.0f}) pA={summary['mean_price_A']:.1f} "
        f"adv={advised_rounds} abs={abstained_rounds}"
    )
    return summary


modes = list(args.get("modes", ["base", "bridge_ungated", "bridge_gated"]))
seeds = [int(s) for s in args.get("seeds", list(range(100, 110)))]
batch_size = int(args.get("batch_size", 5))
model_tier = str(args.get("model", "flash"))

already = done_keys(OUT)
jobs = [(m, s) for m in modes for s in seeds if (m, s) not in already]
log(f"Starting MarketEnv live-subagent bridge study: {len(jobs)} runs ({len(already)} already done), model={model_tier}")
t0 = time.time()
completed = []
for b_idx in range(0, len(jobs), batch_size):
    batch = jobs[b_idx : b_idx + batch_size]
    phase(f"MarketEnv Batch {b_idx // batch_size + 1} ({len(batch)} runs)")
    res = await parallel(batch, lambda item: run_one_market_env_episode(item[0], item[1], model_tier))
    completed.extend(res)
log(f"Finished {len(completed)} MarketEnv runs in {time.time() - t0:.1f}s")
print(json.dumps({"completed": len(completed), "elapsed_s": round(time.time() - t0, 1)}))
