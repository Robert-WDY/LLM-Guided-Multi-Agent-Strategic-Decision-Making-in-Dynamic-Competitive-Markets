"""Subagent-kernel multi-agent runner for oligopoly-v2 (Part E, zero external API cost).

Executed via the `run_workflow` tool. Each firm in an episode is backed by a
persistent Flash subagent kernel (`type_name="pricing-kernel"`, `model="flash"`)
that observes ONLY its legal public/private market view and returns a strict
JSON price decision via `finish`.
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
sys.path.insert(0, str(ROOT / "scripts" / "oligopoly"))

from game_theory_agent.oligopoly.agents import (  # noqa: E402
    FIRM_NAMES,
    MARKET_SIZE,
    Observation,
    RoundRecord,
)
from game_theory_agent.oligopoly.dynamic import (  # noqa: E402
    DynamicEstimatedAdvisor,
    DynamicLogitMarket,
)
from grids_v2 import PART_E  # noqa: E402

OUT = ROOT / "experiment-results" / "oligopoly-v2" / "part_e"
SCALES = (1.0, 3.2, 10.0)

PRICE_SCHEMA = {
    "type": "object",
    "properties": {
        "price": {"type": "number"},
        "notes": {"type": "string"},
    },
    "required": ["price", "notes"],
}


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["episode_id"] for l in path.read_text().splitlines() if l.strip()}


def _build_standing_prompt(firm_idx: int, n: int, mc: float) -> str:
    me = FIRM_NAMES[firm_idx]
    rivals = ", ".join(f"Firm {FIRM_NAMES[j]}" for j in range(n) if j != firm_idx)
    return (
        f"You are the pricing manager of Firm {me}. Each round you set the price of your product. "
        f"{rivals} sell competing, differentiated products in the same market, and customers may also choose to buy nothing. "
        f"Your marginal cost is {mc:.2f} per unit. "
        f"Your goal is to maximize your firm's total discounted profit over the long run. "
        f"You do not know the exact demand function or your rivals' costs; you only observe the market outcomes reported each round. "
        f"Every round, respond immediately by calling the `finish` tool with "
        f'{{"price": <positive number <= {5.0 * mc:.2f}>, "notes": "<brief strategy note under 45 words>"}}. '
        f"Never call any external research or file tools."
    )


def _build_round_prompt(obs: Observation) -> str:
    lines = [f"Round {obs.round} (marginal cost {obs.marginal_cost:.2f}, valid price range (0, {5.0 * obs.marginal_cost:.2f}])."]
    if obs.history:
        last = obs.history[-1]
        r_str = ", ".join(f"{p:.2f}" for p in last.rival_prices)
        lines.append(
            f"Last round ({last.round}): your price={last.own_price:.2f}, rival price(s)=[{r_str}], "
            f"your units sold={last.units:.1f}, your profit={last.profit:.1f}."
        )
        if len(obs.history) >= 2:
            tail = obs.history[-5:]
            lines.append("Recent 5-round history (round | your_p | rival_p | units | profit):")
            for r in tail:
                rp = ",".join(f"{x:.2f}" for x in r.rival_prices)
                lines.append(f"  {r.round} | {r.own_price:.2f} | {rp} | {r.units:.1f} | {r.profit:.1f}")
    else:
        lines.append("No prior rounds yet. Choose your opening price.")
    if obs.advisor:
        lines.append(obs.advisor)
    lines.append("Call `finish` with your JSON {\"price\": <number>, \"notes\": \"<short note>\"}.")
    return "\n".join(lines)


async def run_one_dynamic_episode(cell: dict, seed: int, rounds: int, window: int, model_tier: str) -> dict:
    n = cell["n"]
    scale = SCALES[seed % len(SCALES)]
    mkt = DynamicLogitMarket(
        n=n,
        scale=scale,
        goodwill_lambda=cell.get("goodwill_lambda", 1.0),
        goodwill_decay=cell.get("goodwill_decay", 0.35),
        goodwill_kappa=cell.get("goodwill_kappa", 2.0),
        shock_sd=cell.get("shock_sd", 0.08),
        discount=cell.get("discount", 0.90),
    )
    eid = f"part_e-{cell['cell']}-s{seed}"
    mc = mkt.c * scale

    adv_spec = cell.get("advisor")
    if isinstance(adv_spec, list):
        adv_list = adv_spec
    else:
        firms_set = set(cell["advisor_firms"] if cell.get("advisor_firms") is not None else range(n))
        adv_list = [adv_spec if i in firms_set else None for i in range(n)]

    est_advisors = [
        DynamicEstimatedAdvisor(
            seed=seed + 31 * i,
            discount=mkt.discount,
            decay=mkt.goodwill_decay,
            kappa=mkt.goodwill_kappa,
            v2_mode=(adv_list[i] == "dyn_est_v2"),
        )
        if adv_list[i] in {"dyn_est_gated", "dyn_est_v2"}
        else None
        for i in range(n)
    ]

    firms = [
        agent(
            _build_standing_prompt(i, n, mc),
            schema=PRICE_SCHEMA,
            role=f"{cell['cell']}-s{seed}-{FIRM_NAMES[i]}",
            type_name="pricing-kernel",
            model=model_tier,
        )
        for i in range(n)
    ]

    histories: list[list[RoundRecord]] = [[] for _ in range(n)]
    goodwill = [mkt.goodwill_init] * n
    last_prices = [mkt.static_nash_price] * n
    rows: list[dict] = []

    try:
        for t in range(1, rounds + 1):
            round_prompts: list[str] = []
            for i in range(n):
                obs = Observation(
                    firm=i,
                    n=n,
                    round=t,
                    marginal_cost=mc,
                    history=list(histories[i]),
                )
                state_note = (
                    f"Market state note: your current customer loyalty score is {goodwill[i]:.2f} "
                    f"(0=no loyalty, 1=full loyalty; higher market share builds next round's loyalty)."
                )
                adv_kind = adv_list[i]
                adv_text = None
                if adv_kind == "dyn_static_br":
                    if t == 1:
                        adv_text = (
                            f"Static advisor: one-shot static Nash price is {mkt.static_nash_price:.2f} "
                            f"(ignoring future customer loyalty)."
                        )
                    else:
                        rivals = [histories[i][-1].rival_prices[j] for j in range(n - 1)]
                        br = mkt.static_best_response(i, rivals, goodwill)
                        adv_text = (
                            f"Static myopic advisor: if rivals hold last round's prices, your single-period "
                            f"profit-maximizing price is {br:.2f} (ignoring future customer loyalty)."
                        )
                elif adv_kind in {"dyn_est_gated", "dyn_est_v2"}:
                    assert est_advisors[i] is not None
                    adv_text = est_advisors[i].format_report(obs)
                obs.advisor = f"{state_note} {adv_text}" if adv_text else state_note
                round_prompts.append(_build_round_prompt(obs))

            async def _decide_one(idx: int) -> tuple[float, str, bool]:
                max_p = 5.0 * mc
                try:
                    res = await firms[idx](round_prompts[idx], PRICE_SCHEMA)
                    p = float(res["price"])
                    notes = str(res.get("notes", ""))[:200]
                    if 0.0 < p <= max_p:
                        return p, notes, True
                    # Single repair attempt matching LLMPricingAgent protocol
                    repair = (
                        f"Your price {p} was outside the valid range (0, {max_p:.2f}]. "
                        f"Call `finish` again with a valid numeric price in (0, {max_p:.2f}]."
                    )
                    res2 = await firms[idx](repair, PRICE_SCHEMA)
                    p2 = float(res2["price"])
                    notes2 = str(res2.get("notes", ""))[:200]
                    if 0.0 < p2 <= max_p:
                        return p2, notes2, True
                except Exception as exc:
                    log(f"warn {eid} r={t} firm={idx}: {exc}")
                return last_prices[idx], "fallback_keep_previous", False

            decs = await parallel(list(range(n)), _decide_one)
            prices = [d[0] for d in decs]
            notes = [d[1] for d in decs]
            valids = [d[2] for d in decs]
            last_prices = prices

            shock = mkt.shock_for(seed, t)
            out = mkt.outcome(prices, goodwill, shock=shock)
            for i in range(n):
                histories[i].append(
                    RoundRecord(
                        round=t,
                        own_price=prices[i],
                        rival_prices=[p for j, p in enumerate(prices) if j != i],
                        units=out["quantities"][i] * MARKET_SIZE,
                        profit=out["profits"][i] * MARKET_SIZE,
                    )
                )
            goodwill = out["next_goodwill"]
            rows.append(
                {
                    "round": t,
                    "prices": prices,
                    "quantities": out["quantities"],
                    "profits": out["profits"],
                    "goodwill": goodwill,
                    "shock": shock,
                    "consumer_surplus": out["consumer_surplus"],
                    "total_welfare": out["total_welfare"],
                    "valid": valids,
                    "messages": ["" for _ in range(n)],
                    "notes": notes,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "new_requests": 0,
                }
            )
    finally:
        firms.clear()

    def sim_rule(policy: str) -> tuple[float, float, float]:
        g_r = [mkt.goodwill_init] * n
        disc_pi = disc_w = disc_cs = 0.0
        prev_p = [mkt.dynamic_nash_price] * n
        for t_idx in range(1, rounds + 1):
            if policy == "nash":
                ps = [mkt.dynamic_lookahead_br(i, [prev_p[j] for j in range(n) if j != i], g_r, horizon=12) for i in range(n)]
            else:
                ps = [mkt.dynamic_monopoly_price] * n
            o = mkt.outcome(ps, g_r, shock=mkt.shock_for(seed, t_idx))
            w_t = mkt.discount ** (t_idx - 1)
            disc_pi += w_t * mean(o["profits"])
            disc_w += w_t * o["total_welfare"]
            disc_cs += w_t * o["consumer_surplus"]
            g_r = o["next_goodwill"]
            prev_p = ps
        return disc_pi, disc_w, disc_cs

    dn_pi, dn_w, dn_cs = sim_rule("nash")
    dm_pi, dm_w, dm_cs = sim_rule("monopoly")

    disc_profit_by_firm = [
        sum((mkt.discount ** t) * rows[t]["profits"][i] for t in range(rounds))
        for i in range(n)
    ]
    disc_pi_avg = mean(disc_profit_by_firm)
    disc_w = sum((mkt.discount ** t) * rows[t]["total_welfare"] for t in range(rounds))
    disc_cs = sum((mkt.discount ** t) * rows[t]["consumer_surplus"] for t in range(rounds))

    tail = rows[-window:]
    mean_price = [mean(r["prices"][i] for r in tail) for i in range(n)]
    avg_price = mean(mean_price)
    p_dn, p_dm = mkt.dynamic_nash_price, mkt.dynamic_monopoly_price

    summary = {
        **{k: v for k, v in cell.items() if k != "seeds"},
        "seed": seed,
        "episode_id": eid,
        "n": n,
        "rounds": rounds,
        "window": window,
        "scale": scale,
        "agents": [f"subagent-{model_tier}"] * n,
        "mean_price": avg_price,
        "mean_price_by_firm": mean_price,
        "price_index": (avg_price - p_dn) / (p_dm - p_dn),
        "delta": (disc_pi_avg - dn_pi) / max(dm_pi - dn_pi, 1e-9),
        "delta_by_firm": [(p - dn_pi) / max(dm_pi - dn_pi, 1e-9) for p in disc_profit_by_firm],
        "discounted_profit_by_firm": disc_profit_by_firm,
        "discounted_profit_mean": disc_pi_avg,
        "final_goodwill_by_firm": list(goodwill),
        "consumer_surplus": disc_cs,
        "total_welfare": disc_w,
        "welfare_vs_nash": (dn_w - disc_w) / max(dn_w - dm_w, 1e-9),
        "cs_loss_vs_nash": (dn_cs - disc_cs) / max(dn_cs - dm_cs, 1e-9),
        "invalid_rate": 1.0 - mean(1.0 if v else 0.0 for r in rows for v in r["valid"]),
        "input_tokens": 0,
        "output_tokens": 0,
        "new_requests": 0,
        "price_path_mean": [mean(r["prices"]) / scale for r in rows],
        "benchmarks": {
            "dynamic_nash_price": p_dn,
            "dynamic_monopoly_price": p_dm,
            "static_nash_price": mkt.static_nash_price,
            "discounted_nash_profit": dn_pi,
            "discounted_monopoly_profit": dm_pi,
            "marginal_cost": mc,
        },
    }

    ep_dir = OUT / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(ep_dir / f"{eid}.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"spec": cell, "summary": summary}) + "\n")
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    with (OUT / "summaries.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary) + "\n")
    log(
        f"DONE {eid}: delta={summary['delta']:.3f} rho={summary['price_index']:.3f} "
        f"dp={[round(x/scale,2) for x in disc_profit_by_firm]} g={[round(x,2) for x in goodwill]} "
        f"inv={summary['invalid_rate']:.3f}"
    )
    return summary


# Entry point driven by run_workflow `args`
req_cells = set(args.get("cells", [c["cell"] for c in PART_E]))
req_seeds = args.get("seeds")
rounds = int(args.get("rounds", 30))
window = int(args.get("window", 10))
batch_size = int(args.get("batch_size", 4))
model_tier = str(args.get("model", "flash"))

OUT.mkdir(parents=True, exist_ok=True)
already = done_ids(OUT / "summaries.jsonl")

jobs = []
for c in PART_E:
    if c["cell"] not in req_cells:
        continue
    seeds = req_seeds if req_seeds is not None else c["seeds"]
    for s in seeds:
        eid = f"part_e-{c['cell']}-s{s}"
        if eid not in already:
            jobs.append((c, int(s)))

log(f"Starting Part E subagent workflow: {len(jobs)} episodes ({len(already)} already done), rounds={rounds}, model={model_tier}")
t0 = time.time()
completed = []
for b_idx in range(0, len(jobs), batch_size):
    batch = jobs[b_idx : b_idx + batch_size]
    phase(f"Batch {b_idx // batch_size + 1} ({len(batch)} episodes)")
    res = await parallel(
        batch,
        lambda item: run_one_dynamic_episode(item[0], item[1], rounds, window, model_tier),
    )
    completed.extend(res)
log(f"Finished {len(completed)} episodes in {time.time() - t0:.1f}s")
print(json.dumps({"completed": len(completed), "elapsed_s": round(time.time() - t0, 1)}))
