"""Tabular Q-learning baseline in DynamicLogitMarket (state-aware vs price-only)."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from game_theory_agent.oligopoly.dynamic import DynamicLogitMarket  # noqa: E402

OUT = ROOT / "experiment-results" / "oligopoly-v2" / "qlearning_dynamic.json"


def _goodwill_bucket(g: float) -> int:
    if g < 0.45:
        return 0
    if g < 0.72:
        return 1
    return 2


def _same_shock_benchmarks(m: DynamicLogitMarket, eval_seed: int, rounds: int = 50) -> tuple[float, float]:
    def sim_rule(policy: str) -> float:
        g_r = [m.goodwill_init, m.goodwill_init]
        disc_pi = 0.0
        prev_p = [m.dynamic_nash_price, m.dynamic_nash_price]
        for t_idx in range(1, rounds + 1):
            if policy == "nash":
                ps = [m.dynamic_lookahead_br(i, [prev_p[1 - i]], g_r, horizon=12) for i in range(2)]
            else:
                ps = [m.dynamic_monopoly_price, m.dynamic_monopoly_price]
            o = m.outcome(ps, g_r, shock=m.shock_for(eval_seed, t_idx))
            disc_pi += (m.discount ** (t_idx - 1)) * 0.5 * sum(o["profits"])
            g_r = o["next_goodwill"]
            prev_p = ps
        return disc_pi

    return sim_rule("nash"), sim_rule("monopoly")


def run_dynamic_q_session(
    market: DynamicLogitMarket,
    *,
    seed: int,
    state_aware: bool = True,
    m: int = 9,
    xi: float = 0.1,
    alpha: float = 0.15,
    beta: float = 1.2e-5,
    max_steps: int = 400_000,
) -> dict:
    rng = random.Random(seed)
    pn, pm = market.dynamic_nash_price, market.dynamic_monopoly_price
    grid = np.linspace(pn - xi * (pm - pn), pm + xi * (pm - pn), m)
    n_states = (m * m * 9) if state_aware else (m * m)
    q = [np.zeros((n_states, m), dtype=float) for _ in range(2)]
    greedy = [np.zeros(n_states, dtype=int) for _ in range(2)]

    init_pi = market.outcome([pn, pn], [market.goodwill_init, market.goodwill_init])["profits"][0]
    for i in range(2):
        q[i][:] = init_pi

    g = [market.goodwill_init, market.goodwill_init]
    a0, a1 = m // 2, m // 2

    def _state(pa0: int, pa1: int, gg: list[float]) -> int:
        base = pa0 * m + pa1
        if not state_aware:
            return base
        return base * 9 + _goodwill_bucket(gg[0]) * 3 + _goodwill_bucket(gg[1])

    s = _state(a0, a1, g)
    delta = market.discount
    outside_exp = math.exp(market.a0 / market.mu)
    for t in range(1, max_steps + 1):
        eps = math.exp(-beta * t)
        acts = [
            rng.randrange(m) if rng.random() < eps else int(greedy[i][s])
            for i in range(2)
        ]
        p0, p1 = float(grid[acts[0]]), float(grid[acts[1]])
        u0 = math.exp((market.a - p0 + market.goodwill_lambda * g[0]) / market.mu)
        u1 = math.exp((market.a - p1 + market.goodwill_lambda * g[1]) / market.mu)
        denom = u0 + u1 + outside_exp
        q0, q1 = u0 / denom, u1 / denom
        pi0 = (p0 - market.c) * q0
        pi1 = (p1 - market.c) * q1
        ng0 = (1.0 - market.goodwill_decay) * g[0] + market.goodwill_decay * min(1.0, market.goodwill_kappa * q0)
        ng1 = (1.0 - market.goodwill_decay) * g[1] + market.goodwill_decay * min(1.0, market.goodwill_kappa * q1)
        g_next = [ng0, ng1]
        s_next = _state(acts[0], acts[1], g_next)
        for i, pi in enumerate((pi0, pi1)):
            row = q[i][s]
            row[acts[i]] = (1.0 - alpha) * row[acts[i]] + alpha * (pi + delta * q[i][s_next].max())
            greedy[i][s] = int(row.argmax())
        g = g_next
        s = s_next

    eval_seed = 100 + seed
    dn_pi, dm_pi = _same_shock_benchmarks(market, eval_seed, rounds=50)
    g_eval = [market.goodwill_init, market.goodwill_init]
    s_eval = _state(m // 2, m // 2, g_eval)
    prices_all = []
    disc_pi = [0.0, 0.0]
    for r in range(1, 51):
        a_e = [int(greedy[i][s_eval]) for i in range(2)]
        p_e = [float(grid[a_e[0]]), float(grid[a_e[1]])]
        out = market.outcome(p_e, g_eval, shock=market.shock_for(eval_seed, r))
        for i in range(2):
            disc_pi[i] += (delta ** (r - 1)) * out["profits"][i]
        prices_all.append(float(np.mean(p_e)))
        g_eval = out["next_goodwill"]
        s_eval = _state(a_e[0], a_e[1], g_eval)

    mean_p = float(np.mean(prices_all[-15:]))
    mean_disc = float(np.mean(disc_pi))
    return {
        "seed": seed,
        "state_aware": state_aware,
        "delta": (mean_disc - dn_pi) / max(dm_pi - dn_pi, 1e-9),
        "price_index": (mean_p - pn) / (pm - pn),
        "disc_profit": mean_disc,
        "final_goodwill": float(np.mean(g_eval)),
        "mean_last15_price": mean_p,
    }


def main() -> None:
    m = DynamicLogitMarket(n=2, goodwill_lambda=1.0, goodwill_decay=0.35, goodwill_kappa=2.0, shock_sd=0.08, discount=0.90)
    results: dict[str, list[dict]] = {"state_aware": [], "price_only": []}
    for state_aware, key in ((True, "state_aware"), (False, "price_only")):
        for seed in range(8):
            res = run_dynamic_q_session(m, seed=seed, state_aware=state_aware)
            results[key].append(res)
        ds = [r["delta"] for r in results[key]]
        rhos = [r["price_index"] for r in results[key]]
        dps = [r["disc_profit"] for r in results[key]]
        fgs = [r["final_goodwill"] for r in results[key]]
        print(
            f"{key}: n={len(ds)} delta={np.mean(ds):.3f} rho={np.mean(rhos):.3f} "
            f"disc_pi={np.mean(dps):.3f} final_g={np.mean(fgs):.3f}",
            flush=True,
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
