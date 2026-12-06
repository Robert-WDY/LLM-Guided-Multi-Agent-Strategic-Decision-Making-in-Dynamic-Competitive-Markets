"""Zero-token parametric phase sweep across DynamicLogitMarket loyalty coupling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from game_theory_agent.oligopoly.advisor import RivalScenario  # noqa: E402
from game_theory_agent.oligopoly.agents import MARKET_SIZE, Observation, RoundRecord  # noqa: E402
from game_theory_agent.oligopoly.dynamic import (  # noqa: E402
    DynamicEstimatedAdvisor,
    DynamicLogitMarket,
)

OUT = ROOT / "experiment-results" / "oligopoly-v2" / "dynamic_phase_sweep.json"


def eval_regime(lam: float, decay: float, seeds: list[int]) -> dict:
    m = DynamicLogitMarket(n=2, goodwill_lambda=lam, goodwill_decay=decay, goodwill_kappa=2.0, shock_sd=0.08, discount=0.90)
    # 1. Lookahead vs Static (head-to-head) and 2. DynEstV2 vs Static (matched start)
    wins_oracle, wins_est = 0, 0
    dp_oracle_diff, dp_est_diff = [], []
    fg_est_diff = []
    for seed in seeds:
        # Oracle lookahead vs StaticMyopic
        g = [m.goodwill_init, m.goodwill_init]
        p0 = p1 = 1.35
        va = vb = 0.0
        for t in range(1, 51):
            pa = m.dynamic_lookahead_br(0, [p1], g, horizon=8)
            pb = m.static_best_response(1, [p0], g) if t > 1 else 1.35
            out = m.outcome([pa, pb], g, shock=m.shock_for(seed, t))
            va += (m.discount ** (t - 1)) * out["profits"][0]
            vb += (m.discount ** (t - 1)) * out["profits"][1]
            g = out["next_goodwill"]
            p0, p1 = pa, pb
        wins_oracle += int(va > vb)
        dp_oracle_diff.append(va - vb)

        # DynEstV2 vs StaticMyopic
        g = [m.goodwill_init, m.goodwill_init]
        adv = DynamicEstimatedAdvisor(seed=seed, v2_mode=True)
        hist0: list[RoundRecord] = []
        p0 = p1 = 1.35
        va = vb = 0.0
        for t in range(1, 51):
            obs0 = Observation(0, 2, t, 1.0, hist0)
            if t <= 4:
                pa = 1.25 + 0.04 * ((-1) ** t)
            else:
                est = adv.estimator.fit(obs0)
                if est and est.identifiable:
                    g_now = adv._estimate_goodwill_state(obs0, est)
                    sc = [RivalScenario((p1,), 1.0)]
                    pa = float(
                        minimize_scalar(
                            lambda p: -adv._rollout_profit(p, sc, g_now, est.a_tilde, est.mu, est.lam, 1.0),
                            bounds=(1.01, 5.0),
                            method="bounded",
                        ).x
                    )
                else:
                    pa = p0
            pb = m.static_best_response(1, [p0], g) if t > 1 else 1.35
            out = m.outcome([pa, pb], g, shock=m.shock_for(seed, t))
            va += (m.discount ** (t - 1)) * out["profits"][0]
            vb += (m.discount ** (t - 1)) * out["profits"][1]
            hist0.append(RoundRecord(t, pa, [pb], out["quantities"][0] * MARKET_SIZE, out["profits"][0] * MARKET_SIZE))
            g = out["next_goodwill"]
            p0, p1 = pa, pb
        wins_est += int(va > vb)
        dp_est_diff.append(va - vb)
        fg_est_diff.append(g[0] - g[1])

    return {
        "lambda": lam,
        "decay": decay,
        "static_nash": float(m.static_nash_price),
        "dynamic_nash": float(m.dynamic_nash_price),
        "oracle_wins": f"{wins_oracle}/{len(seeds)}",
        "oracle_mean_disc_diff": float(np.mean(dp_oracle_diff)),
        "est_v2_wins": f"{wins_est}/{len(seeds)}",
        "est_v2_mean_disc_diff": float(np.mean(dp_est_diff)),
        "est_v2_mean_fg_diff": float(np.mean(fg_est_diff)),
    }


def main() -> None:
    seeds = list(range(100, 106))
    rows = []
    for lam in (0.0, 0.5, 1.0, 1.5):
        for decay in (0.15, 0.35, 0.55):
            r = eval_regime(lam, decay, seeds)
            rows.append(r)
            print(
                f"lam={lam:.1f} decay={decay:.2f} | dynN={r['dynamic_nash']:.2f} vs statN={r['static_nash']:.2f} | "
                f"oracle_win={r['oracle_wins']} ({r['oracle_mean_disc_diff']:+.3f}) | "
                f"estV2_win={r['est_v2_wins']} ({r['est_v2_mean_disc_diff']:+.3f}, dg={r['est_v2_mean_fg_diff']:+.3f})",
                flush=True,
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
