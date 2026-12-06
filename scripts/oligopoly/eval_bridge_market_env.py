"""Cross-stage bridge validation: run OnlineLogitEstimator + Stage-2 gating inside MarketEnv."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from game_theory_agent.market import CompanyAction, MarketEnv, load_market_config  # noqa: E402
from game_theory_agent.oligopoly.bridge import evaluate_on_market_env  # noqa: E402

OUT = ROOT / "experiment-results" / "oligopoly-v2" / "bridge_market_env.json"


def clopper_pearson_upper(losses: int, n: int, alpha: float = 0.0125) -> float:
    if n == 0:
        return 1.0
    if losses == n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, losses + 1, n - losses))


def _make_joint_actions(state, *, nonce: str, price_overrides: dict[str, int]):
    out = {}
    for cid in state.company_ids:
        out[cid] = CompanyAction(
            action_id=f"{state.episode_id}:{state.round}:{cid}:{nonce}",
            episode_id=state.episode_id,
            agent_id=cid,
            round=state.round,
            state_version=state.state_version,
            price_cents=int(price_overrides[cid]),
            advertising_budget_cents=600_000,
            service_budget_cents=600_000,
            capacity_investment_cents=0,
            resilience_budget_cents=0,
        )
    return out


def run_arm(cfg, *, seeds: list[int], mode: str) -> dict:
    assert mode in {"baseline", "est_ungated", "est_gated"}
    profits_total = []
    executed_deltas = []
    abstained_count = 0
    total_opportunities = 0

    for seed in seeds:
        env = MarketEnv(cfg)
        st = env.reset(("company_A", "company_B", "company_C"), episode_seed=seed)
        settled = []
        cum_profit_a = 0.0
        r = 0
        while not st.terminal:
            r += 1
            rng = np.random.default_rng(seed * 100 + r)
            base_p_a = int(round(10500 + 800 * ((-1) ** r) + rng.normal(0, 250)))
            p_b = int(round(10800 + rng.normal(0, 300)))
            p_c = int(round(10400 + rng.normal(0, 300)))

            # Baseline trajectory step to compare counterfactual single-step action safety when applicable
            act_p_a = base_p_a
            executed = False
            if mode != "baseline" and len(settled) >= 4:
                total_opportunities += 1
                rec = evaluate_on_market_env(
                    settled,
                    "company_A",
                    gated=(mode == "est_gated"),
                    seed=seed,
                )
                if rec.abstained or rec.recommended_price is None:
                    abstained_count += 1
                else:
                    cand = int(round(rec.recommended_price * 100.0))
                    # Respect MarketEnv validated commercial price envelope [7500, 18000]
                    act_p_a = max(7500, min(18000, cand))
                    executed = True

            if executed:
                # Paired single-round counterfactual on exact frozen state st
                env_base = MarketEnv(cfg)
                env_base.load_state(st)
                st_base = env_base.step(
                    f"{st.episode_id}:{st.round}:{st.state_version}",
                    _make_joint_actions(st, nonce=f"cf{r}", price_overrides={"company_A": base_p_a, "company_B": p_b, "company_C": p_c}),
                ).state_after
                st_adv = env.step(
                    f"{st.episode_id}:{st.round}:{st.state_version}",
                    _make_joint_actions(st, nonce=f"adv{r}", price_overrides={"company_A": act_p_a, "company_B": p_b, "company_C": p_c}),
                ).state_after
                diff = (
                    st_adv.company("company_A").financial.round_profit_cents
                    - st_base.company("company_A").financial.round_profit_cents
                ) / 100.0
                executed_deltas.append(diff)
                st = st_adv
            else:
                st = env.step(
                    f"{st.episode_id}:{st.round}:{st.state_version}",
                    _make_joint_actions(st, nonce=f"s{r}", price_overrides={"company_A": act_p_a, "company_B": p_b, "company_C": p_c}),
                ).state_after
            settled.append(st)
            cum_profit_a += st.company("company_A").financial.round_profit_cents / 100.0
        profits_total.append(cum_profit_a)

    n_exec = len(executed_deltas)
    losses = sum(1 for d in executed_deltas if d < 0)
    return {
        "mode": mode,
        "seeds": len(seeds),
        "mean_episode_profit": float(np.mean(profits_total)),
        "opportunities": total_opportunities,
        "executed": n_exec,
        "abstained": abstained_count,
        "coverage": (n_exec / total_opportunities) if total_opportunities else 0.0,
        "losses": losses,
        "loss_rate": (losses / n_exec) if n_exec else 0.0,
        "cp_9875_upper": clopper_pearson_upper(losses, n_exec),
        "mean_executed_gain": float(np.mean(executed_deltas)) if n_exec else 0.0,
    }


def main() -> None:
    cfg = load_market_config(ROOT / "configs" / "market_v4.yaml")
    seeds = list(range(100, 150))
    res = {mode: run_arm(cfg, seeds=seeds, mode=mode) for mode in ("baseline", "est_ungated", "est_gated")}
    for mode, r in res.items():
        print(
            f"{mode}: profit={r['mean_episode_profit']:.1f} exec={r['executed']}/{r['opportunities']} "
            f"cov={100*r['coverage']:.1f}% losses={r['losses']} ({100*r['loss_rate']:.1f}%) "
            f"CP98.75_ub={100*r['cp_9875_upper']:.1f}% mean_gain={r['mean_executed_gain']:+.1f}",
            flush=True,
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
