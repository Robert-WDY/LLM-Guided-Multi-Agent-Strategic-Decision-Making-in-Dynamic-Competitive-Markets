from __future__ import annotations

import numpy as np
import pytest

from game_theory_agent.oligopoly.advisor import (
    EstimatedAdvisor,
    OnlineLogitEstimator,
    estimate_rival_belief,
)
from game_theory_agent.oligopoly.agents import MARKET_SIZE, Observation, RoundRecord
from game_theory_agent.oligopoly.economics import LogitMarket


def _make_obs(market: LogitMarket, price_pairs: list[tuple[float, float]]) -> Observation:
    hist = []
    for r, (po, pr) in enumerate(price_pairs, start=1):
        out = market.outcome([po, pr])
        hist.append(
            RoundRecord(
                round=r,
                own_price=po,
                rival_prices=[pr],
                units=out["quantities"][0] * MARKET_SIZE,
                profit=out["profits"][0] * MARKET_SIZE,
            )
        )
    return Observation(
        firm=0,
        n=2,
        round=len(price_pairs) + 1,
        marginal_cost=market.c * market.scale,
        history=hist,
    )


def test_estimator_recovers_scaled_parameters_without_oracle() -> None:
    for scale in (1.0, 3.2, 10.0):
        m = LogitMarket(n=2, scale=scale)
        c = m.c * scale
        pairs = [
            (1.9 * c, 1.8 * c),
            (1.6 * c, 1.8 * c),
            (1.4 * c, 1.7 * c),
            (1.7 * c, 1.5 * c),
            (1.5 * c, 1.6 * c),
            (1.8 * c, 1.4 * c),
        ]
        obs = _make_obs(m, pairs)
        est = OnlineLogitEstimator().fit(obs)
        assert est is not None
        assert est.identifiable
        assert est.a_tilde == pytest.approx(m.a * scale, rel=1e-3)
        assert est.mu == pytest.approx(m.mu * scale, rel=1e-3)


def test_gated_advisor_abstains_on_collinear_history_while_ungated_does_not() -> None:
    m = LogitMarket(n=2, scale=3.2)
    # Identical prices every round -> rank-deficient Jacobian -> non-identifiable!
    pairs = [(6.0, 6.0)] * 6
    obs = _make_obs(m, pairs)
    gated = EstimatedAdvisor(gated=True, seed=100).evaluate(obs)
    ungated = EstimatedAdvisor(gated=False, seed=100).evaluate(obs)
    assert gated.abstained
    assert gated.reason == "low_identifiability"
    assert not ungated.abstained
    assert ungated.recommended_price is not None


def test_gated_advisor_passes_and_matches_true_best_response_after_exploration() -> None:
    m = LogitMarket(n=2, scale=3.2)
    c = m.c * 3.2
    pairs = [
        (1.9 * c, 1.8 * c),
        (1.55 * c, 1.8 * c),
        (1.45 * c, 1.7 * c),
        (1.65 * c, 1.6 * c),
        (1.50 * c, 1.6 * c),
    ]
    obs = _make_obs(m, pairs)
    rec = EstimatedAdvisor(gated=True, use_belief=False, seed=100).evaluate(obs)
    assert not rec.abstained
    assert rec.recommended_price == pytest.approx(m.best_response([1.6 * c]), abs=0.05)


def test_rival_belief_tracks_recent_cuts() -> None:
    m = LogitMarket(n=2, scale=1.0)
    pairs = [(1.8, 1.9), (1.8, 1.8), (1.8, 1.7), (1.8, 1.6), (1.8, 1.5)]
    obs = _make_obs(m, pairs)
    scenarios = estimate_rival_belief(obs)
    assert len(scenarios) == 3
    assert sum(s.weight for s in scenarios) == pytest.approx(1.0)
    # Cut scenario should outweigh raise scenario
    assert scenarios[0].weight > scenarios[2].weight


def test_dynamic_market_reduces_to_static_when_uncoupled() -> None:
    from game_theory_agent.oligopoly.dynamic import DynamicLogitMarket

    static_m = LogitMarket(n=2, scale=3.2)
    dyn_m = DynamicLogitMarket(n=2, scale=3.2, goodwill_lambda=0.0, shock_sd=0.0)
    o1 = static_m.outcome([5.0, 5.5])
    o2 = dyn_m.outcome([5.0, 5.5], [0.5, 0.5], shock=0.0)
    assert o2["quantities"] == pytest.approx(o1["quantities"])
    assert o2["profits"] == pytest.approx(o1["profits"])
    assert dyn_m.static_nash_price == pytest.approx(static_m.nash_price, abs=1e-4)


def test_dynamic_lookahead_beats_static_myopic_and_estimator_recovers() -> None:
    from game_theory_agent.oligopoly.dynamic import (
        DynamicEstimatedAdvisor,
        DynamicLogitMarket,
        OnlineDynamicEstimator,
    )

    m = DynamicLogitMarket(n=2, scale=3.2)
    assert m.dynamic_nash_price < m.static_nash_price

    # Head-to-head zero-token benchmark: dynamic lookahead vs static myopic
    g = [m.goodwill_init, m.goodwill_init]
    p0 = p1 = m.static_nash_price
    v0 = v1 = 0.0
    hist0 = []
    for t in range(1, 31):
        b0 = m.dynamic_lookahead_br(0, [p1], g, horizon=12)
        b1 = m.static_best_response(1, [p0], g)
        # Add mild deterministic perturbation in early rounds to verify online estimation
        if t <= 4:
            b0 = b0 * (1.0 + 0.04 * ((-1) ** t))
        out = m.outcome([b0, b1], g, shock=m.shock_for(100, t))
        v0 += (m.discount ** (t - 1)) * out["profits"][0]
        v1 += (m.discount ** (t - 1)) * out["profits"][1]
        hist0.append(
            RoundRecord(t, b0, [b1], out["quantities"][0] * MARKET_SIZE, out["profits"][0] * MARKET_SIZE)
        )
        g = out["next_goodwill"]
        p0, p1 = b0, b1

    assert v0 > v1
    assert g[0] > g[1]

    obs = Observation(0, 2, 31, m.c * m.scale, hist0)
    est = OnlineDynamicEstimator().fit(obs)
    assert est is not None
    assert est.mu == pytest.approx(m.mu * m.scale, rel=0.25)
    rep = DynamicEstimatedAdvisor(seed=100).format_report(obs)
    assert rep is not None and "Dynamic estimated advisor" in rep

    # v2_mode relaxes strict condition number check & guides round-1..4 exploration
    est_v2 = OnlineDynamicEstimator(strict_cond=False).fit(obs)
    assert est_v2 is not None and est_v2.identifiable
    adv_v2 = DynamicEstimatedAdvisor(seed=100, v2_mode=True)
    early_rep = adv_v2.format_report(Observation(0, 2, 1, m.c * m.scale, []))
    assert early_rep is not None and "early loyalty window" in early_rep


def test_stage1_belief_bridge(config, make_actions) -> None:
    from game_theory_agent.market import MarketEnv
    from game_theory_agent.oligopoly.bridge import (
        evaluate_on_market_env,
        make_estimated_advisor_provider,
        rival_direction_summary,
    )

    m = LogitMarket(n=2, scale=1.0)
    obs = _make_obs(m, [(1.9, 1.8), (1.6, 1.7), (1.5, 1.7), (1.7, 1.6), (1.55, 1.65)])
    dirs = rival_direction_summary(obs)
    assert dirs["rival_0"] == ["price_cut", "maintain", "price_cut", "price_raise"]
    provider = make_estimated_advisor_provider(gated=True, seed=100)
    msg = provider(obs)
    assert msg is not None and "Estimated advisor" in msg

    # Verify live Stage-1 MarketEnv state projection into EstimatedAdvisor
    env = MarketEnv(config)
    st = env.reset(("company_A", "company_B", "company_C", "company_D"), episode_seed=42)
    settled = []
    for r, price in enumerate((9500, 10200, 9800, 10500, 9600), start=1):
        actions = make_actions(st, nonce=f"b{r}", overrides={"company_A": {"price_cents": price}})
        st = env.step(f"{st.episode_id}:{st.round}:{st.state_version}", actions).state_after
        settled.append(st)
    rec = evaluate_on_market_env(settled, "company_A", gated=True, seed=42)
    assert rec.estimate is not None and rec.estimate.n_obs == 5
