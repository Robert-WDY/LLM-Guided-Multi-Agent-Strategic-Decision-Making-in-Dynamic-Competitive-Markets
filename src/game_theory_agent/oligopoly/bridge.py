"""Architectural bridge connecting Stage 1/2 modules with Stage 3/4 oligopoly.

Reuses Stage 1's deterministic price-direction classifier (``belief.ledger``)
and verifies that ``OnlineLogitEstimator`` + Stage 2-inspired abstention gating
operate strictly over public-price / private-quantity observations without
leaking rival hidden states.
"""

from __future__ import annotations

from typing import Sequence

from game_theory_agent.belief.ledger import classify_price_direction
from game_theory_agent.market.models import MarketState
from game_theory_agent.oligopoly.advisor import AdvisorRecommendation, EstimatedAdvisor
from game_theory_agent.oligopoly.agents import MARKET_SIZE, Observation, RoundRecord


def rival_direction_summary(obs: Observation) -> dict[str, list[str]]:
    """Classify each rival's price trajectory using Stage 1's belief primitive."""
    if len(obs.history) < 2:
        return {}
    n_rivals = len(obs.history[0].rival_prices)
    out: dict[str, list[str]] = {f"rival_{j}": [] for j in range(n_rivals)}
    for prev, curr in zip(obs.history, obs.history[1:]):
        for j in range(n_rivals):
            direction = classify_price_direction(
                round(prev.rival_prices[j] * 100),
                round(curr.rival_prices[j] * 100),
            )
            out[f"rival_{j}"].append(direction)
    return out


def observation_from_market_states(
    states: Sequence[MarketState],
    company_id: str,
) -> Observation:
    """Project settled Stage-1/2 ``MarketState`` history into an oligopoly ``Observation``.

    Reads ONLY the focal firm's own cost/share/profit and rivals' public prices,
    preserving Stage 1's strict public/private information boundary.
    """
    if not states:
        raise ValueError("at least one settled MarketState is required")
    last = states[-1]
    cids = list(last.company_ids)
    firm_idx = cids.index(company_id)
    mc = float(last.company(company_id).operations.actual_unit_cost_cents) / 100.0
    records: list[RoundRecord] = []
    for t_idx, st in enumerate(states, start=1):
        own = st.company(company_id)
        rivals = [
            float(st.company(cid).commercial.price_cents) / 100.0
            for cid in cids
            if cid != company_id
        ]
        records.append(
            RoundRecord(
                round=t_idx,
                own_price=float(own.commercial.price_cents) / 100.0,
                rival_prices=rivals,
                units=float(own.commercial.market_share_ppm) / 1_000_000.0 * MARKET_SIZE,
                profit=float(own.financial.round_profit_cents) / 100.0,
            )
        )
    return Observation(
        firm=firm_idx,
        n=len(cids),
        round=len(states) + 1,
        marginal_cost=max(1.0, mc),
        history=records,
    )


def evaluate_on_market_env(
    states: Sequence[MarketState],
    company_id: str,
    *,
    gated: bool = True,
    seed: int = 0,
) -> AdvisorRecommendation:
    obs = observation_from_market_states(states, company_id)
    return EstimatedAdvisor(gated=gated, use_belief=True, seed=seed).evaluate(obs)


def make_estimated_advisor_provider(
    *,
    gated: bool = True,
    use_belief: bool = True,
    seed: int = 0,
):
    """Create a per-episode stateful provider compatible with ``run_episode``."""
    advisor = EstimatedAdvisor(gated=gated, use_belief=use_belief, seed=seed)
    return advisor.format_report
