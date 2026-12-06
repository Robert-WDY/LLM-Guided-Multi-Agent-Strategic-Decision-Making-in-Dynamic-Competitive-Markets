"""Non-oracle online demand estimation, rival belief, and risk-gated advisor.

This module bridges Stage 1/2 (opponent beliefs and Stage 2 uncertainty-gated
abstention) with Stage 3/4 oligopoly markets. Unlike the oracle ``advisor_report``
in ``agents.py``, nothing in this module accesses ``LogitMarket`` or true demand
parameters: it observes only ``Observation`` (own prices, rival prices, own units,
and marginal cost).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from game_theory_agent.oligopoly.agents import MARKET_SIZE, Observation


@dataclass(frozen=True)
class RivalScenario:
    prices: tuple[float, ...]
    weight: float


@dataclass(frozen=True)
class DemandEstimate:
    a_tilde: float
    mu: float
    se_a: float
    se_mu: float
    rmse_share: float
    identifiable: bool
    n_obs: int
    cov: np.ndarray


@dataclass(frozen=True)
class AdvisorRecommendation:
    abstained: bool
    reason: str
    recommended_price: float | None
    expected_profit: float | None
    expected_gain: float | None
    gain_lcb: float | None
    estimate: DemandEstimate | None


def estimate_rival_belief(obs: Observation, decay: float = 0.7) -> list[RivalScenario]:
    """Empirical recency-weighted belief over rivals' next prices.

    If fewer than 3 transitions are observed, falls back to rivals' latest
    prices with weight 1.0. With >= 3 rounds, weights last-round prices alongside
    a recency-weighted mean one-step adjustment (down / hold / up).
    """
    if not obs.history:
        return []
    latest = tuple(obs.history[-1].rival_prices)
    if len(obs.history) < 3:
        return [RivalScenario(prices=latest, weight=1.0)]

    n_rivals = len(latest)
    # Compute recency-weighted probabilities of rival cut / hold / raise and mean step size
    tol = 0.005 * obs.marginal_cost
    counts = np.array([1.0, 2.0, 1.0])  # mild Dirichlet prior favoring hold
    cut_steps: list[float] = []
    raise_steps: list[float] = []
    w = 1.0
    for idx in range(len(obs.history) - 1, 0, -1):
        prev = obs.history[idx - 1].rival_prices
        curr = obs.history[idx].rival_prices
        for j in range(n_rivals):
            diff = curr[j] - prev[j]
            if diff < -tol:
                counts[0] += w
                cut_steps.append(diff)
            elif diff > tol:
                counts[2] += w
                raise_steps.append(diff)
            else:
                counts[1] += w
        w *= decay

    probs = counts / counts.sum()
    avg_cut = float(np.mean(cut_steps)) if cut_steps else -0.03 * obs.marginal_cost
    avg_raise = float(np.mean(raise_steps)) if raise_steps else 0.03 * obs.marginal_cost
    c_floor = 0.5 * obs.marginal_cost
    scenarios = [
        RivalScenario(
            prices=tuple(max(c_floor, p + avg_cut) for p in latest),
            weight=float(probs[0]),
        ),
        RivalScenario(prices=latest, weight=float(probs[1])),
        RivalScenario(
            prices=tuple(max(c_floor, p + avg_raise) for p in latest),
            weight=float(probs[2]),
        ),
    ]
    return scenarios


def _logit_share_own(
    p_own: np.ndarray, p_riv: np.ndarray, a_tilde: float, mu: float
) -> np.ndarray:
    u_own = (a_tilde - p_own) / mu
    u_riv = (a_tilde - p_riv) / mu
    top = np.maximum(0.0, np.maximum(u_own, u_riv.max(axis=1)))
    e_own = np.exp(u_own - top)
    denom = np.exp(-top) + e_own + np.exp(u_riv - top[:, None]).sum(axis=1)
    return e_own / denom


class OnlineLogitEstimator:
    """Fits scale-invariant (a_tilde / c, mu / c) from own-firm history only."""

    PRIOR_ALPHA = 2.5
    PRIOR_MU_NORM = 0.40
    REG_WEIGHT = 1e-3

    def fit(self, obs: Observation, window: int = 60) -> DemandEstimate | None:
        hist = obs.history[-window:]
        if len(hist) < 4:
            return None
        c = float(obs.marginal_cost)
        p_own = np.array([h.own_price / c for h in hist], dtype=float)
        p_riv = np.array([[p / c for p in h.rival_prices] for h in hist], dtype=float)
        q_obs = np.clip(np.array([h.units / MARKET_SIZE for h in hist], dtype=float), 1e-6, 0.999999)

        n_obs = len(hist)
        weights = np.ones(n_obs, dtype=float)

        def data_resid(theta: np.ndarray) -> np.ndarray:
            alpha, mu_n = theta
            q_hat = _logit_share_own(p_own, p_riv, alpha, mu_n)
            return weights * (q_hat - q_obs)

        def reg_resid(theta: np.ndarray) -> np.ndarray:
            alpha, mu_n = theta
            return np.concatenate([
                data_resid(theta),
                np.array([
                    self.REG_WEIGHT * (alpha - self.PRIOR_ALPHA),
                    self.REG_WEIGHT * (mu_n - self.PRIOR_MU_NORM),
                ]),
            ])

        bounds = ([0.1, 0.03], [12.0, 5.0])
        starts = [(1.8, 0.22), (2.5, 0.40), (3.4, 0.70)]
        best = None
        for x0 in starts:
            res = least_squares(reg_resid, x0=x0, bounds=bounds, max_nfev=200)
            if best is None or res.cost < best.cost:
                best = res
        assert best is not None

        alpha_hat, mu_hat = float(best.x[0]), float(best.x[1])
        r_data = data_resid(best.x)
        rmse = float(np.sqrt(np.mean((r_data / weights) ** 2)))

        # Numerical Jacobian of unweighted data residuals for identifiability & SE
        eps = 1e-5
        q0 = _logit_share_own(p_own, p_riv, alpha_hat, mu_hat)
        j_alpha = (_logit_share_own(p_own, p_riv, alpha_hat + eps, mu_hat) - q0) / eps
        j_mu = (_logit_share_own(p_own, p_riv, alpha_hat, mu_hat + eps) - q0) / eps
        jac = np.column_stack([j_alpha, j_mu])

        svals = np.linalg.svd(jac, compute_uv=False)
        price_span = float(p_own.max() - p_own.min())
        # Identifiable only when price varied meaningfully and Jacobian is well-conditioned
        identifiable = bool(
            n_obs >= 4
            and price_span >= 0.03
            and svals.min() >= 0.015
            and (svals.max() / max(svals.min(), 1e-12)) < 250.0
        )

        dof = max(1, n_obs - 2)
        sigma2 = max(1e-5, float(np.sum((q0 - q_obs) ** 2) / dof))
        jtj = jac.T @ jac + 1e-6 * np.eye(2)
        cov_norm = sigma2 * np.linalg.inv(jtj)
        se_a_norm = float(np.sqrt(max(0.0, cov_norm[0, 0])))
        se_mu_norm = float(np.sqrt(max(0.0, cov_norm[1, 1])))

        return DemandEstimate(
            a_tilde=alpha_hat * c,
            mu=mu_hat * c,
            se_a=se_a_norm * c,
            se_mu=se_mu_norm * c,
            rmse_share=rmse,
            identifiable=identifiable,
            n_obs=n_obs,
            cov=cov_norm * (c * c),
        )


def _expected_profit_units(
    p_own: float,
    scenarios: Iterable[RivalScenario],
    a_tilde: float,
    mu: float,
    marginal_cost: float,
) -> float:
    tot = 0.0
    p_arr = np.array([p_own], dtype=float)
    for sc in scenarios:
        riv = np.array([sc.prices], dtype=float)
        q = float(_logit_share_own(p_arr, riv, a_tilde, mu)[0])
        tot += sc.weight * (p_own - marginal_cost) * q * MARKET_SIZE
    return tot


def _optimal_price(
    scenarios: list[RivalScenario],
    a_tilde: float,
    mu: float,
    marginal_cost: float,
    max_price: float,
) -> tuple[float, float]:
    res = minimize_scalar(
        lambda p: -_expected_profit_units(p, scenarios, a_tilde, mu, marginal_cost),
        bounds=(marginal_cost * 1.001, max_price),
        method="bounded",
    )
    return float(res.x), float(-res.fun)


class EstimatedAdvisor:
    """Non-oracle static/belief best-response advisor with optional Stage-2 risk gating."""

    def __init__(
        self,
        *,
        gated: bool = True,
        use_belief: bool = True,
        min_rounds: int = 4,
        max_rel_se_mu: float = 0.40,
        seed: int = 0,
    ) -> None:
        self.gated = gated
        self.use_belief = use_belief
        self.min_rounds = min_rounds
        self.max_rel_se_mu = max_rel_se_mu
        self.seed = seed
        self.estimator = OnlineLogitEstimator()

    def evaluate(self, obs: Observation) -> AdvisorRecommendation:
        if len(obs.history) < self.min_rounds:
            return AdvisorRecommendation(
                abstained=True,
                reason="insufficient_history",
                recommended_price=None,
                expected_profit=None,
                expected_gain=None,
                gain_lcb=None,
                estimate=None,
            )

        est = self.estimator.fit(obs)
        assert est is not None
        c = float(obs.marginal_cost)
        max_price = 5.0 * c
        if self.use_belief:
            scenarios = estimate_rival_belief(obs)
        else:
            scenarios = [RivalScenario(prices=tuple(obs.history[-1].rival_prices), weight=1.0)]

        p_star, pi_star = _optimal_price(scenarios, est.a_tilde, est.mu, c, max_price)
        p_curr = float(obs.history[-1].own_price)
        pi_curr = _expected_profit_units(p_curr, scenarios, est.a_tilde, est.mu, c)
        exp_gain = pi_star - pi_curr

        if not self.gated:
            return AdvisorRecommendation(
                abstained=False,
                reason="ungated_point_estimate",
                recommended_price=p_star,
                expected_profit=pi_star,
                expected_gain=exp_gain,
                gain_lcb=None,
                estimate=est,
            )

        # Stage-2 style uncertainty gating: check identifiability, parameter SE, and gain LCB
        rel_se_mu = est.se_mu / max(est.mu, 1e-9)
        if not est.identifiable or rel_se_mu > self.max_rel_se_mu:
            return AdvisorRecommendation(
                abstained=True,
                reason="low_identifiability" if not est.identifiable else "high_parameter_uncertainty",
                recommended_price=None,
                expected_profit=pi_curr,
                expected_gain=exp_gain,
                gain_lcb=None,
                estimate=est,
            )

        rng = np.random.default_rng(self.seed * 1009 + obs.firm * 101 + obs.round)
        draws = rng.multivariate_normal(
            mean=np.array([est.a_tilde, est.mu]),
            cov=est.cov,
            size=32,
        )
        gains = []
        for a_d, mu_d in draws:
            a_c = float(np.clip(a_d, 0.1 * c, 12.0 * c))
            mu_c = float(np.clip(mu_d, 0.03 * c, 5.0 * c))
            g = (
                _expected_profit_units(p_star, scenarios, a_c, mu_c, c)
                - _expected_profit_units(p_curr, scenarios, a_c, mu_c, c)
            )
            gains.append(g)
        gain_arr = np.array(gains)
        gain_lcb = float(np.mean(gain_arr) - 1.28 * np.std(gain_arr))

        # If recommended move is non-trivial (> 1% of cost) yet lower confidence bound <= 0, abstain
        if abs(p_star - p_curr) > 0.01 * c and gain_lcb <= 0.0:
            return AdvisorRecommendation(
                abstained=True,
                reason="gain_lcb_non_positive",
                recommended_price=None,
                expected_profit=pi_curr,
                expected_gain=exp_gain,
                gain_lcb=gain_lcb,
                estimate=est,
            )

        return AdvisorRecommendation(
            abstained=False,
            reason="gate_passed",
            recommended_price=p_star,
            expected_profit=pi_star,
            expected_gain=exp_gain,
            gain_lcb=gain_lcb,
            estimate=est,
        )

    def format_report(self, obs: Observation) -> str | None:
        rec = self.evaluate(obs)
        if rec.abstained:
            if rec.reason == "insufficient_history":
                if obs.round <= 3:
                    return (
                        "Estimated advisor (abstained): fewer than 4 rounds observed so far; "
                        "demand sensitivity cannot yet be estimated reliably. Try small, varied "
                        "price adjustments while keeping profit positive so market response is identifiable."
                    )
                return None
            if rec.reason == "low_identifiability":
                return (
                    "Estimated advisor (abstained): your recent prices had too little variation "
                    "to identify demand sensitivity reliably. Keep prices moderate or test a small "
                    "controlled price step (e.g. -3% to +3%) to calibrate demand before locking in."
                )
            return (
                "Estimated advisor (abstained): demand parameter uncertainty is still too high "
                "to confirm a profit gain over your current price. Maintain caution and avoid sharp moves."
            )

        assert rec.recommended_price is not None and rec.expected_profit is not None
        est = rec.estimate
        assert est is not None
        if self.gated:
            return (
                f"Estimated advisor (confidence gate passed, {est.n_obs} rounds fitted, "
                f"share RMSE {est.rmse_share * 100:.1f} units): accounting for likely rival price "
                f"responses, your estimated profit-maximizing price is {rec.recommended_price:.2f} "
                f"(expected profit about {rec.expected_profit:.1f}; estimated gain over holding "
                f"{rec.expected_gain:+.1f}, conservative lower bound {rec.gain_lcb:+.1f})."
            )
        return (
            f"Estimated advisor (point estimate from {est.n_obs} rounds, no safety gate): "
            f"your estimated profit-maximizing price is {rec.recommended_price:.2f} "
            f"(expected profit about {rec.expected_profit:.1f})."
        )
