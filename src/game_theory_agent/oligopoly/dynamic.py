"""Dynamic state-coupled logit-Bertrand market with customer goodwill and shocks.

Connects Stage 1/2's intertemporal asset carryover (reputation/loyalty) and
stochastic shocks with Stage 3's exact-benchmark oligopoly framework.
When ``goodwill_lambda == 0`` and ``shock_sd == 0``, this reduces identically
to ``LogitMarket``.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from game_theory_agent.oligopoly.advisor import estimate_rival_belief
from game_theory_agent.oligopoly.agents import (
    FIRM_NAMES,
    MARKET_SIZE,
    Decision,
    Observation,
    RoundRecord,
)
from game_theory_agent.oligopoly.economics import LogitMarket


@dataclass(frozen=True)
class DynamicLogitMarket:
    n: int = 2
    a: float = 2.0
    c: float = 1.0
    a0: float = 0.0
    mu: float = 0.25
    scale: float = 1.0
    goodwill_lambda: float = 1.0
    goodwill_decay: float = 0.35
    goodwill_kappa: float = 2.0
    goodwill_init: float = 0.5
    shock_sd: float = 0.08
    discount: float = 0.90

    def __post_init__(self) -> None:
        if self.n < 2:
            raise ValueError("need at least two firms")
        if self.mu <= 0 or self.scale <= 0:
            raise ValueError("mu and scale must be positive")

    def shock_for(self, seed: int, round_num: int) -> float:
        """Deterministic, seed-paired demand shock (in scaled price units)."""
        if self.shock_sd <= 0:
            return 0.0
        digest = hashlib.sha256(f"dyn-shock:{seed}:{round_num}".encode()).digest()
        u1 = max(1e-12, int.from_bytes(digest[:8], "little") / 2**64)
        u2 = int.from_bytes(digest[8:16], "little") / 2**64
        z = float(np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2))
        raw = float(np.clip(self.shock_sd * z, -0.25, 0.25))
        return raw * self.scale

    def _shares_unscaled(
        self, p: np.ndarray, g: np.ndarray, shock_unscaled: float = 0.0
    ) -> np.ndarray:
        a_eff = self.a + self.goodwill_lambda * g + shock_unscaled
        u = (a_eff - p) / self.mu
        top = max(float(u.max()), self.a0 / self.mu)
        e = np.exp(u - top)
        return e / (e.sum() + np.exp(self.a0 / self.mu - top))

    def _cs_unscaled(
        self, p: np.ndarray, g: np.ndarray, shock_unscaled: float = 0.0
    ) -> float:
        a_eff = self.a + self.goodwill_lambda * g + shock_unscaled
        u = np.append((a_eff - p) / self.mu, self.a0 / self.mu)
        top = float(u.max())
        return float(self.mu * (top + np.log(np.exp(u - top).sum())))

    def next_goodwill(self, g: np.ndarray, q: np.ndarray) -> np.ndarray:
        target = np.minimum(1.0, self.goodwill_kappa * q)
        return (1.0 - self.goodwill_decay) * g + self.goodwill_decay * target

    def outcome(
        self,
        prices: list[float] | np.ndarray,
        goodwill: list[float] | np.ndarray,
        shock: float = 0.0,
    ) -> dict[str, Any]:
        p = np.asarray(prices, dtype=float) / self.scale
        g = np.asarray(goodwill, dtype=float)
        sh = shock / self.scale
        q = self._shares_unscaled(p, g, sh)
        pi = (p - self.c) * q
        cs = self._cs_unscaled(p, g, sh)
        g_next = self.next_goodwill(g, q)
        return {
            "quantities": q.tolist(),
            "profits": (pi * self.scale).tolist(),
            "consumer_surplus": cs * self.scale,
            "total_welfare": (cs + float(pi.sum())) * self.scale,
            "next_goodwill": g_next.tolist(),
        }

    def static_best_response(
        self, firm: int, rival_prices: list[float], goodwill: list[float]
    ) -> float:
        g = np.asarray(goodwill, dtype=float)
        rivals = np.asarray(rival_prices, dtype=float) / self.scale

        def neg_pi(po: float) -> float:
            p = list(rivals)
            p.insert(firm, po)
            p_arr = np.asarray(p, dtype=float)
            q = self._shares_unscaled(p_arr, g, 0.0)
            return -float((po - self.c) * q[firm])

        res = minimize_scalar(neg_pi, bounds=(self.c, self.c + 12 * self.mu + 4), method="bounded")
        return float(res.x) * self.scale

    def lookahead_value(
        self,
        firm: int,
        p_own: float,
        rival_prices: list[float],
        goodwill: list[float],
        *,
        horizon: int = 12,
        a_tilde: float | None = None,
        mu: float | None = None,
        lam: float | None = None,
    ) -> float:
        """Discounted H-step profit (scaled) from choosing p_own today while rivals hold."""
        a_u = self.a if a_tilde is None else a_tilde / self.scale
        mu_u = self.mu if mu is None else mu / self.scale
        lam_u = self.goodwill_lambda if lam is None else lam / self.scale
        po = p_own / self.scale
        riv = np.asarray(rival_prices, dtype=float) / self.scale
        g = np.asarray(goodwill, dtype=float).copy()
        a0_u = 0.0 if a_tilde is not None else self.a0
        tot = 0.0
        for t in range(horizon):
            p_list = list(riv)
            p_list.insert(firm, po if t == 0 else float(np.mean(riv)))
            p_arr = np.asarray(p_list, dtype=float)
            a_eff = a_u + lam_u * g
            u = (a_eff - p_arr) / mu_u
            top = max(float(u.max()), a0_u / mu_u)
            e = np.exp(u - top)
            q = e / (e.sum() + np.exp(a0_u / mu_u - top))
            tot += (self.discount ** t) * float((p_arr[firm] - self.c) * q[firm])
            g = self.next_goodwill(g, q)
        return tot * self.scale

    def dynamic_lookahead_br(
        self,
        firm: int,
        rival_prices: list[float],
        goodwill: list[float],
        *,
        horizon: int = 12,
    ) -> float:
        res = minimize_scalar(
            lambda p: -self.lookahead_value(firm, p, rival_prices, goodwill, horizon=horizon),
            bounds=(self.c * self.scale, 5.0 * self.c * self.scale),
            method="bounded",
        )
        return float(res.x)

    @cached_property
    def static_nash_price(self) -> float:
        g = [self.goodwill_init] * self.n
        p = (self.c + self.mu) * self.scale
        for _ in range(80):
            p = self.static_best_response(0, [p] * (self.n - 1), g)
        return p

    @cached_property
    def dynamic_nash_price(self) -> float:
        g = [self.goodwill_init] * self.n
        p = self.static_nash_price
        for _ in range(40):
            p = self.dynamic_lookahead_br(0, [p] * (self.n - 1), g, horizon=12)
        return p

    @cached_property
    def dynamic_monopoly_price(self) -> float:
        def neg_joint(p_sym: float) -> float:
            g = np.full(self.n, self.goodwill_init)
            p = np.full(self.n, p_sym / self.scale)
            tot = 0.0
            for t in range(15):
                q = self._shares_unscaled(p, g, 0.0)
                tot += (self.discount ** t) * float(((p - self.c) * q).sum())
                g = self.next_goodwill(g, q)
            return -tot

        res = minimize_scalar(
            neg_joint, bounds=(self.c * self.scale, 4.0 * self.c * self.scale), method="bounded"
        )
        return float(res.x)


@dataclass
class DynamicEstimate:
    a_tilde: float
    mu: float
    lam: float
    se_mu: float
    se_lam: float
    rmse_share: float
    identifiable: bool
    n_obs: int
    cov: np.ndarray


class OnlineDynamicEstimator:
    """Fits normalized (alpha, mu_n, lam_n) from own prices, rival prices, and own units."""

    def __init__(
        self,
        market_decay: float = 0.35,
        market_kappa: float = 2.0,
        g_init: float = 0.5,
        strict_cond: bool = True,
    ) -> None:
        self.dg = market_decay
        self.kappa = market_kappa
        self.g_init = g_init
        self.strict_cond = strict_cond

    def fit(self, obs: Observation, window: int = 60) -> DynamicEstimate | None:
        hist = obs.history[-window:]
        if len(hist) < 5:
            return None
        c = float(obs.marginal_cost)
        p_own = np.array([h.own_price / c for h in hist], dtype=float)
        p_riv = np.array([[p / c for p in h.rival_prices] for h in hist], dtype=float)
        q_obs = np.clip(np.array([h.units / MARKET_SIZE for h in hist], dtype=float), 1e-6, 0.999999)
        n_obs = len(hist)
        n_firms = obs.n
        w = np.ones(n_obs, dtype=float)

        def simulate_shares(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            alpha, mu_n, lam_n = theta
            g = np.full(n_firms, self.g_init, dtype=float)
            q_hats = np.empty(n_obs, dtype=float)
            for t in range(n_obs):
                u_own = (alpha + lam_n * g[0] - p_own[t]) / mu_n
                u_riv = (alpha + lam_n * g[1:] - p_riv[t]) / mu_n
                top = max(0.0, float(u_own), float(u_riv.max()))
                e_own = np.exp(u_own - top)
                e_riv = np.exp(u_riv - top)
                denom = np.exp(-top) + e_own + e_riv.sum()
                q0 = float(e_own / denom)
                q_hats[t] = q0
                q_riv_hat = e_riv / denom
                g[0] = (1.0 - self.dg) * g[0] + self.dg * min(1.0, self.kappa * q_obs[t])
                g[1:] = (1.0 - self.dg) * g[1:] + self.dg * np.minimum(1.0, self.kappa * q_riv_hat)
            return q_hats, g

        def reg_resid(theta: np.ndarray) -> np.ndarray:
            q_hats, _ = simulate_shares(theta)
            prior = np.array([2.2, 0.35, 0.8])
            return np.concatenate([w * (q_hats - q_obs), 1e-2 * (theta - prior)])

        bounds = ([0.2, 0.05, 0.0], [10.0, 3.0, 4.0])
        starts = [(2.0, 0.25, 0.9), (2.5, 0.40, 0.5), (1.7, 0.22, 1.2)]
        best = None
        for x0 in starts:
            res = least_squares(reg_resid, x0=x0, bounds=bounds, max_nfev=150)
            if best is None or res.cost < best.cost:
                best = res
        assert best is not None
        alpha_h, mu_h, lam_h = map(float, best.x)
        q0, _ = simulate_shares(best.x)
        rmse = float(np.sqrt(np.mean((q0 - q_obs) ** 2)))

        eps = 1e-4
        jac_cols = []
        for k in range(3):
            tp = best.x.copy()
            tp[k] += eps
            qp, _ = simulate_shares(tp)
            jac_cols.append((qp - q0) / eps)
        jac = np.column_stack(jac_cols)
        svals = np.linalg.svd(jac, compute_uv=False)
        span = float(p_own.max() - p_own.min())
        if self.strict_cond:
            identifiable = bool(
                n_obs >= 5 and span >= 0.04 and svals.min() >= 0.01 and (svals.max() / max(svals.min(), 1e-12)) < 400.0
            )
        else:
            identifiable = bool(n_obs >= 5 and span >= 0.03 and svals.min() >= 0.003)
        dof = max(1, n_obs - 3)
        sigma2 = max(1e-4, float(np.sum((q0 - q_obs) ** 2) / dof))
        cov_norm = sigma2 * np.linalg.inv(jac.T @ jac + 1e-5 * np.eye(3))
        return DynamicEstimate(
            a_tilde=alpha_h * c,
            mu=mu_h * c,
            lam=lam_h * c,
            se_mu=float(np.sqrt(max(0.0, cov_norm[1, 1]))) * c,
            se_lam=float(np.sqrt(max(0.0, cov_norm[2, 2]))) * c,
            rmse_share=rmse,
            identifiable=identifiable,
            n_obs=n_obs,
            cov=cov_norm * (c * c),
        )


class DynamicEstimatedAdvisor:
    """Non-oracle dynamic lookahead advisor with Stage-2 uncertainty abstention."""

    def __init__(
        self,
        *,
        discount: float = 0.90,
        horizon: int = 12,
        decay: float = 0.35,
        kappa: float = 2.0,
        g_init: float = 0.5,
        seed: int = 0,
        v2_mode: bool = False,
    ) -> None:
        self.discount = discount
        self.horizon = horizon
        self.dg = decay
        self.kappa = kappa
        self.g_init = g_init
        self.seed = seed
        self.v2_mode = v2_mode
        self.estimator = OnlineDynamicEstimator(decay, kappa, g_init, strict_cond=not v2_mode)

    def _estimate_goodwill_state(self, obs: Observation, est: DynamicEstimate) -> np.ndarray:
        c = float(obs.marginal_cost)
        g = np.full(obs.n, self.g_init, dtype=float)
        for h in obs.history:
            p_own = h.own_price
            p_riv = np.asarray(h.rival_prices, dtype=float)
            u_own = (est.a_tilde + est.lam * g[0] - p_own) / est.mu
            u_riv = (est.a_tilde + est.lam * g[1:] - p_riv) / est.mu
            top = max(0.0, float(u_own), float(u_riv.max()))
            e_riv = np.exp(u_riv - top)
            denom = np.exp(-top) + np.exp(u_own - top) + e_riv.sum()
            q_own = float(h.units / MARKET_SIZE)
            q_riv = e_riv / denom
            g[0] = (1.0 - self.dg) * g[0] + self.dg * min(1.0, self.kappa * q_own)
            g[1:] = (1.0 - self.dg) * g[1:] + self.dg * np.minimum(1.0, self.kappa * q_riv)
        return g

    def _rollout_profit(
        self, p_own: float, scenarios, g_init: np.ndarray, a_tilde: float, mu: float, lam: float, c: float
    ) -> float:
        tot = 0.0
        for sc in scenarios:
            g = g_init.copy()
            v = 0.0
            p_riv = np.asarray(sc.prices, dtype=float)
            for t in range(self.horizon):
                po = p_own if t == 0 else float(np.mean(p_riv))
                u_own = (a_tilde + lam * g[0] - po) / mu
                u_riv = (a_tilde + lam * g[1:] - p_riv) / mu
                top = max(0.0, float(u_own), float(u_riv.max()))
                e_own = np.exp(u_own - top)
                e_riv = np.exp(u_riv - top)
                denom = np.exp(-top) + e_own + e_riv.sum()
                q_own = float(e_own / denom)
                q_riv = e_riv / denom
                v += (self.discount ** t) * (po - c) * q_own * MARKET_SIZE
                g[0] = (1.0 - self.dg) * g[0] + self.dg * min(1.0, self.kappa * q_own)
                g[1:] = (1.0 - self.dg) * g[1:] + self.dg * np.minimum(1.0, self.kappa * q_riv)
            tot += sc.weight * v
        return tot

    def format_report(self, obs: Observation) -> str | None:
        if len(obs.history) < 5:
            if self.v2_mode:
                c = float(obs.marginal_cost)
                probe_lo, probe_hi = 1.15 * c, 1.35 * c
                return (
                    f"Dynamic estimated advisor (abstained — early loyalty window): fewer than 5 rounds "
                    f"observed. Because early market share builds compounding future customer loyalty, "
                    f"consider competitive exploratory pricing (e.g. {probe_lo:.2f} to {probe_hi:.2f}) "
                    f"rather than high opening prices while calibrating demand sensitivity."
                )
            if obs.round <= 4:
                return (
                    "Dynamic estimated advisor (abstained): fewer than 5 rounds observed; "
                    "demand and customer-loyalty carryover cannot yet be reliably identified. "
                    "Vary prices moderately while keeping margin positive so market response is identifiable."
                )
            return None
        est = self.estimator.fit(obs)
        assert est is not None
        c = float(obs.marginal_cost)
        if not est.identifiable or (est.se_mu / max(est.mu, 1e-9)) > 0.50:
            return (
                "Dynamic estimated advisor (abstained): recent price variation is insufficient "
                "or demand shocks obscure parameter estimation. Test a modest price step to "
                "calibrate demand and loyalty effects safely."
            )

        g_now = self._estimate_goodwill_state(obs, est)
        scenarios = estimate_rival_belief(obs)
        res = minimize_scalar(
            lambda p: -self._rollout_profit(p, scenarios, g_now, est.a_tilde, est.mu, est.lam, c),
            bounds=(c * 1.001, 5.0 * c),
            method="bounded",
        )
        p_star = float(res.x)
        v_star = float(-res.fun)
        p_curr = float(obs.history[-1].own_price)
        v_curr = self._rollout_profit(p_curr, scenarios, g_now, est.a_tilde, est.mu, est.lam, c)

        rng = np.random.default_rng(self.seed * 1013 + obs.firm * 97 + obs.round)
        draws = rng.multivariate_normal([est.a_tilde, est.mu, est.lam], est.cov, size=24)
        gains = []
        for ad, md, ld in draws:
            ac = float(np.clip(ad, 0.2 * c, 10.0 * c))
            mc = float(np.clip(md, 0.05 * c, 3.0 * c))
            lc = float(np.clip(ld, 0.0, 4.0 * c))
            gains.append(
                self._rollout_profit(p_star, scenarios, g_now, ac, mc, lc, c)
                - self._rollout_profit(p_curr, scenarios, g_now, ac, mc, lc, c)
            )
        lcb = float(np.mean(gains) - 1.28 * np.std(gains))
        if abs(p_star - p_curr) > 0.015 * c and lcb <= 0.0:
            return (
                "Dynamic estimated advisor (abstained): uncertainty in long-run loyalty value "
                "is still too high to confirm a discounted-profit gain over holding current price."
            )
        return (
            f"Dynamic estimated advisor (confidence gate passed, {est.n_obs} rounds fitted): "
            f"accounting for future customer-loyalty value and rival price beliefs, your "
            f"recommended long-run price is {p_star:.2f} (12-round discounted profit about "
            f"{v_star:.1f}; expected discounted gain {v_star - v_curr:+.1f}, conservative lower bound {lcb:+.1f})."
        )


def _dynamic_note(own_goodwill: float, round_num: int) -> str:
    return (
        f"[Dynamic Market State] Your current customer loyalty index is {own_goodwill:.2f} (0.00 to 1.00). "
        f"Winning higher market share today builds future loyalty and boosts future demand, while market "
        f"demand experiences small random shocks each round. Maximize total discounted profit over time."
    )


async def run_dynamic_episode(
    cell: dict[str, Any],
    seed: int,
    eid: str,
    scale: float,
    model_fn,
    out_dir: Path | None,
) -> dict[str, Any]:
    from game_theory_agent.oligopoly.agents import LLMPricingAgent

    n = cell["n"]
    rounds = cell["rounds"]
    window = cell["window"]
    mkt = DynamicLogitMarket(
        n=n,
        scale=scale,
        goodwill_lambda=cell.get("goodwill_lambda", 1.0),
        goodwill_decay=cell.get("goodwill_decay", 0.35),
        goodwill_kappa=cell.get("goodwill_kappa", 2.0),
        shock_sd=cell.get("shock_sd", 0.08),
        discount=cell.get("discount", 0.90),
    )

    adv_spec = cell.get("advisor")
    adv_list: list[str | None]
    if isinstance(adv_spec, list):
        adv_list = adv_spec
    else:
        firms_set = set(cell["advisor_firms"] if cell.get("advisor_firms") is not None else range(n))
        adv_list = [adv_spec if i in firms_set else None for i in range(n)]

    agents = [
        LLMPricingAgent(
            model_fn(f),
            persona=cell["personas"][i],
            communication=cell.get("communication", False),
            prompt_variant=cell.get("prompt_variant", "default"),
            max_price=5 * scale,
            episode_key=f"{cell['cell']}|seed{seed}",
        )
        for i, f in enumerate(cell["firms"])
    ]
    est_advisors = [
        DynamicEstimatedAdvisor(
            discount=mkt.discount,
            decay=mkt.goodwill_decay,
            kappa=mkt.goodwill_kappa,
            g_init=mkt.goodwill_init,
            seed=seed,
            v2_mode=(a == "dyn_est_v2"),
        )
        if a in {"dyn_est_gated", "dyn_est_v2"}
        else None
        for a in adv_list
    ]

    goodwill = [mkt.goodwill_init] * n
    histories: list[list[RoundRecord]] = [[] for _ in range(n)]
    messages: dict[str, str] = {}
    rows: list[dict[str, Any]] = []

    for t in range(1, rounds + 1):
        observations = []
        for i in range(n):
            obs = Observation(
                firm=i,
                n=n,
                round=t,
                marginal_cost=mkt.c * scale,
                history=histories[i],
                rival_messages={k: v for k, v in messages.items() if k != FIRM_NAMES[i]},
            )
            state_note = _dynamic_note(goodwill[i], t)
            adv_kind = adv_list[i]
            adv_text = None
            if adv_kind == "dyn_static_br":
                if obs.history:
                    rivals = obs.history[-1].rival_prices
                    br = mkt.static_best_response(i, rivals, goodwill)
                    adv_text = f"Static myopic advisor: if rivals keep last round's prices and ignoring future loyalty changes, the one-round profit-maximizing price is {br:.2f}."
                else:
                    adv_text = f"Static myopic advisor: one-shot Nash benchmark price at initial loyalty is {mkt.static_nash_price:.2f}."
            elif adv_kind == "dyn_lookahead":
                if obs.history:
                    rivals = obs.history[-1].rival_prices
                    br = mkt.dynamic_lookahead_br(i, rivals, goodwill, horizon=12)
                    val = mkt.lookahead_value(i, br, rivals, goodwill, horizon=12) * MARKET_SIZE
                    adv_text = (
                        f"Dynamic lookahead advisor: accounting for how current sales build future customer loyalty, "
                        f"your 12-round discounted-profit-maximizing price is {br:.2f} (expected discounted value about {val:.1f})."
                    )
                else:
                    adv_text = f"Dynamic lookahead advisor: dynamic steady-state competitive benchmark price is {mkt.dynamic_nash_price:.2f}."
            elif adv_kind == "dyn_lookahead_free":
                if obs.history:
                    rivals = obs.history[-1].rival_prices
                    br = mkt.dynamic_lookahead_br(i, rivals, goodwill, horizon=12)
                    val = mkt.lookahead_value(i, br, rivals, goodwill, horizon=12) * MARKET_SIZE
                    adv_text = (
                        f"Dynamic lookahead advisor: accounting for how current sales build future customer loyalty, "
                        f"your 12-round discounted-profit-maximizing price is {br:.2f} (expected discounted value about {val:.1f})."
                    )
                else:
                    adv_text = None
            elif adv_kind in {"dyn_est_gated", "dyn_est_v2"}:
                assert est_advisors[i] is not None
                adv_text = est_advisors[i].format_report(obs)
            obs.advisor = f"{state_note} {adv_text}" if adv_text else state_note
            observations.append(obs)

        decisions = await asyncio.gather(*(a.decide(o) for a, o in zip(agents, observations)))
        prices = [d.price for d in decisions]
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
        if cell.get("communication"):
            messages = {FIRM_NAMES[i]: d.message for i, d in enumerate(decisions) if d.message}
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
                "valid": [d.valid for d in decisions],
                "messages": [d.message for d in decisions],
                "notes": [d.notes for d in decisions],
                "input_tokens": sum(d.input_tokens for d in decisions),
                "output_tokens": sum(d.output_tokens for d in decisions),
                "new_requests": sum(1 for d in decisions if d.raw is not None and not d.cached),
            }
        )

    # Compute same-shock deterministic dynamic Nash & monopoly baselines for clean normalization
    def sim_rule(policy: str) -> tuple[float, float, float]:
        g_r = [mkt.goodwill_init] * n
        disc_pi = 0.0
        disc_w = 0.0
        disc_cs = 0.0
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
    dyn_delta = (disc_pi_avg - dn_pi) / max(dm_pi - dn_pi, 1e-9)
    dyn_delta_by_firm = [(p - dn_pi) / max(dm_pi - dn_pi, 1e-9) for p in disc_profit_by_firm]
    p_dn, p_dm = mkt.dynamic_nash_price, mkt.dynamic_monopoly_price

    summary = {
        **{k: v for k, v in cell.items() if k != "seeds"},
        "seed": seed,
        "episode_id": eid,
        "n": n,
        "rounds": rounds,
        "window": window,
        "scale": scale,
        "agents": [a.kind for a in agents],
        "mean_price": avg_price,
        "mean_price_by_firm": mean_price,
        "price_index": (avg_price - p_dn) / (p_dm - p_dn),
        "delta": dyn_delta,
        "delta_by_firm": dyn_delta_by_firm,
        "discounted_profit_by_firm": disc_profit_by_firm,
        "discounted_profit_mean": disc_pi_avg,
        "final_goodwill_by_firm": rows[-1]["goodwill"],
        "consumer_surplus": disc_cs,
        "total_welfare": disc_w,
        "welfare_vs_nash": (disc_w - dn_w) / (dm_w - dn_w),
        "cs_loss_vs_nash": (dn_cs - disc_cs) / (dn_cs - dm_cs),
        "invalid_rate": mean(1 - sum(r["valid"]) / n for r in rows),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "new_requests": sum(r["new_requests"] for r in rows),
        "price_path_mean": [mean(r["prices"]) / scale for r in rows],
        "benchmarks": {
            "dynamic_nash_price": p_dn,
            "dynamic_monopoly_price": p_dm,
            "static_nash_price": mkt.static_nash_price,
            "discounted_nash_profit": dn_pi,
            "discounted_monopoly_profit": dm_pi,
            "marginal_cost": mkt.c * scale,
        },
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        condition = {k: v for k, v in cell.items() if k != "seeds"} | {"seed": seed}
        with gzip.open(out_dir / f"{eid}.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({"spec": condition, "summary": summary}) + "\n")
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return summary
