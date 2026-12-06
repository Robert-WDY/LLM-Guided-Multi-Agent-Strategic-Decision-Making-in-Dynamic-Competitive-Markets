# Stage 4 / `oligopoly-v2`: Non-Oracle Game-Theoretic Advisors, Stage 3 Mechanism Controls, and Dynamic State-Coupled Competition

**Preregistered plan:** [`experiment-specs/oligopoly-v2/PLAN.md`](../experiment-specs/oligopoly-v2/PLAN.md) (including Addendum A)
**Analysis artifacts:** [`experiment-results/oligopoly-v2/tables.md`](../experiment-results/oligopoly-v2/tables.md), [`experiment-results/oligopoly-v2/analysis.json`](../experiment-results/oligopoly-v2/analysis.json)

## 1. Motivation & Unification of Stages 1–4

`oligopoly-v1` (Stage 3, 606 episodes) left three methodological and substantive gaps along the thesis mainline:
1. **Unresolved controls in the static logit-Bertrand study:** Unilateral advisor adoption (`E5`) used separate seeds (`500..519`) from `E1` (`100..119`); reasoning mode (`6,000` token cap) hit a `15.3%` fallback rate (`112/133` empty replies at cap); and it remained unclear whether cheap talk and cooperative personas overshot $p^M$ from ignorance of demand curvature or communication lock-in.
2. **Oracle vs. learned advisor gap:** Stage 3 advisors were exact demand oracles, whereas Stage 2 showed that an uncalibrated black-box forecast advisor in the dynamic fresh-food `MarketEnv` failed its deployment loss-rate gate. There was no bridge testing **online econometric estimation + Stage-2-style uncertainty gating** (`abstention`).
3. **Statelessness of Stage 3:** Unlike Stage 1/2's persistent state (`MarketEnv`), Calvano's static logit-Bertrand market had no inter-temporal state carryover or stochastic demand shocks, preventing any dynamic vs. static horizon trade-off.

`oligopoly-v2` closes all three gaps with **287 new real-LLM episodes** (`25,046,175` tokens sent across Parts A–D before the DeepSeek API balance exhausted; `ds-flash-think-16k` stopped at `11/12`, `ds-flash-dyn-est-v2` at `16/20`, and `ds-flash-dyn-est-v2-vs-static` was covered by a 20-seed deterministic ablation) plus offline replay verification (`0` network calls).

---

## 2. Part A — Stage 3 Mechanism Controls (`71/72` episodes)

| Cell | Ep. | $\Delta$ [95% CI] | $\rho$ [95% CI] | $>p^M$ | CS loss | W loss | Inv. |
|---|---:|---|---|---|---|---|---|
| `ds-flash-demand-only` | 20 | `0.11 [0.10, 0.13]` | `0.07 [0.06, 0.08]` | `0%` | `0.08` | `0.02` | `0.000` |
| `ds-flash-comm-demand` | 20 | `0.43 [0.29, 0.58]` | `0.33 [0.21, 0.46]` | `0%` | `0.34` | `0.21` | `0.000` |
| `ds-flash-advisor-br-firm0-paired` | 20 | `0.34 [0.27, 0.41]` | `0.24 [0.18, 0.32]` | `0%` | `0.25` | `0.13` | `0.000` |
| `ds-flash-think-16k` | 11 | `0.82 [0.57, 0.98]` | `1.03 [0.84, 1.28]` | `45%` | `0.97` | `1.20` | `0.002` |

- **Demand curvature explains overshooting above $p^M$:** Giving `ds-flash` only the scaled demand equation and a neutral 5-point profit table (`demand_only`, naming neither Nash nor monopoly) cuts $\Delta$ by `-0.591 [-0.710, -0.452]` ($p=0.0002$) and eliminates monopoly-overshooting completely (`0%` vs `45%` in `think-16k`, and `above_M` diff `-0.692 [-0.894, -0.518], p=0.0001`). Adding neutral demand structure alongside cheap talk (`comm-demand`) cuts $\rho$ by `-0.623 [-0.902, -0.342]` ($p=0.0003$) and total welfare loss by `-1.018 [-1.639, -0.469]` ($p=0.0003$), dropping $>p^M$ from `25%` to `0%`.
- **Reasoning token-cap fix (`think-16k`):** Raising `max_tokens` from `6,000` to `16,384` reduced the invalid/fallback rate from `0.153` to `0.002` across `11/12` completed episodes (stopped at seed `403` by DeepSeek API balance `402`). Paired comparison against `think-6k` on seeds `400..411` confirms the null effect on collusion ($\Delta$ diff `+0.030 [-0.221, +0.209], p=0.8486`).
- **Paired unilateral oracle BR (`advisor-br-firm0-paired` on seeds `100..119`):** Confirms the `v1` E5 finding with matched price-scale sequences ($\Delta = 0.34$ overall; own gain vs `(No, No)` is negative, `mean = -0.15 [-0.29, +0.02]`).

![Stage 3 Overshooting Controls](figures/v2-overshooting-controls.png)

---

## 3. Part B — Non-Oracle Online Estimation & Stage-2 Uncertainty Gating (`80/80` episodes)

`src/game_theory_agent/oligopoly/advisor.py` replaces the exact oracle with `OnlineLogitEstimator` (scale-invariant bounded nonlinear least squares over $(\tilde{a}/c, \mu/c)$ on a trailing `window=60` of own prices, rival prices, and own quantities) and `EstimatedAdvisor`:
- **`estimated_br` (`gated=False`):** Outputs point-estimate best responses immediately once minimally fitted.
- **`estimated_gated` (`gated=True`):** Applies a Stage-2-style abstention gate requiring identifiability (Jacobi condition check), relative standard error $\text{rel\_se}(\mu) \le 0.40$, and positive lower confidence bound on expected gain (`gain_lcb > 0`).
- **Cross-stage bridge (`src/game_theory_agent/oligopoly/bridge.py`):** Connects `game_theory_agent.belief.ledger.classify_price_direction`, `MarketState` projection (`observation_from_market_states`, enforcing public/private boundary rules), and `evaluate_on_market_env` into the exact same advisor pipeline.

| Cell | Ep. | $\Delta$ [95% CI] | $\rho$ [95% CI] | $>p^M$ | Early BR Regret (R1–10) | Late BR Regret (R36–50) |
|---|---:|---|---|---|---|---|
| `ds-flash-est-br` | 20 | `0.33 [0.23, 0.43]` | `0.26 [0.16, 0.39]` | `5%` | `0.1404` (`47.0% < p^N`) | `0.0115` |
| `ds-flash-est-gated` | 20 | `0.10 [0.05, 0.15]` | `0.06 [0.03, 0.10]` | `0%` | `0.0694` (`34.3% < p^N`) | `0.0009` |
| `ds-pro-est-gated` | 20 | `-0.01 [-0.03, 0.01]` | `-0.01 [-0.02, 0.01]` | `0%` | `0.0587` (`31.0% < p^N`) | `0.0001` |
| `ds-flash-est-gated-firm0` | 20 | `0.39 [0.29, 0.49]` | `0.35 [0.23, 0.51]` | `5%` | — | — |

- **H-B1 / H-B1-pro:** Without knowing true demand parameters, `estimated_gated` cuts $\Delta$ by `-0.604 [-0.729, -0.450]` (Holm $p=0.0012$) on `ds-flash` and $\rho$ by `-0.710 [-0.926, -0.516]` (Holm $p=0.0012$) on `ds-pro` (`-0.01`, indistinguishable from exact Nash).
- **H-B2 (Gating value):** Adding Stage-2-style abstention cuts un-gated early-round regret in half (`0.1404 -> 0.0694`) and late regret by over 12× (`0.0115 -> 0.0009`), significantly reducing $\Delta$ (`-0.228 [-0.345, -0.115]`, Holm $p=0.0052$) and welfare loss (`-0.154 [-0.336, -0.043]`, Holm $p=0.0020`).
- **H-B3 & 2×2 Meta-Game flip:** In `ds-flash-est-gated-firm0`, Firm A out-earns Firm B within episodes by `+0.809 [+0.444, +1.263]` ($p=0.0001$, Holm $p=0.0012$). Crucially, unlike the oracle advisor (which leaks $p^N$ in Round 1 and lowers the unilateral adopter's own payoff from `0.70` to `0.55`), the blind `estimated_gated` advisor avoids triggering an immediate Nash war in Round 1 and **increases** the unilateral adopter's index (`(No,No)=0.70 -> (Adopt,No)=0.80`, `(No,Adopt)=-0.01 -> (Adopt,Adopt)=0.10`), turning advisor adoption into a strict dominant-strategy Prisoner's Dilemma that collapses industry margins (`0.70 -> 0.10`).

![Non-Oracle Gated Advisor and Meta-Game](figures/v2-non-oracle-regret.png)
![Adoption Meta-Game and Dynamic Tipping](figures/v2-adoption-metagame.png)

---

## 4. Parts C & D — Dynamic State-Coupled Market (`136` LLM episodes + deterministic ablation)

`src/game_theory_agent/oligopoly/dynamic.py` introduces `DynamicLogitMarket`, coupling periods through **customer loyalty / goodwill** $g_{i,t} \in [0,1]$ ($\lambda=1.0, \delta_g=0.35, \kappa=2.0, g_0=0.5$, deterministic seeded shocks `shock_sd=0.08`, discount $\gamma=0.90$):

| Cell | Ep. | $\Delta$ [95% CI] | $\rho$ [95% CI] | W loss | Disc. $\pi$ (unscaled) | Final $g_T$ |
|---|---:|---|---|---|---|---|
| `ds-flash-dyn-base` | 20 | `0.48 [0.38, 0.57]` | `0.40 [0.33, 0.48]` | `0.57` | `3.27 [2.76, 3.84]` | `0.60` |
| `ds-flash-dyn-static-br` | 20 | `0.32 [0.31, 0.33]` | `0.33 [0.32, 0.35]` | `0.23` | `2.38 [2.33, 2.43]` | `0.86` |
| `ds-flash-dyn-lookahead` (oracle R1) | 20 | `0.04 [0.02, 0.06]` | `0.12 [0.10, 0.14]` | `0.30` | `0.81 [0.70, 0.94]` | `0.82` |
| `ds-flash-dyn-lookahead-free` (Part D) | 20 | `0.26 [0.19, 0.35]` | `0.22 [0.16, 0.29]` | `0.71` | `2.08 [1.65, 2.55]` | `0.83` |
| `ds-flash-dyn-est-gated` (v1 rigid) | 20 | `0.48 [0.40, 0.57]` | `0.38 [0.28, 0.50]` | `0.91` | `3.29 [2.82, 3.76]` | `0.74` |
| `ds-flash-dyn-est-v2` (Part D, relaxed+probe) | 16 | `0.07 [0.06, 0.09]` | `0.16 [0.11, 0.21]` | `0.32` | `1.00 [0.93, 1.08]` | `0.73` |
| `ds-flash-dyn-est-vs-static` | 20 | `0.43 [0.37, 0.50]` | `0.38 [0.31, 0.45]` | `0.52` | `3.00 [2.66, 3.40]` | `0.71` |

Key findings from the preregistered cycle (**Part C → Audit → Addendum A Part D**):
1. **Static myopia traps firms above Dynamic Nash (`H-C1`):** Because myopic static best response ignores future loyalty investment incentives, `dyn-static-br` locks onto $\rho=0.33, \Delta=0.32$, whereas Markov `dyn-lookahead` cuts $\Delta$ by `-0.279 [-0.301, -0.255]` (Holm $p=0.0012$) and $\rho$ by `-0.215 [-0.236, -0.192]` (Holm $p=0.0012$).
2. **Audit Failure Diagnosis (`H-C2` negative result):** In Part C, `dyn-est-gated` failed to move `dyn-base` ($\rho$ diff `-0.020, Holm p=1.0000`) and lost head-to-head discounted profit against `dyn-static-br` (`-1.920 [-3.245, -0.671]`). Root-cause forensics uncovered **two engineering/design causes**: (i) an over-strict Jacobian condition threshold (`cond < 400`) rejected accurate 3-parameter `(a_tilde, mu, lam)` fits (`se_mu = 0.005`), forcing prolonged passive abstention; and (ii) `dyn-static-br` received the exact Round-1 Nash price oracle while `dyn-est-gated` started blind and lost early goodwill during Rounds 1–4.
3. **Addendum A Follow-ups (`Part D`):**
   - **Endogenous Loyalty Tipping (`dyn-lookahead-free` vs `dyn-lookahead`):** Removing the Round-1 Dynamic Nash anchor increases $\Delta$ by `+0.226 [+0.137, +0.318]` ($p=0.0003$), proving that early asymmetric pricing tips loyalty trajectories into persistent divergence even under exact Markov optimization.
   - **Active Loyalty-Window Repair (`dyn-est-v2`):** Relaxing the over-rigid condition threshold (`strict_cond=False`) and guiding active competitive probing in Rounds 1–4 restored convergence across all `16/20` funded episodes ($\Delta = 0.07 [0.06, 0.09]$, $\rho = 0.16 [0.11, 0.21]$, `0%` above monopoly; vs `dyn-base` $\rho$ diff `-0.258 [-0.346, -0.181]`, $p=0.0001$; vs `dyn-static-br` $\rho$ diff `-0.171 [-0.221, -0.116]`, $p=0.0002$).
   - **Symmetric & asymmetric-start deterministic ablations (20 seeds each):** Under matched neutral starts (`fair_r1`), `DynEstV2` captures terminal loyalty `1.000` vs `0.782` for `StaticMyopic` and achieves mean discounted profit `3.069` vs `0.963` (`20/20` seeds). Even when granting `StaticMyopic` the Round-1 static Nash oracle (`r1_oracle_for_static`), `DynEstV2`'s early competitive probing still wins `20/20` seeds (`3.232` vs `0.828`, terminal loyalty `1.000` vs `0.606`).

![Dynamic State-Coupled Market](figures/v2-dynamic-market.png)
