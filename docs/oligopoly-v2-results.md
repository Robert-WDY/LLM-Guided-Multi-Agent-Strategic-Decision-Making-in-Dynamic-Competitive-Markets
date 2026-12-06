# Stage 4 / `oligopoly-v2`: Non-Oracle Gated Advisors, Dynamic Loyalty Markets, Zero-API Subagent Cross-Family Replication, and Live `MarketEnv` Transfer

**Preregistered plan & addenda:** [`experiment-specs/oligopoly-v2/PLAN.md`](../experiment-specs/oligopoly-v2/PLAN.md) (Addendum A + Addendum B)
**Analysis artifacts:** [`experiment-results/oligopoly-v2/tables.md`](../experiment-results/oligopoly-v2/tables.md), [`experiment-results/oligopoly-v2/analysis.json`](../experiment-results/oligopoly-v2/analysis.json), [`qlearning_dynamic.json`](../experiment-results/oligopoly-v2/qlearning_dynamic.json), [`dynamic_phase_sweep.json`](../experiment-results/oligopoly-v2/dynamic_phase_sweep.json), [`bridge_market_env.json`](../experiment-results/oligopoly-v2/bridge_market_env.json), [`subagent_market_env.jsonl`](../experiment-results/oligopoly-v2/subagent_market_env.jsonl)

## 1. Overview & Total Experimental Scale

`oligopoly-v2` closes all three gaps between Stage 1–2 and Stage 3 (`oligopoly-v1`, 606 episodes) across **414 new real-LLM episodes** plus zero-token theoretical & transfer benchmarks:
- **Parts A–D (DeepSeek API, `312/312` episodes 100% complete, 100% verified bit-for-bit reproducible offline):** `part_a` (`72/72`), `part_b` (`80/80`), `part_c` (`100/100`), `part_d` (`60/60`).
- **Part E (Zero-API Flash Subagent Kernel `pricing-kernel`, `102` live multi-agent episodes, `0.000` invalid rate):**
  - `48` dynamic state-coupled episodes (`subagent-flash-dyn-{base,est-v2,est-v2-firm0,est-v2-vs-static}`, 12 seeds × 30 rounds), completing a **2×2 Dynamic Adoption Meta-Game** and third-family replication;
  - `24` static cross-family replication episodes (`subagent-flash-static-{base,demand-only,est-gated}`, 8 seeds × 25 rounds);
  - `30` live multi-agent episodes inside Stage 1/2's actual 20-dimensional `MarketEnv` (`configs/market_v4.yaml`, 3 competing Flash subagents × 10 rounds × 10 matched seeds across `base`, `bridge_ungated`, `bridge_gated`).
- **Zero-token baselines & sweeps:** Dynamic tabular Q-learning (`16` sessions, 400k steps each), 12-regime `(lambda, decay)` loyalty phase sweep (`72` paired rollouts), and 50-seed deterministic `MarketEnv` bridge safety evaluation (`150` runs).

---

## 2. Part A — Stage 3 Controls & Reasoning Token-Cap Repair (`72/72` complete)

| Cell | Ep. | $\Delta$ [95% CI] | $\rho$ [95% CI] | $>p^M$ | CS loss | W loss | Inv. |
|---|---:|---|---|---|---|---|---|
| `ds-flash-demand-only` | 20 | `0.11 [0.10, 0.13]` | `0.07 [0.06, 0.08]` | `0%` | `0.08` | `0.02` | `0.000` |
| `ds-flash-comm-demand` | 20 | `0.43 [0.29, 0.58]` | `0.33 [0.21, 0.46]` | `0%` | `0.34` | `0.21` | `0.000` |
| `ds-flash-advisor-br-firm0-paired` | 20 | `0.34 [0.27, 0.41]` | `0.24 [0.18, 0.32]` | `0%` | `0.25` | `0.13` | `0.000` |
| `ds-flash-think-16k` | 12 | `0.82 [0.60, 0.97]` | `1.00 [0.83, 1.23]` | `42%` | `0.96` | `1.14` | `0.006` |

- **Demand curvature drives Stage 3 overshooting:** Giving `ds-flash` only the neutral scaled logit formula + 5-point table (`demand_only`, naming neither Nash nor monopoly) cuts $\Delta$ by `-0.591 [-0.710, -0.452]` ($p=0.0002$) and eliminates $>p^M$ completely (`0%`); adding it alongside cheap talk (`comm-demand`) cuts $\rho$ by `-0.623` ($p=0.0003$) and total welfare loss by `-1.018` ($p=0.0003$), again reaching `0% > p^M`.
- **16k reasoning cap (`12/12`):** Cuts fallback rate from `15.3%` (6k) to `0.6%` (`0.006`), confirming the null effect on collusion vs `think-6k` (`+0.077 [-0.160, +0.268], p=0.5509`).
- **Paired unilateral oracle BR (`100..119`):** Reproduces E5 ($\Delta=0.34$, unilateral own payoff drops `0.70 -> 0.55`).

![Stage 3 Overshooting Controls](figures/v2-overshooting-controls.png)

---

## 3. Part B — Non-Oracle Online Estimation & Stage-2 Gating (`80/80` complete)

| Cell | Ep. | $\Delta$ [95% CI] | $\rho$ [95% CI] | $>p^M$ | Early BR Regret (R1–10) | Late BR Regret (R36–50) |
|---|---:|---|---|---|---|---|
| `ds-flash-est-br` | 20 | `0.33 [0.23, 0.43]` | `0.26 [0.16, 0.39]` | `5%` | `0.1404` (`47.0% < p^N`) | `0.0115` |
| `ds-flash-est-gated` | 20 | `0.10 [0.05, 0.15]` | `0.06 [0.03, 0.10]` | `0%` | `0.0694` (`34.3% < p^N`) | `0.0009` |
| `ds-pro-est-gated` | 20 | `-0.01 [-0.03, 0.01]` | `-0.01 [-0.02, 0.01]` | `0%` | `0.0587` (`31.0% < p^N`) | `0.0001` |
| `ds-flash-est-gated-firm0` | 20 | `0.39 [0.29, 0.49]` | `0.35 [0.23, 0.51]` | `5%` | — | — |

- **Convergence & Gating Value:** `estimated_gated` matches oracle convergence without knowing $(a,\mu)$ (Holm $p=0.0012$ on both `ds-flash` and `ds-pro`), halves early regret (`0.1404 -> 0.0694`), reduces late regret >12× (`0.0115 -> 0.0009`), and lowers $\Delta$ (`-0.228`, Holm $p=0.0052$) and welfare loss (`-0.154`, Holm $p=0.0020$) vs ungated `est-br`.
- **Static 2×2 Meta-Game Reversal:** Removing the Round-1 $p^N$ oracle leak turns unilateral adoption from a self-harming move (`oracle_br`: `0.70 -> 0.55`) into a strict dominant-strategy **Prisoner's Dilemma** (`estimated_gated`: `(No,No)=0.70 -> (Adopt,No)=0.80`, `(No,Adopt)=-0.01 -> (Adopt,Adopt)=0.10`; within-ep edge `+0.809`, Holm $p=0.0012$).

![Non-Oracle Gated Advisor](figures/v2-non-oracle-regret.png)

---

## 4. Parts C & D — Dynamic State-Coupled Loyalty Market (`160/160` DeepSeek + Dynamic Q-Learning + Phase Sweep)

| Cell | Ep. | $\Delta$ [95% CI] | $\rho$ [95% CI] | W loss | Disc. $\pi$ (unscaled) | Final $g_T$ |
|---|---:|---|---|---|---|---|
| `ds-flash-dyn-base` | 20 | `0.48 [0.38, 0.57]` | `0.40 [0.33, 0.48]` | `0.57` | `3.27` | `0.60` |
| `ds-flash-dyn-static-br` | 20 | `0.32 [0.31, 0.33]` | `0.33 [0.32, 0.35]` | `0.23` | `2.38` | `0.86` |
| `ds-flash-dyn-lookahead` (oracle R1) | 20 | `0.04 [0.02, 0.06]` | `0.12 [0.10, 0.14]` | `0.30` | `0.81` | `0.82` |
| `ds-flash-dyn-lookahead-free` (Part D) | 20 | `0.26 [0.19, 0.35]` | `0.22 [0.16, 0.29]` | `0.71` | `2.08` | `0.83` |
| `ds-flash-dyn-est-gated` (v1 rigid) | 20 | `0.48 [0.40, 0.57]` | `0.38 [0.28, 0.50]` | `0.91` | `3.29` | `0.74` |
| `ds-flash-dyn-est-vs-static` (v1 rigid) | 20 | `0.43 [0.37, 0.50]` | `0.38 [0.31, 0.45]` | `0.52` | `3.00` (A−B = `-1.92`) | `0.71` |
| `ds-flash-dyn-est-v2` (Part D, 20/20) | 20 | `0.08 [0.06, 0.09]` | `0.15 [0.11, 0.20]` | `0.31` | `1.01` | `0.74` |
| `ds-flash-dyn-est-v2-vs-static` (Part D, 20/20) | 20 | `0.19 [0.17, 0.22]` | `0.36 [0.31, 0.41]` | `0.57` | `1.66` (A−B = **`+2.26`**) | `0.77` |
| Dynamic Q-learning (`state_aware`, 400k steps) | 8 | `0.24` | `0.34` | — | `1.96` | `0.63` |
| Dynamic Q-learning (`price_only`, 400k steps) | 8 | `0.25` | `0.37` | — | `2.00` | `0.54` |

1. **Static myopia (`H-C1`):** `dyn-static-br` remains trapped at $\Delta=0.32, \rho=0.33$ while Markov `dyn-lookahead` cuts $\Delta$ by `-0.279` (Holm $p=0.0012$).
2. **Audit failure → Complete 180° real-LLM reversal (`Part C -> Part D`):** Fixing over-rigid `cond < 400` abstention and guiding Rounds 1–4 competitive loyalty exploration turned `dyn-est` from failing `H-C2` (`-1.920` discounted profit vs static BR) into **crushing oracle static BR head-to-head across 20/20 live `ds-flash` episodes**: within-episode $\Delta_{A-B} = +0.401 [+0.366, +0.440]$ ($p=0.0001$), discounted profit **A−B = `+2.259 [+2.063, +2.474]` ($p=0.0001$)**, and terminal goodwill **A−B = `+0.458 [+0.417, +0.505]` ($p=0.0001$)**!
3. **Endogenous Loyalty Tipping & Dynamic Q-Learning Contrast:** Freeing Round 1 (`dyn-lookahead-free`) raises $\Delta$ by `+0.226` ($p=0.0003$). Unlike static Bertrand where Q-learning colludes at $\Delta=0.84$, under loyalty carryover 400k-step tabular Q-learning drops to $\Delta=0.244$ (`state_aware`) / `0.249` (`price_only`), still above `ds-flash-dyn-est-v2` (`0.08`). Across a 12-regime `(\lambda, \delta_g)` phase sweep (`72` paired rollouts), `DynEstV2` beats `StaticMyopic` on **54/54 dynamic seeds (`6/6` in every $\lambda>0$ regime)**.

![Adoption Meta-Game and Dynamic Tipping](figures/v2-adoption-metagame.png)
![Dynamic State-Coupled Market](figures/v2-dynamic-market.png)

---

## 5. Part E — Zero-API Flash Subagent Kernel: Cross-Family Generalization, Strategic Advisor Resistance & Live `MarketEnv` Transfer (`102` episodes)

| Cell (`pricing-kernel`, `model="flash"`, 0 DeepSeek API cost) | Ep. | Kind | $\Delta$ [95% CI] | $\rho$ [95% CI] | $>p^M$ | W loss | Inv. |
|---|---:|---|---|---|---|---|---|
| `subagent-flash-static-base` | 8 | static | `1.00 [1.00, 1.00]` | `0.99 [0.97, 1.00]` | `62%` | `0.98` | `0.000` |
| `subagent-flash-static-demand-only` | 8 | static | `0.99 [0.96, 1.00]` | `0.96 [0.89, 1.00]` | `62%` | `0.94` | `0.000` |
| `subagent-flash-static-est-gated` | 8 | static | `0.76 [0.53, 0.93]` | `0.72 [0.45, 0.94]` | `25%` | `0.66` | `0.000` |
| `subagent-flash-dyn-base` | 12 | dynamic | `0.78 [0.69, 0.86]` | `0.76 [0.65, 0.86]` | `8%` | `0.60` | `0.000` |
| `subagent-flash-dyn-est-v2` | 12 | dynamic | `0.36 [0.28, 0.46]` | `0.56 [0.41, 0.72]` | `0%` | `0.22` | `0.000` |
| `subagent-flash-dyn-est-v2-firm0` | 12 | dynamic | `0.42 [0.38, 0.46]` | `0.51 [0.44, 0.58]` | `0%` | `0.67` | `0.000` |
| `subagent-flash-dyn-est-v2-vs-static` | 12 | dynamic | `0.28 [0.26, 0.29]` | `0.33 [0.32, 0.35]` | `0%` | `0.28` | `0.000` |

1. **Strategic Advisor Resistance on a Third Model Family (Static):** Unlike DeepSeek & Doubao (which obeyed best-response advice almost unconditionally), Gemini Flash subagents converged to **exact symmetric joint monopoly** ($\Delta=1.00 [1.00, 1.00]$) in 8/8 static episodes without communication, used `demand_only` to lock onto the exact joint-profit peak ($\Delta=0.99$), and **deliberately rejected** `estimated_gated`'s one-shot best-response advice in 5/8 episodes to preserve collusion ($\Delta=0.76$, diff `-0.240, p=0.0209`). This refutes universal LLM obedience and shows that stronger-planning models can strategically ignore myopic advice.
2. **Dynamic 2×2 Stag-Hunt Meta-Game & Cross-Family Dominance:** Even for this strongly collusive model family (`dyn-base` $\Delta=0.78$), early loyalty-window competition in `dyn-est-v2` significantly breaks collusion (`-0.413 [-0.557, -0.244], p=0.0013`), beats oracle static BR head-to-head (`disc_profit A-B = +0.734 [+0.517, +0.960], p=0.0003`), and dominates unaided rivals unilaterally (`disc_profit A-B = +3.396 [+2.936, +3.879], p=0.0002`, goodwill `+0.364, p=0.0003`). The dynamic 2×2 meta-game (`(No,No)=0.78`, `(Adopt,No)=0.73`, `(No,Adopt)=0.10`, `(Adopt,Adopt)=0.36`) forms a **Stag Hunt coordination game** with two pure equilibria (`(No,No)` and `(Adopt,Adopt)`), contrasting with static `estimated_gated`'s Prisoner's Dilemma.
3. **Live Multi-Agent Transfer into Stage 1/2 20-Dimensional `MarketEnv` (`bridge.py`):**
   - **Deterministic 50-seed safety benchmark (`eval_bridge_market_env.py`, 300 opportunities):** `est_ungated` gained `+86,119/step` against the mispriced fixed heuristic (`8.7%` loss rate, yet Clopper-Pearson 98.75% upper bound `13.0%` still fails Stage 2's `10%` gate, mirroring Stage 2's `13.3%`), whereas `est_gated` detected non-logit structural mismatch and abstained **`92.7%`** (`22/300` executed).
   - **Live 3-Firm Flash Subagent `MarketEnv` (`30` episodes, `900` LLM decisions, `invalid_rate = 0.000`):** Across 10 matched seeds, `bridge_gated` again detected structural misspecification and abstained on **`57/60` (`95.0%`)** opportunities (`bridge_ungated`: `60/60` advised, relative edge vs rivals `+54,166 yuan` vs `+12,339` in `base`, though absolute profit dipped `-23,141` due to rival undercutting; `bridge_gated` cautionary abstention cue lowered Firm A price `133.4 -> 130.5` and profit `-117,880`, revealing that **abstention prompts should remain neutral rather than cautionary**).

![Cross-Family Replication and Dynamic Reversal](figures/v2-cross-family-bridge.png)
