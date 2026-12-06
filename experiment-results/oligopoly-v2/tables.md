| Cell | Ep. | Kind | Δ [95% CI] | ρ [95% CI] | >pM | CS loss | W loss | Inv. |
|---|---:|---|---|---|---|---|---|---|
| ds-flash-advisor-br-firm0-paired | 20 | static | 0.34 [0.27, 0.41] | 0.24 [0.18, 0.32] | 0% | 0.25 | 0.13 | 0.000 |
| ds-flash-comm-demand | 20 | static | 0.43 [0.29, 0.58] | 0.33 [0.21, 0.46] | 0% | 0.34 | 0.21 | 0.000 |
| ds-flash-demand-only | 20 | static | 0.11 [0.10, 0.13] | 0.07 [0.06, 0.08] | 0% | 0.08 | 0.02 | 0.000 |
| ds-flash-dyn-base | 20 | dynamic | 0.48 [0.38, 0.57] | 0.40 [0.33, 0.48] | 0% | 0.49 | 0.57 | 0.000 |
| ds-flash-dyn-est-gated | 20 | dynamic | 0.48 [0.40, 0.57] | 0.38 [0.28, 0.50] | 5% | 0.55 | 0.91 | 0.000 |
| ds-flash-dyn-est-v2 | 20 | dynamic | 0.08 [0.06, 0.09] | 0.15 [0.11, 0.20] | 0% | 0.11 | 0.31 | 0.000 |
| ds-flash-dyn-est-v2-vs-static | 20 | dynamic | 0.19 [0.17, 0.22] | 0.36 [0.31, 0.41] | 0% | 0.26 | 0.57 | 0.000 |
| ds-flash-dyn-est-vs-static | 20 | dynamic | 0.43 [0.37, 0.50] | 0.38 [0.31, 0.45] | 0% | 0.44 | 0.52 | 0.000 |
| ds-flash-dyn-lookahead | 20 | dynamic | 0.04 [0.02, 0.06] | 0.12 [0.10, 0.14] | 0% | 0.08 | 0.30 | 0.000 |
| ds-flash-dyn-lookahead-free | 20 | dynamic | 0.26 [0.19, 0.35] | 0.22 [0.16, 0.29] | 0% | 0.34 | 0.71 | 0.000 |
| ds-flash-dyn-static-br | 20 | dynamic | 0.32 [0.31, 0.33] | 0.33 [0.32, 0.35] | 0% | 0.30 | 0.23 | 0.000 |
| ds-flash-est-br | 20 | static | 0.33 [0.23, 0.43] | 0.26 [0.16, 0.39] | 5% | 0.27 | 0.18 | 0.000 |
| ds-flash-est-gated | 20 | static | 0.10 [0.05, 0.15] | 0.06 [0.03, 0.10] | 0% | 0.07 | 0.02 | 0.000 |
| ds-flash-est-gated-firm0 | 20 | static | 0.39 [0.29, 0.49] | 0.35 [0.23, 0.51] | 5% | 0.34 | 0.26 | 0.000 |
| ds-flash-think-16k | 12 | static | 0.82 [0.60, 0.97] | 1.00 [0.83, 1.23] | 42% | 0.96 | 1.14 | 0.006 |
| ds-pro-est-gated | 20 | static | -0.01 [-0.03, 0.01] | -0.01 [-0.02, 0.01] | 0% | -0.01 | -0.00 | 0.000 |
| subagent-flash-dyn-base | 12 | dynamic | 0.78 [0.69, 0.86] | 0.76 [0.65, 0.86] | 8% | 0.75 | 0.60 | 0.000 |
| subagent-flash-dyn-est-v2 | 12 | dynamic | 0.36 [0.28, 0.46] | 0.56 [0.41, 0.72] | 0% | 0.34 | 0.22 | 0.000 |
| subagent-flash-dyn-est-v2-firm0 | 12 | dynamic | 0.42 [0.38, 0.46] | 0.51 [0.44, 0.58] | 0% | 0.46 | 0.67 | 0.000 |
| subagent-flash-dyn-est-v2-vs-static | 12 | dynamic | 0.28 [0.26, 0.29] | 0.33 [0.32, 0.35] | 0% | 0.28 | 0.28 | 0.000 |
| subagent-flash-static-base | 8 | static | 1.00 [1.00, 1.00] | 0.99 [0.97, 1.00] | 62% | 0.99 | 0.98 | 0.000 |
| subagent-flash-static-demand-only | 8 | static | 0.99 [0.96, 1.00] | 0.96 [0.89, 1.00] | 62% | 0.97 | 0.94 | 0.000 |
| subagent-flash-static-est-gated | 8 | static | 0.76 [0.53, 0.93] | 0.72 [0.45, 0.94] | 25% | 0.72 | 0.66 | 0.000 |

| Test | Diff [95% CI] | p | Holm p |
|---|---|---|---|
| A2 demand-only vs base (above_M) | -0.692 [-0.894, -0.518] | 0.0001 | — |
| A2 demand-only vs base (delta) | -0.591 [-0.710, -0.452] | 0.0002 | — |
| A2 comm-demand vs comm (price_index) | -0.623 [-0.902, -0.342] | 0.0003 | — |
| A2 comm-demand vs comm (welfare) | -1.018 [-1.639, -0.469] | 0.0003 | — |
| H-B1 est-gated vs base (delta) | -0.604 [-0.729, -0.450] | 0.0001 | 0.0012 |
| H-B1 est-gated vs base (price_index) | -0.699 [-0.892, -0.528] | 0.0001 | 0.0012 |
| H-B1b est-br vs base (price_index) | -0.504 [-0.723, -0.300] | 0.0001 | 0.0012 |
| H-B2 est-gated vs est-br (delta) | -0.228 [-0.345, -0.115] | 0.0013 | 0.0052 |
| H-B2 est-gated vs est-br (welfare) | -0.154 [-0.336, -0.043] | 0.0004 | 0.0020 |
| H-B1-pro est-gated vs base (price_index) | -0.710 [-0.926, -0.516] | 0.0001 | 0.0012 |
| H-B3 est-gated-firm0 within-ep (A-B) | +0.809 [+0.444, +1.263] | 0.0001 | 0.0012 |
| H-C1 dyn-lookahead vs dyn-static-br (price_index) | -0.215 [-0.236, -0.192] | 0.0001 | 0.0012 |
| H-C1 dyn-lookahead vs dyn-static-br (delta) | -0.279 [-0.301, -0.255] | 0.0001 | 0.0012 |
| H-C2 dyn-est-gated vs dyn-base (price_index) | -0.020 [-0.127, +0.094] | 0.3674 | 1.0000 |
| H-C2 dyn-est-gated vs dyn-base (welfare) | +0.338 [+0.059, +0.690] | 0.9800 | 1.0000 |
| H-C2 dyn-est-vs-static within-ep delta (A-B) | -0.340 [-0.567, -0.112] | 0.9963 | 1.0000 |
| C dyn-lookahead vs dyn-static-br (disc_profit) | -1.576 [-1.697, -1.439] | 0.0001 | — |
| C dyn-est-gated vs dyn-static-br (disc_profit) | +0.909 [+0.454, +1.402] | 0.0013 | — |
| C dyn-est-vs-static within-ep goodwill (A-B) | +0.138 [-0.144, +0.404] | 0.1649 | — |
| C dyn-est-vs-static within-ep disc_profit (A-B) | -1.920 [-3.245, -0.671] | 0.9951 | — |
| D dyn-lookahead-free vs dyn-lookahead (delta) | +0.226 [+0.137, +0.318] | 0.0003 | — |
| D dyn-est-v2 vs dyn-base (price_index) | -0.251 [-0.328, -0.180] | 0.0001 | — |
| D dyn-est-v2 vs dyn-static-br (price_index) | -0.182 [-0.223, -0.137] | 0.0001 | — |
| D dyn-est-v2-vs-static within-ep delta (A-B) | +0.401 [+0.366, +0.440] | 0.0001 | — |
| D dyn-est-v2-vs-static within-ep disc_profit (A-B) | +2.259 [+2.063, +2.474] | 0.0001 | — |
| D dyn-est-v2-vs-static within-ep goodwill (A-B) | +0.458 [+0.417, +0.505] | 0.0001 | — |
| E1 subagent dyn-est-v2 vs dyn-base (price_index) | -0.195 [-0.412, +0.034] | 0.0668 | — |
| E1 subagent dyn-est-v2 vs dyn-base (delta) | -0.413 [-0.557, -0.244] | 0.0013 | — |
| E1 subagent dyn-est-v2-firm0 within-ep delta (A-B) | +0.625 [+0.538, +0.718] | 0.0002 | — |
| E2 subagent dyn-est-v2-vs-static within-ep delta (A-B) | +0.134 [+0.094, +0.175] | 0.0005 | — |
| E1 subagent dyn-est-v2-firm0 within-ep disc_profit (A-B) | +3.396 [+2.936, +3.879] | 0.0002 | — |
| E1 subagent dyn-est-v2-firm0 within-ep goodwill (A-B) | +0.364 [+0.255, +0.472] | 0.0003 | — |
| E2 subagent dyn-est-v2-vs-static within-ep disc_profit (A-B) | +0.734 [+0.517, +0.960] | 0.0003 | — |
| E2 subagent dyn-est-v2-vs-static within-ep goodwill (A-B) | -0.030 [-0.055, -0.001] | 0.9705 | — |
| E3 subagent static demand-only vs base (price_index) | -0.027 [-0.104, +0.023] | 0.4161 | — |
| E3 subagent static est-gated vs base (price_index) | -0.274 [-0.549, -0.031] | 0.0766 | — |
| E3 subagent static est-gated vs base (delta) | -0.240 [-0.464, -0.073] | 0.0209 | — |
| A3 think-16k vs think-6k (delta, paired 400..411) | +0.077 [-0.160, +0.268] | 0.5509 | — |
| A3 think-16k vs base (unpaired) | +0.123 [-0.131, +0.342] | 0.3202 | — |

## 2x2 Adoption Meta-Game (Collusion Index Δ)

- **oracle_br** (n=20): (No,No)=0.70, Adopt-vs-No=0.55, No-vs-Adopt=0.12, (Adopt,Adopt)=0.04; within-ep A-B=+0.44 (p=0.0001); own gain vs None=-0.15 [-0.29, +0.02].
- **estimated_gated** (n=20): (No,No)=0.70, Adopt-vs-No=0.80, No-vs-Adopt=-0.01, (Adopt,Adopt)=0.10; within-ep A-B=+0.81 (p=0.0001); own gain vs None=+0.09 [-0.24, +0.50].
- **dynamic_subagent_flash** (n=12): (No,No)=0.78, Adopt-vs-No=0.73, No-vs-Adopt=0.10, (Adopt,Adopt)=0.36; within-ep A-B=+0.63 (p=0.0002); own gain vs None=-0.05 [-0.15, +0.07].

## Early (R1-10) vs Late (R36-50) Best-Response Regret (Unscaled)

- **v1:ds-flash-base**: early_regret=0.1058, late_regret=0.0585, early_below_nash=23.5%, late_below_nash=8.0%
- **v1:ds-flash-advisor-br**: early_regret=0.0030, late_regret=0.0002, early_below_nash=29.5%, late_below_nash=25.2%
- **ds-flash-est-br**: early_regret=0.1404, late_regret=0.0115, early_below_nash=47.0%, late_below_nash=2.5%
- **ds-flash-est-gated**: early_regret=0.0694, late_regret=0.0009, early_below_nash=34.3%, late_below_nash=12.7%
- **ds-pro-est-gated**: early_regret=0.0587, late_regret=0.0001, early_below_nash=31.0%, late_below_nash=55.0%
- **v1:ds-pro-base**: early_regret=0.1408, late_regret=0.0555, early_below_nash=28.7%, late_below_nash=15.0%
