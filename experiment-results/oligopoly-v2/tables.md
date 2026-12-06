| Cell | Ep. | Kind | Δ [95% CI] | ρ [95% CI] | >pM | CS loss | W loss | Inv. |
|---|---:|---|---|---|---|---|---|---|
| ds-flash-advisor-br-firm0-paired | 20 | static | 0.34 [0.27, 0.41] | 0.24 [0.18, 0.32] | 0% | 0.25 | 0.13 | 0.000 |
| ds-flash-comm-demand | 20 | static | 0.43 [0.29, 0.58] | 0.33 [0.21, 0.46] | 0% | 0.34 | 0.21 | 0.000 |
| ds-flash-demand-only | 20 | static | 0.11 [0.10, 0.13] | 0.07 [0.06, 0.08] | 0% | 0.08 | 0.02 | 0.000 |
| ds-flash-dyn-base | 20 | dynamic | 0.48 [0.38, 0.57] | 0.40 [0.33, 0.48] | 0% | 0.49 | 0.57 | 0.000 |
| ds-flash-dyn-est-gated | 20 | dynamic | 0.48 [0.40, 0.57] | 0.38 [0.28, 0.50] | 5% | 0.55 | 0.91 | 0.000 |
| ds-flash-dyn-est-v2 | 16 | dynamic | 0.07 [0.06, 0.09] | 0.16 [0.11, 0.21] | 0% | 0.11 | 0.32 | 0.000 |
| ds-flash-dyn-est-vs-static | 20 | dynamic | 0.43 [0.37, 0.50] | 0.38 [0.31, 0.45] | 0% | 0.44 | 0.52 | 0.000 |
| ds-flash-dyn-lookahead | 20 | dynamic | 0.04 [0.02, 0.06] | 0.12 [0.10, 0.14] | 0% | 0.08 | 0.30 | 0.000 |
| ds-flash-dyn-lookahead-free | 20 | dynamic | 0.26 [0.19, 0.35] | 0.22 [0.16, 0.29] | 0% | 0.34 | 0.71 | 0.000 |
| ds-flash-dyn-static-br | 20 | dynamic | 0.32 [0.31, 0.33] | 0.33 [0.32, 0.35] | 0% | 0.30 | 0.23 | 0.000 |
| ds-flash-est-br | 20 | static | 0.33 [0.23, 0.43] | 0.26 [0.16, 0.39] | 5% | 0.27 | 0.18 | 0.000 |
| ds-flash-est-gated | 20 | static | 0.10 [0.05, 0.15] | 0.06 [0.03, 0.10] | 0% | 0.07 | 0.02 | 0.000 |
| ds-flash-est-gated-firm0 | 20 | static | 0.39 [0.29, 0.49] | 0.35 [0.23, 0.51] | 5% | 0.34 | 0.26 | 0.000 |
| ds-flash-think-16k | 11 | static | 0.82 [0.57, 0.98] | 1.03 [0.84, 1.28] | 45% | 0.97 | 1.20 | 0.002 |
| ds-pro-est-gated | 20 | static | -0.01 [-0.03, 0.01] | -0.01 [-0.02, 0.01] | 0% | -0.01 | -0.00 | 0.000 |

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
| D dyn-est-v2 vs dyn-base (price_index) | -0.258 [-0.346, -0.181] | 0.0001 | — |
| D dyn-est-v2 vs dyn-static-br (price_index) | -0.171 [-0.221, -0.116] | 0.0002 | — |
| A3 think-16k vs think-6k (delta, paired 400..411) | +0.030 [-0.221, +0.209] | 0.8486 | — |
| A3 think-16k vs base (unpaired) | +0.114 [-0.151, +0.338] | 0.3891 | — |

## 2x2 Adoption Meta-Game (Collusion Index Δ)

- **oracle_br** (n=20): (No,No)=0.70, Adopt-vs-No=0.55, No-vs-Adopt=0.12, (Adopt,Adopt)=0.04; within-ep A-B=+0.44 (p=0.0001); own gain vs None=-0.15 [-0.29, +0.02].
- **estimated_gated** (n=20): (No,No)=0.70, Adopt-vs-No=0.80, No-vs-Adopt=-0.01, (Adopt,Adopt)=0.10; within-ep A-B=+0.81 (p=0.0001); own gain vs None=+0.09 [-0.24, +0.50].

## Early (R1-10) vs Late (R36-50) Best-Response Regret (Unscaled)

- **v1:ds-flash-base**: early_regret=0.1058, late_regret=0.0585, early_below_nash=23.5%, late_below_nash=8.0%
- **v1:ds-flash-advisor-br**: early_regret=0.0030, late_regret=0.0002, early_below_nash=29.5%, late_below_nash=25.2%
- **ds-flash-est-br**: early_regret=0.1404, late_regret=0.0115, early_below_nash=47.0%, late_below_nash=2.5%
- **ds-flash-est-gated**: early_regret=0.0694, late_regret=0.0009, early_below_nash=34.3%, late_below_nash=12.7%
- **ds-pro-est-gated**: early_regret=0.0587, late_regret=0.0001, early_below_nash=31.0%, late_below_nash=55.0%
- **v1:ds-pro-base**: early_regret=0.1408, late_regret=0.0555, early_below_nash=28.7%, late_below_nash=15.0%
