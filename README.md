# LLM-Guided Multi-Agent Strategic Decision-Making in Dynamic Competitive Markets

本项目研究 LLM 智能体在竞争市场中如何做策略决策：它们的价格和利润离博弈论基准（一次性 Nash 均衡 / 联合垄断）有多远，人格、公开通信和博弈论顾问工具又如何改变市场结果与社会福利。

## 当前主张（v22，2026-12，统一 Stage 1–4 主线）

<!-- RESULTS-START -->
在 `oligopoly-v1`（Stage 3，606 局静态 logit-Bertrand 重复博弈）与 **`oligopoly-v2`（Stage 4，312/312 局 DeepSeek API 全量完成并离线复现 + 102 局零外部 API 成本 Flash Subagent 内核跨模型族与原生 `MarketEnv` 实测 = 414 局新实测局）** 上，系统检验了 LLM 智能体在静态、动态状态耦合与 20 维复杂市场中的行为及博弈顾问设计：

1. **基准偏离、开局锚定与 16k 推理上限修复（Stage 3 + Part A）**：4/5 个模型在无通信无顾问下将价格定在 Nash 之上（Δ = 0.38–0.70，静态 Q-learning 为 0.84）；固定第 1 轮 Nash 价后 50 轮 Δ 降至 0.21–0.29。将推理模式上限提至 16k 后（`12/12` 局），无效回复率由 `15.3%` 降至 `0.6%`，对 Δ 仍无显著影响（`0.82` vs `0.75`，配对差 `+0.077, p=0.551`）。
2. **垄断超调归因于需求曲率无知（Part A）**：仅提供缩放需求方程与中性 5 点利润表（`demand_only`，不命名 Nash/垄断）即可把 `ds-flash` 高于垄断价 $p^M$ 的比例压至 `0%`，并将 `comm` 总福利损失降低 `1.018`（$p=0.0003$）。
3. **非先知门控与静态 2×2 囚徒困境（Part B）**：`OnlineLogitEstimator` + Stage-2 不确定性弃权门控（`estimated_gated`）将前期遗憾减半（`0.1404 → 0.0694`）、后期遗憾降至 `0.0009`（`ds-pro` 为 `0.0001`），且把单边采纳 2×2 元博弈由先知泄露导致的自损（`0.70 → 0.55`）反转为严格占优囚徒困境（`0.70 → 0.80`，双边采纳落回 `0.10`）。
4. **状态耦合动态市场、180° 实测反转与动态 Q-learning 基线（Part C/D）**：在含客户忠诚度 $g_{i,t}$ 跨期耦合的 `DynamicLogitMarket` 中，静态短视最优反应陷入动态 Nash 之上（$\Delta=0.32,\rho=0.33$），而 400k 步动态表格型 Q-learning 降至 $\Delta=0.244$。修复过严雅可比条件门控并加入前 4 轮主动试探后，`ds-flash-dyn-est-v2`（`20/20` 局）收敛至 $\Delta=0.08,\rho=0.15$，并在 **20/20 局真实 LLM 头对头对抗（`ds-flash-dyn-est-v2-vs-static`）** 中实现 180° 反转——从 Part C 的净亏 `-1.920` 逆转为大胜静态先知对手 **`+2.259` 折现利润与 `+0.458` 忠诚度领先（$p=0.0001$）**；12 组 $(\lambda,\delta_g)$ 相变扫描中在全部 54/54 个动态种子胜出。
5. **零 API Flash Subagent 决策内核、战略性顾问抗拒与 20 维 `MarketEnv` 实时迁移（Part E）**：
   - 在第三模型族（Gemini Flash Subagent 内核，零外部 API 成本）上，静态基准 8/8 局收敛至精确联合垄断（$\Delta=1.00$），并首次观察到**战略性顾问抗拒**——智能体在 5/8 局 `est_gated` 中主动拒绝单期最优反应建议以维持垄断合谋（$\Delta=0.76$）；
   - 动态市场中 `dyn-est-v2` 仍显著打破该模型族的合谋（$\Delta: 0.78 \to 0.36, p=0.0013$），头对头胜过静态先知（`+0.734, p=0.0003`）并单边大胜无顾问对手（`+3.396, p=0.0002`），构成 **Stag Hunt 双均衡动态采纳元博弈**；
   - 在 Stage 1/2 原生 20 维 `MarketEnv` 中运行 30 局实时 3 企业 Flash Subagent 对战（`invalid_rate = 0.000`），`bridge_gated` 以 **95.0%（57/60）弃权率**主动拦截了单 logit 模型失配，验证了 Stage 2 安全门控的跨环境泛化能力。

完整报告与计划：
- Stage 4（非先知门控、动态竞争与 Subagent 跨模型族迁移）结果：[docs/oligopoly-v2-results.md](docs/oligopoly-v2-results.md) · 实验计划：[experiment-specs/oligopoly-v2/PLAN.md](experiment-specs/oligopoly-v2/PLAN.md)
- Stage 3（606 局静态基准）结果：[docs/oligopoly-v1-results.md](docs/oligopoly-v1-results.md) · 实验计划：[experiment-specs/oligopoly-v1/PLAN.md](experiment-specs/oligopoly-v1/PLAN.md)
- 论文 LaTeX（EN / ZH）：[`docfile/ARIN7600-final-report`](https://github.com/Robert-WDY/docfile)
<!-- RESULTS-END -->

## 仓库结构

| 路径 | 内容 |
|---|---|
| `src/game_theory_agent/oligopoly/` | **统一主线模块**：`economics.py` / `agents.py` / `runner.py`（Stage 3 静态市场）、`advisor.py`（在线估计 + Stage-2 门控）、`dynamic.py`（客户忠诚度动态市场与滚动均衡）、`bridge.py`（与 `belief` / `MarketEnv` 跨阶段桥接） |
| `scripts/oligopoly/` | Stage 3（`grids.py`, `run_study.py`, `analyze.py`）与 Stage 4（`grids_v2.py`, `run_v2.py`, `analyze_v2.py`, `report_figures_v2.py`, `report_tables_v2.py`, `check_latex.py`） |
| `experiment-specs/oligopoly-v{1,2}/PLAN.md` | 预注册实验计划、假设与审计增补（Addendum A） |
| `experiment-results/oligopoly-v{1,2}/` | 每局摘要、逐轮轨迹（`.jsonl.gz`）、加密响应缓存（零网络离线完全可复现） |
| `src/game_theory_agent/`（其他子包） | Stage 1–2 的生鲜配送 `MarketEnv`、`belief.ledger`、Agent Gateway 等系统（经 `bridge.py` 接入主线） |
| `frontend/` | v10–v20 研究控制台（React） |
| `docs/INDEX.md` | 全部文档的分类索引 |

## 复现

```bash
uv venv .venv && .venv/bin/pip install -e '.[test,analysis]'
.venv/bin/python -m pytest tests/test_oligopoly.py tests/test_oligopoly_v2.py
.venv/bin/python -m pytest -q                 # 完整回归测试套件

# Stage 3 离线复算
.venv/bin/python scripts/oligopoly/run_study.py --phase e1 --offline
.venv/bin/python scripts/oligopoly/analyze.py

# Stage 4 离线复算与图表生成
.venv/bin/python scripts/oligopoly/run_v2.py --phase part_b --offline
.venv/bin/python scripts/oligopoly/run_v2.py --phase part_c --offline
.venv/bin/python scripts/oligopoly/analyze_v2.py
```

重新调用模型需要在 `.env` 中设置 `DEEPSEEK_API_KEY` 和 `ARK_API_KEY`（不要提交）。已完成的局会自动跳过；同一请求命中缓存后不会重复计费。

## 历史

v4–v20（生鲜配送市场、可靠建议器）的版本日志见 [docs/archive/README-history-v4-v20.md](docs/archive/README-history-v4-v20.md)；2026-11-18/19 的续约否决研究线已结项，见 [docs/renewal-veto-closeout.md](docs/renewal-veto-closeout.md)。

MIT License.
