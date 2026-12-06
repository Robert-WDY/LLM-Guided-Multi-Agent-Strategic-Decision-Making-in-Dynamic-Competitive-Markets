# LLM-Guided Multi-Agent Strategic Decision-Making in Dynamic Competitive Markets

本项目研究 LLM 智能体在竞争市场中如何做策略决策：它们的价格和利润离博弈论基准（一次性 Nash 均衡 / 联合垄断）有多远，人格、公开通信和博弈论顾问工具又如何改变市场结果与社会福利。

## 当前主张（v22，2026-12，统一 Stage 1–4 主线）

<!-- RESULTS-START -->
在 `oligopoly-v1`（Stage 3，606 局静态 logit-Bertrand 重复博弈）与 **`oligopoly-v2`（Stage 4，287 局新实测局 + 离线可复算验证）** 上，系统检验了 LLM 智能体在静态与动态状态耦合竞争市场中的行为及博弈顾问设计：

1. **基准偏离与开局锚定（Stage 3）**：4/5 个模型在无通信无顾问下将价格定在 Nash 之上（合谋指数 Δ = 0.38–0.70，Q-learning 为 0.84）；固定第 1 轮 Nash 价后 50 轮 Δ 降至 0.21–0.29。开启推理模式并将输出上限提至 16k 后，无效回复率由 15.3% 降至 0.2%，对 Δ 仍无显著影响（`0.82` vs `0.75`，配对差 `+0.030, p=0.849`）。
2. **垄断超调的机制控制（Part A）**：向 LLM 仅提供缩放需求方程与中性 5 点利润表（`demand_only`，不命名 Nash/垄断）即可把高于垄断价 $p^M$ 的比例从 20–45% 压至 `0%`，并将 `comm` 条件下的总福利损失降低 `1.018`（$p=0.0003$），证明超调主因在于未知需求曲率而非有意协作。
3. **非先知估计顾问与 Stage-2 不确定性门控（Part B）**：`OnlineLogitEstimator` 仅从公开价格与自身销量反推市场参数 $(\tilde{a},\mu)$。加入 Stage-2 风格的置信下界与条件数弃权门控（`estimated_gated`）将前期（1–10 轮）最优反应遗憾减半（`0.1404 → 0.0694`）、后期遗憾降至 `0.0009`（DeepSeek Pro 为 `0.0001`），且把非单边采纳 2×2 Meta-Game 从先知泄露 Nash 导致自损（`0.70 → 0.55`）反转为严格占优囚徒困境（`0.70 → 0.80`，双边采纳落回 `0.10`）。
4. **状态耦合动态市场与忠诚度倾覆（Part C/D）**：在含客户商誉/忠诚度跨期耦合 $g_{i,t}$ 与随机冲击的 `DynamicLogitMarket` 中，静态近视最优反应陷入动态 Nash 之上（$\Delta=0.32,\rho=0.33$）；移除第 1 轮先知锚点触发内生忠诚度倾覆（`+0.226`, $p=0.0003$）；修复高维雅可比过度弃权并引入前 4 轮主动探索窗口后，`dyn-est-v2`（16/20 局，受 DeepSeek API 余额耗尽截止）恢复收敛（$\Delta=0.07, \rho=0.16, 0\% > p^M$），并在零 token 对等开局消融中 `20/20` 种子胜过静态近视对手（`3.069` vs `0.963`）。

完整报告与计划：
- Stage 4（非先知门控与动态竞争）结果：[docs/oligopoly-v2-results.md](docs/oligopoly-v2-results.md) · 实验计划：[experiment-specs/oligopoly-v2/PLAN.md](experiment-specs/oligopoly-v2/PLAN.md)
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
