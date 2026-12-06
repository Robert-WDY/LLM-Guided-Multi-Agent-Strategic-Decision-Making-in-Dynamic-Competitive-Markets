# Oligopoly v2 实验计划：非 Oracle 在线博弈建议器与动态状态耦合市场

本计划在运行任何 `oligopoly-v2` 真实 LLM 实验前提交，用于预设定研究假设、配对种子设计、估计器与动态市场规范、样本量与预算上限。

## 为什么需要 v2（与前期阶段连接）

`oligopoly-v1` 在静态 logit-Bertrand 市场中发现了锚定效应、通信超调与单边采用困境，但存在两个核心断点：
1. **Oracle 信息泄漏**：v1 的 `advisor-br` 直接读取真实 `LogitMarket` 的 `best_response` 和 `nash_price`（甚至第 1 轮直接报出 Nash 价），不能代表不知道需求函数的真实博弈建议器。
2. **丢掉了“动态（Dynamic）”**：v1 是无状态重复博弈，没有跨期资产/商誉耦合与随机需求冲击，与 Stage 1/2 生鲜动态市场脱节。

v2 通过以下三部分将 Stage 1（精确基准）、Stage 2（预测误差与不确定性弃权）和 Stage 3（多 LLM 竞争）闭环连接起来。

---

## Part A：Stage 3 控制实验与缺陷修复

均使用 `deepseek-flash`（`ds-pro` 在关键组验证），`rounds=50, window=15`，价格尺度 $\alpha \in \{1.0, 3.2, 10.0\}$（`seed % 3`）。

| Cell | 配置 | 种子 | 局数 | 目的 |
|---|---|---|---|---|
| `ds-flash-advisor-br-firm0-paired` | 仅 Firm A 用 Oracle BR | `100..119` | 20 | 与 `E1 ds-flash-base`、`E2 ds-flash-advisor-br` 同种子配对，构建严格 **2×2 采用元博弈矩阵** |
| `ds-flash-demand-only` | 给出真实利润计算公式/候选试算表，**不提** Nash/垄断价 | `100..119` | 20 | 检验超调是否源于“不知道需求曲线” |
| `ds-flash-comm-demand` | 公开通信 + 需求公式（不提 Nash/垄断价） | `100..119` | 20 | 检验公开消息超调在知晓需求曲线后是否消失 |
| `ds-flash-think-16k` | `ds-flash-think` 开启思考模式，`max_tokens=16000` | `400..411` | 12 | 修复 v1 中 6000 token 截断导致的 15.3% fallback 污染 |

- **H-A1**：同种子配对下，单边采用者 $\Delta_A > \Delta_B$（胜过对手），但 $\Delta_A < \Delta_{\text{base}}$ 且双边采用 $\Delta_{\text{both}} < \Delta_A$，构成“采用囚徒困境”。
- **H-A2**：`demand-only` 与 `comm-demand` 显著降低高于垄断价 $\pM$ 的比例（检验“无知超调” vs “故意信号超调”）。

---

## Part B：非 Oracle 在线估计与不确定性门控建议器（Stage 2 → Stage 3 桥梁）

在 `src/game_theory_agent/oligopoly/advisor.py` 中实现仅读取本企业公开观测 `(own_price, rival_prices, own_units)` 的在线建议器：
1. **需求估计器 (`OnlineLogitEstimator`)**：对已知恒等式 $q_i = \frac{\exp((\tilde{a}-p_i)/\mu)}{1+\sum_j \exp((\tilde{a}-p_j)/\mu)}$（其中 $\tilde{a}=a-a_0$）做有界正则化非线性最小二乘估计，并基于 Jacobian 协方差估计参数标准误与预期利润增益置信区间。
2. **对手价格信念 (`RivalPriceBelief`)**：结合近期对手价格转移经验分布（呼应 Stage 1 `belief/` 模块）而非盲目假设对手价格完全冻结。
3. **两个对比版本**：
   - `estimated_br`（无门控点估计）：第 4 轮起无条件输出当前点估计最优反应。
   - `estimated_gated`（Stage 2 不确定性弃权门控）：当历史价格方差不足、参数相对标准误过高或预计增益单侧下界 $\le 0$ 时**主动弃权**（提示模型样本/信息不足，建议小幅探索或保持谨慎），仅在识别可靠时输出建议价格与置信区间。

| Cell | 配置 | 种子 | 局数 |
|---|---|---|---|
| `ds-flash-est-br` | 双边无门控在线估计 BR | `100..119` | 20 |
| `ds-flash-est-gated` | 双边不确定性门控在线估计 BR | `100..119` | 20 |
| `ds-flash-est-gated-firm0` | 仅 Firm A 用门控估计 BR（单边） | `100..119` | 20 |
| `ds-pro-est-gated` | `ds-pro` 跨模型验证门控估计 BR | `100..119` | 20 |

- **H-B1**：`estimated-gated` 在不访问需求真值的情况下显著降低价格指数 $\rho$ 与合谋指数 $\Delta$（逼近 Oracle 上界）。
- **H-B2**：在早期轮次与总体轨迹上，`estimated-gated` 比无门控 `estimated-br` 具有更低的单步估计遗憾与更少早期亏损。
- **H-B3**：单边 `estimated-gated-firm0` 仍胜过对手，验证非 Oracle 工具下的单边采纳激励。

---

## Part C：动态状态耦合市场（Stage 1/2 动力学 → Stage 3 延申）

在 `src/game_theory_agent/oligopoly/dynamic.py` 中实现 `DynamicLogitMarket`：
- 每家企业拥有跨期客户商誉/粘性存量 $g_{i,t} \in [0, 1]$（初值 $g_0 = 0.5$），随自身市场份额动态演化：
  $$a_{i,t}^{\text{eff}} = a + \lambda g_{i,t} + \varepsilon_t, \qquad g_{i,t+1} = (1-\delta_g) g_{i,t} + \delta_g \min(1, \kappa q_{i,t})$$
- 市场需求冲击 $\varepsilon_t \sim \mathcal{N}(0, \sigma_\varepsilon^2)$ 由 `(seed, t)` 确定性控制，保证同种子配对组面对完全一致的冲击序列。
- 评估指标除稳态尾部外，核心报告**全期折现累计利润（discounted cumulative profit, $\gamma=0.90$）**与**终局商誉 $g_{i,T}$**、消费者剩余及总福利。
- 在该市场中对比四种建议器：
  - `dyn-base`（无建议器）
  - `dyn-static-br`（静态近视最优反应——忽略 $g_{i,t+1}$ 跨期价值）
  - `dyn-lookahead`（知晓真值的 $H$-步前瞻动态建议器——动态理论上界）
  - `dyn-est-gated`（**非 Oracle 在线估计（含商誉系数）+ 前瞻规划 + 不确定性门控**）

| Cell | 配置 | 种子 | 局数 |
|---|---|---|---|
| `ds-flash-dyn-base` | 动态市场基线（无顾问） | `100..119` | 20 |
| `ds-flash-dyn-static-br` | 动态市场 + 静态近视 BR 顾问 | `100..119` | 20 |
| `ds-flash-dyn-lookahead` | 动态市场 + 动态前瞻 Oracle 顾问 | `100..119` | 20 |
| `ds-flash-dyn-est-gated` | 动态市场 + 非 Oracle 动态估计门控顾问 | `100..119` | 20 |
| `ds-flash-dyn-est-vs-static` | Firm A (`dyn-est-gated`) vs Firm B (`dyn-static-br`) 对抗 | `100..119` | 20 |

- **H-C1**：在动态市场中，`dyn-static-br` 因忽略客户商誉投资价值而系统性高估定价，其折现累计利润和终局商誉低于 `dyn-lookahead`。
- **H-C2**：`dyn-est-gated` 在不访问真值参数的前提下，折现利润显著优于 `dyn-base`，并在对抗 `dyn-static-br` 时稳定胜出。

---

## 统计检验与预算控制

- 主比较均采用同种子 `100..119` 配对随机化检验（paired sign-flip test，10,000 次置换）与 10,000 次配对百分位 bootstrap 置信区间；Part B 和 Part C 预设检验族分别使用 Holm-Bonferroni 多重校正。
- 所有请求经 `ResponseCache` 按内容哈希落盘，支持 0 网络离线重放校验。
- **预算**：`oligopoly-v2` 新增 API Token 硬上限设为 `30,000,000` tokens（含 Part A/B/C 及阶段审计后的靶向补充实验），超限即止。

---

## 附录 A：Part D 中期审计与靶向补充实验（2026-12-05，在 Part C 结果审阅后加入）

Part C 中期审计发现两个直接决定解释的机制：
1. `dyn-est-gated` 在无首轮 Nash 泄露时前 4 轮弃权，使早期微弱价差触发“客户商誉滚雪球（市场倾覆/tipping）”；而在 `dyn-est-vs-static` 中，对手 `dyn-static-br` 第 1 轮直接拿到静态 Nash 价而自身弃权高开，在 $\gamma=0.90$ 下首轮即失去商誉先机。
2. `OnlineDynamicEstimator` 中过严的 Jacobian 条件数阈值（`<400`）在参数已经收敛（`se_mu/mu=0.005`）时仍误判弃权。

因此新增 Part D（共 60 局，`seed 100..119`，同预算内）：
- `ds-flash-dyn-lookahead-free`（20 局）：去掉第 1 轮动态 Nash 价格泄露，只从第 2 轮起给动态前瞻建议，隔离“市场倾覆”究竟源于无首轮锚定还是估计器。
- `ds-flash-dyn-est-v2`（20 局）：修复条件数过严误弃权，并在前 4 轮弃权期给出“早期商誉窗口适度试探”提示。
- `ds-flash-dyn-est-v2-vs-static`（20 局）：`dyn_est_v2` 对抗 `dyn_static_br`，检验修复首轮被动高开后非 Oracle 动态估计顾问能否在真实对抗中胜出。

---

## 附录 B：Part E 零 API Flash Subagent 内核动态元博弈与 `MarketEnv` 跨阶段迁移（2026-12-06）

在 100% 补齐 Part A（72/72）与 Part D（60/60，仅使用 `ds-flash`）并完成零 token 动态 Q-learning（$\Delta\approx 0.24$）与忠诚度相变扫描后，为严控外部 API 成本并消除“仅两家中国模型提供商”局限，构建零外部 API 成本的 **Flash Subagent 决策内核**（`pricing-kernel`，`model="flash"`）承担多智能体定价主体，开展两项高价值实验：
- **H-E1（动态 2×2 采纳元博弈与跨模型族复现，48 局，`rounds=30, window=10, seeds 100..111`）**：在 `DynamicLogitMarket` 中运行 `subagent-flash-dyn-base`、`subagent-flash-dyn-est-v2-firm0`、`subagent-flash-dyn-est-v2` 与 `subagent-flash-dyn-est-v2-vs-static`，检验跨模型族下非先知动态估计顾问是否仍收敛至近马尔可夫 Nash、战胜静态近视对手，并形成动态占优策略囚徒困境。
- **H-E2（Stage 1/2 原生 20 维 `MarketEnv` 实时多智能体桥接验证，30 局，`seeds 100..109`）**：3 家 Flash Subagent 在 `configs/market_v4.yaml` 的生鲜零售市场中竞争 10 轮，对比无顾问基线、`bridge_ungated` 与 `bridge_gated`，实证检验 Stage-2 不确定性门控在结构失配的真实复杂环境中的拦错价值。
