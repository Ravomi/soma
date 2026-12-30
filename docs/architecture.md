# Soma 架构设计与课题研究路线

本文档记录重构后 **Soma** 的核心架构，以及它与学位课题 **《面向用户兴趣建模的多智能体协同进化技术研究》** 和目标顶会（CCF-A：**ICSE / FSE / ASE / UIST / CHI / KDD / NeurIPS**）之间的严格对应关系。

---

## 1. 为什么从“纯 SNN 语言模型 / RV1106 嵌入式”全面重构？

早期探索（已完整封存于 [archive/](../archive/README.md)）得出了三项扎实的边界结论：
1. 固定状态脉冲网络在开放式长文本生成与长距离精确键值回忆上不具优势（10-seed 预注册实验否定了 SNN 专属静默记忆假设）；
2. 但无词表 `SomaCore`（几十 KB 权重 + 连续时间 `dt` 衰减状态）非常适合做**低维结构化决策、多时间尺度用户兴趣累积与毫秒级本地路由**；
3. 与其受限于单块嵌入式板卡的外设排线，不如直接依托本机 + `wayacuda`（4× RTX 4090）围绕真实软件工程与多智能体协作场景，打造**替代膨胀静态 `AGENTS.md`、超越静态 Swarm 的可进化决策引擎**。

---

## 2. 核心架构分层

### Layer 1：确定性硬红线宪法（`soma/constitution.py` + `AGENTS.md`）
- 神经权重天然存在概率漂移，绝不能用连续权重去“大概率遵守”安全红线。
- `HardConstitution` 在决策输出最外层提供不可绕过的确定性门控：拦截高危命令（如未授权 `git push`、删库等），并将触及生产/认证/核心数据的任务强制提升至 `>= P1` 且禁止降级为无校验单兵执行。

### Layer 2：快慢权重分离的决策脑（`soma/core.py` + `soma/encoder.py` + `soma/decision.py`）
- **特征编码器（`TaskFeatureEncoder`）**：64 维纯 CPU 混合向量 = 前 24 维显式可解释工程/交互特征 + 后 40 维确定性符号哈希投影（后续可无缝替换为冻结轻量语义 Embedding）。
- **慢主干（Slow Backbone）**：`SomaCore` 维护跨任务持续演化的隐状态，支持闭式连续时间衰减 $\alpha(\Delta t) = \alpha_0^{\Delta t / \Delta t_{\text{ref}}}$，使近期用户焦点和刚踩过的坑自然拥有更高权重，旧阶段噪音随时间平滑衰减。
- **快适配层（`FastPreferenceAdapter`，`width=32` 为 3,948 B / 默认 `width=64` 为 5,996 B）**：由低秩状态残差调制（`width -> rank -> width`，末层零初始化）和显式特征直连快偏置（覆盖任务分类、P0–P3 优先级、协作拓扑、返工风险与 4 个隔离评审视角门控）构成。在线反思时仅更新快适配层、完全冻结慢主干，使所有偏好偏移均可直接映射回显式语义维度，产出人类可审计的 `preference_shifts`。

### Layer 3：客观反思与影子验证门禁（`soma/evolution.py`）
- **拒绝空泛自评**：只从 `ObjectiveOutcome` 采集客观工程与交互信号（用户打断、手动改 P0、否决方案、返工轮次、测试失败、Critic 真实抓出缺陷）。
- **防遗忘双重保障**：
  1. 训练侧：混合新反思样本 + 保护锚点的 `ReplayBuffer` + 面向父版本快权重的 L2 锚定正则；
  2. 提交侧：**Shadow Verification Gate** 在候选快权重上复测独立历史锚点验证集，若综合指标退化超过阈值或锚点精度跌破底线，自动拒绝生效并保持主模型纹丝不动。
- **Git 式版本演化**：每次通过门禁的快权重保存为带 SHA-256 指纹的版本快照（`v0, v1, ...`），支持 `diff_versions`、`save/load` 与一键 `rollback`。

### Layer 4：超越 Swarm 的多智能体协作编排（`soma/arena.py`）
- **决策 Agent（Soma）**：按当前用户兴趣与历史返工记忆，输出 `TaskType`、`P0–P3` 优先级与 `CollabTopology`（`SINGLE_FAST` / `VERIFY_FIRST` / `CRITIC_GATED` / `PARALLEL_EXPLORE`）。
- **领域执行 Agents（Workers）**：按 `TaskType` 路由执行。
- **上下文隔离稀疏评审池（`ReviewLens` + `IsolatedReviewPacket`）**：仅在 Soma 预测中高返工风险或硬红线触发时按需稀疏唤醒 `MINIMALISM` / `DESIGN_RISK` / `CODE_FACT` / `READINESS` 中的 1–2 个视角，强制剥离历史聊天记录以打破确认偏误，并通过用户采纳/驳回结果持续演化视角路由权重。
- **反思演化 Agent（EvolutionEngine）**：任务收尾后自动回收客观结果并推进下一代快权重，形成**“用户兴趣演化 ↔ 多智能体分工策略演化”**双向协同进化闭环。

---

## 3. 下一步 CCF-A 实验推进路线（依托 `wayacuda` 4× RTX 4090）

1. **真实语义编码器升级**：在保持 24 维可解释特征不变的前提下，用 `wayacuda` 本地冻结轻量 Sentence/Code Embedding（如 BGE/Qwen-Embedding）替换 40 维哈希桶，做“哈希 vs 语义 Embedding”消融。
2. **真实多项目交互与返工轨迹基准**：基于真实 GitHub Issues / SWE-bench 风格任务流 + 多阶段人工/模拟开发者偏好切换（速度冲刺 ↔ 封版严谨 ↔ 安全审计），真实接入 `wayacuda` 本地 LLM 作为 Worker 与 Adversarial Critic，端到端评测 Pass@1、用户返工轮次、总 Token 成本、超过 200 条规则后相对膨胀 `AGENTS.md` 与 RAG 的真实优势。
3. **理论与可解释性收口**：给出快慢分离 + 影子门禁下的非平稳漂移适应与锚点保留边界分析，面向 **ICSE / FSE / ASE** 或 **UIST / CHI / KDD** 组织完整论文与可复现 Artifact 包。
