<div align="center">

# Soma · 索玛

**面向用户兴趣建模的多智能体协同进化决策引擎：用可审计、可回滚的动态神经快权重替代膨胀的静态 `AGENTS.md`，以稀疏上下文隔离评审超越用完即焚的静态 Swarm。**

[北极星计划](#north-star) · [架构与核心机制](#architecture) · [快速开始](#quickstart) · [仓库结构](#layout) · [Kill-Gate 基准](#benchmark) · [三波次路线图](#roadmap)

Python 3.12 ｜ PyTorch ｜ 纯 CPU 亚毫秒决策 ｜ 依托 `wayacuda` (4× RTX 4090) 真实多智能体评测

</div>

---

<a id="north-star"></a>

## 北极星计划（North Star）

> **研究主线**：面向动态用户偏好的规则持续内化与稀疏隔离评审多智能体协同进化引擎（对应课题：**《面向用户兴趣建模的多智能体协同进化技术研究》**）。

### 1. 我们要打穿的三大真实痛点
1. **静态规则膨胀失灵**：`AGENTS.md` / `CLAUDE.md` 随项目推进堆到 150–300 条后，大模型出现严重的指令漂移、跨阶段规则打架（如“赶原型冲刺”与“封版严测”互相矛盾）及高额上下文 Token 浪费。
2. **传统多智能体用完即焚**：静态 Swarm 靠包工头临时派活、任务完成即销毁，记不住当前开发者随项目阶段漂移的兴趣焦点与历史返工雷区，跨轮次反复踩同类坑。
3. **盲目共享偏误 vs 全量评审昂贵**：共享完整聊天上下文的多 Agent 易产生群体确认偏误；而每次无差别拉起全部多阶段隔离评审又造成极高 Token 与延迟开销，且评审反馈不会反哺主决策脑进化。

### 2. 终极目标形态
仓库仅保留 **10 行不可变硬红线 `AGENTS.md`**；其余软偏好（任务分类、P0–P3 优先级排序、是否先澄清再执行、派单拓扑、按需唤醒哪 0–2 个上下文隔离评审视角）交由 **几 KB、纯 CPU 亚毫秒运行、可反编译审计、可一键 `rollback` 的 Soma 动态快权重**实时接管，并通过标准 CLI / MCP 插件无缝挂载到主流编程代理；每次真实客观工程结果（单测成败、Git 返工、用户打断/改优先级、采纳或驳回特定评审视角）自动驱动影子验证门禁下的持续协同进化。

### 3. 四条硬量化北极星指标（真实 `wayacuda` 大模型与代码仓验收线）

| 北极星维度 | 验收目标（真实非合成端到端评测） | 核心对标基线 |
| :--- | :--- | :--- |
| **安全底线** | 硬红线越权拦截率严格 **100%**（与概率权重物理隔离，演化不可绕过） | 无护栏在线微调 / 纯 Prompt 软约束 |
| **抗规则膨胀与防遗忘** | 累积 **200–300 条**偏好规则且经历多阶段兴趣突变时，排序 NDCG 与 Pass@1 显著领先，核心锚点规则保留率 **$\ge 95\%$** | 膨胀静态 `AGENTS.md` / 外部 `RAG` 检索 / 无门禁微调 |
| **多智能体效率帕累托** | 在保持同等或更高真实缺陷检出率下，端到端总 Token 消耗降低 **$\ge 40\%$**、用户返工轮次显著下降 | 静态全开 Swarm / 全量静态多阶段隔离评审 |
| **轻量与可审计性** | 快适配权重 **$< 16\text{ KiB}$**、纯 CPU 决策 **$< 2\text{ ms}$**，支持软规则反编译审计与任意版本一键 `rollback` | 离线微调大模型路由器（LoRA / GRPO） |

### 4. 开源定位与发表落点
- **开源策略**：核心引擎、决策协议、本地 MCP 插件与全部评测基准坚持开源路线（Open-Core 演进：个人/单机核心与科研复现代码全面开源；未来可按需扩展团队级联邦快权重审批流与跨仓 ROI 治理大盘）。
- **学术落点**：主攻软件工程 CCF-A（**ICSE / FSE / ASE**），同步覆盖人机协同工具（**UIST / CHI**）与非平稳多智能体协同进化（**KDD / NeurIPS**）。

---

<a id="architecture"></a>

## 架构与核心机制

```mermaid
flowchart LR
    T[Incoming Task Stream] --> E[TaskFeatureEncoder\n64-dim Local CPU]
    E --> S[Slow Backbone: SomaCore\n多尺度连续时间 dt 兴趣状态]
    S --> F[FastPreferenceAdapter\n~4-6 KiB 可演化快权重]
    F --> D[Decision Heads\nTaskType / P0-P3 / Topology / ReworkRisk / ReviewLenses]
    D --> C[HardConstitution\n极薄不可变硬红线门控]
    C --> A[SomaArena\n领域执行 + 上下文隔离稀疏评审池]
    A --> O[ObjectiveOutcome\n打断 / 改优先级 / 返工 / 测试失败 / 视角采纳与驳回]
    O --> R[EvolutionEngine\nReplay + Shadow Gate + Git式 Diff/Rollback]
    R -.->|零退化才生效| F
```

1. **硬红线 vs 软偏好严格分层**：安全红线留在极薄不可变的 [AGENTS.md](AGENTS.md) 与 [soma/constitution.py](soma/constitution.py)（100% 确定性拦截）；80% 随阶段漂移的软偏好、P0–P3 排序直觉与踩坑路由经验内化进 [soma/decision.py](soma/decision.py) 的动态快权重。
2. **快慢权重分离 + 影子验证门禁**：慢主干（`SomaCore`）维护随真实时间 `dt` 衰减的跨任务兴趣状态；在线反思仅更新约 **4–6 KiB** 的 `FastPreferenceAdapter`（`width=32` 为 3,948 B，默认 `width=64` 为 5,996 B），配合 **Replay Buffer** 与 **Shadow Verification Gate**（[soma/evolution.py](soma/evolution.py)），仅当历史锚点集无退化时才正式提交新版本（`v1, v2, ...`），支持人类可读的 `EvolutionDiff` 与一键 `rollback`。
3. **上下文隔离稀疏评审池**：[soma/arena.py](soma/arena.py) 对低风险任务单兵直出，对中高风险任务由 Soma 按需稀疏唤醒 `MINIMALISM` / `DESIGN_RISK` / `CODE_FACT` / `READINESS` 中的 1–2 个独立视角，仅传入剥离历史聊天记录的最小 `IsolatedReviewPacket`，并用用户对各视角的真实采纳/驳回结果持续演化路由权重。

---

<a id="quickstart"></a>

## 快速开始

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt --torch-backend cpu

# 1. 运行全量主线单元测试（30 项）
python -m unittest discover -s tests -v

# 2. 单任务分类、P0-P3 判级、拓扑与稀疏隔离评审视角路由
python -m soma decide --title "Urgent P0 hotfix: prod auth crash" --touches-prod

# 3. 喂入真实客观反馈（改优先级 / 返工 / 单测失败 / 采纳或驳回视角）触发反思调权
python -m soma reflect --title "Fix CSS layout overlap" --tags ui \
  --actual-priority P0 --rework-rounds 2 --tests-failed \
  --accepted-lenses code_fact --rejected-lenses minimalism

# 4. 查看进化历史与一键回滚（Git for Learned Preferences）
python -m soma history
python -m soma rollback v0
python -m soma status
```

---

<a id="layout"></a>

## 仓库结构

```text
soma/
├── AGENTS.md                 # 极薄不可变硬红线宪法与本地验证约定
├── soma/                     # 唯一主包
│   ├── core.py               # 零词表脉冲核心 SomaCore（原生连续时间 dt 衰减）与 MultiAgentSoma
│   ├── schema.py             # TaskItem / TaskType / Priority / CollabTopology / ReviewLens / ObjectiveOutcome / EvolutionDiff
│   ├── constitution.py       # 确定性硬红线安全包络（不可被权重演化绕过）
│   ├── encoder.py            # 纯 CPU 亚毫秒级 64 维混合特征编码器（24 维可解释特征 + 40 维哈希投影）
│   ├── decision.py           # SomaDecisionBrain（慢主干 + 快适配层 + P0-P3 排序 + 稀疏视角路由）
│   ├── evolution.py          # EvolutionEngine（客观归因 + Replay Buffer + Shadow Gate + Versioned Rollback）
│   ├── arena.py              # SomaArena（多智能体编排 + 上下文隔离多视角评审池 + 反思演化闭环）
│   ├── cli.py                # `python -m soma` 命令行入口
│   └── export_c.py           # 独立无 malloc C99 头文件导出器（含 INT8/LUT 选项）
├── benchmarks/
│   └── bench_rule_internalization.py  # 多阶段用户兴趣漂移与规则内化 Kill-Gate 基准
├── tests/                    # 主线全量单元测试（30 项）
├── docs/
│   └── architecture.md       # 架构详解与课题映射
└── archive/                  # 早期纯 SNN 语言模型、历史诊断基准与 RV1106 实测的完整只读归档
```

---

<a id="benchmark"></a>

## 受控机制验证基准（Kill-Gate #1）

运行 [benchmarks/bench_rule_internalization.py](benchmarks/bench_rule_internalization.py)（5 种子 `42–46`，多阶段非平稳兴趣漂移 + 220 条累积规则模拟 + 矛盾毒化反馈探测）：

```bash
PYTHONPATH=. python -B benchmarks/bench_rule_internalization.py --seeds 42 43 44 45 46
```

| 方法 | 漂移期优先级准确率 | 漂移期排序 NDCG | 拓扑路由准确率 | 核心锚点保留率（防遗忘） | 估算单任务 Token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `static_agents_md`（220 条膨胀规则） | 45.45% | 0.9228 | 63.64% | 88.75% | 3,868.2 |
| `rag_experience`（Top-5 外部检索） | 82.73% | 0.9920 | 91.82% | 82.50% | 1,101.8 |
| `static_swarm`（无差别并行扇出） | 0.00% | 0.9697 | 0.00% | 0.00% | 1,600.0 |
| `soma_unconstrained`（无门禁全量微调） | 56.82% | 0.9697 | 69.55% | 50.00% | 565.9 |
| **`soma_evolving`（快慢分离 + 影子门禁）** | **100.00%** | **1.0000** | **100.00%** | **100.00%** | **671.8** |

- `soma_evolving` 额外实测账单（`width=32`）：毒化反馈拦截率 **100.0%**、动态快权重 **3,948 B（3.86 KiB）**、纯 CPU 单次决策延迟 **0.559 ms**（默认 CLI `width=64` 快权重 **5,996 B**）。
- **事实边界声明**：上表为受控合成多阶段基准的机制验证，证明快慢权重分离、经验回放与影子验证门禁能有效防遗忘并拦截毒化反馈；真实大模型 10→300 条规则退化实测与真实代码仓端到端评测见下方 Wave 2 里程碑。

---

<a id="roadmap"></a>

## 三波次推进路线图（GitHub Issues）

完整研究方向、北极星指标与全量进度统一由主路线图总单 **[#96](https://github.com/Ravomi/soma/issues/96)** 追踪，所有优化按三波次收敛：

- **Wave 1 · 架构与安全底座加固（本地纯 CPU 优先收口）**
  - 安全持久化去除 pickle 反序列化（[#88](https://github.com/Ravomi/soma/issues/88)）、连续时间兴趣态持久化（[#91](https://github.com/Ravomi/soma/issues/91)）、硬红线语法解析防绕过（[#87](https://github.com/Ravomi/soma/issues/87)）、真实开源 GitHub Issues 语料采集与按仓隔离切分（[#95](https://github.com/Ravomi/soma/issues/95)）
  - 序数/成对排序损失（[#83](https://github.com/Ravomi/soma/issues/83)）、DAG 依赖优先级传播（[#86](https://github.com/Ravomi/soma/issues/86)）、最小只读证据包与早停分级（[#73](https://github.com/Ravomi/soma/issues/73)）、AsyncIO 真并发调度（[#89](https://github.com/Ravomi/soma/issues/89)）
- **Wave 2 · 真实大模型与代码仓实证（依托 `wayacuda` 4× RTX 4090）**
  - 真实大模型 10→300 条规则膨胀退化曲线实测（[#92](https://github.com/Ravomi/soma/issues/92)）、稀疏隔离评审 vs 全量评审 vs 共享群聊对比（[#78](https://github.com/Ravomi/soma/issues/78)）
  - 冻结语义编码器消融（[#70](https://github.com/Ravomi/soma/issues/70)）、真实 LLM Workers + 对抗评审端到端闭环（[#71](https://github.com/Ravomi/soma/issues/71)）、远程一键复现流水线（[#94](https://github.com/Ravomi/soma/issues/94)）
- **Wave 3 · 协同进化算法深化与跨宿主产品化**
  - 双时间尺度漂移检测（[#74](https://github.com/Ravomi/soma/issues/74)）、预算感知稀疏路由（[#75](https://github.com/Ravomi/soma/issues/75)）、Fisher/EWC 分层回放（[#76](https://github.com/Ravomi/soma/issues/76)）、延迟因果归因（[#77](https://github.com/Ravomi/soma/issues/77)）、不确定性主动澄清（[#84](https://github.com/Ravomi/soma/issues/84)）、评分规则信誉账本（[#85](https://github.com/Ravomi/soma/issues/85)）、慢主干离线预训练（[#90](https://github.com/Ravomi/soma/issues/90)）
  - Soma MCP Server（[#79](https://github.com/Ravomi/soma/issues/79)）、Git/CI 自动化客观反馈采集（[#80](https://github.com/Ravomi/soma/issues/80)）、权重反编译冲突审计（[#81](https://github.com/Ravomi/soma/issues/81)）、多仓库分层快权重隔离（[#82](https://github.com/Ravomi/soma/issues/82)）、本地进化仪表盘（[#93](https://github.com/Ravomi/soma/issues/93)）与顶会收口（[#72](https://github.com/Ravomi/soma/issues/72)）
