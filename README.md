<div align="center">

# Soma · 索玛

**面向用户兴趣建模的多智能体协同进化决策引擎：用可回滚的动态神经快权重替代膨胀的静态 `AGENTS.md`，超越用完即焚的静态 Swarm。**

Python 3.12 ｜ PyTorch ｜ 纯 CPU 亚毫秒决策 ｜ 可扩展至 GPU (`wayacuda`) 真实多智能体评测

</div>

---

## 为什么重构 Soma？

静态规则文件（`AGENTS.md` / `CLAUDE.md`）在长期项目中会不断膨胀，超过 ~150–200 条规则后易出现指令漂移、规则打架与高额上下文 Token 开销；而传统 Swarm 编排依赖静态包工头派单、任务结束即 `kill`，既记不住用户持续漂移的兴趣偏好，也不会从历史返工中自我进化。

重构后的 **Soma** 扬长避短：不再用固定状态脉冲网络硬做开放语言生成，而是让轻量零词表的 **`SomaCore`** 专注自己最擅长的**低维时序状态与结构化决策**，构成多智能体协作工具的**活体决策脑**：

```mermaid
flowchart LR
    T[Incoming Task Stream] --> E[TaskFeatureEncoder\n64-dim Local CPU]
    E --> S[Slow Backbone: SomaCore\n多尺度连续时间 dt 兴趣状态]
    S --> F[FastPreferenceAdapter\n~3.5 KiB 可演化快权重]
    F --> D[Decision Heads\nTaskType / P0-P3 / Topology / ReworkRisk]
    D --> C[HardConstitution\n极薄不可变硬红线门控]
    C --> A[SomaArena\n单兵 / 先验自检 / 对抗 Critic 拆台 / 并行探索]
    A --> O[ObjectiveOutcome\n打断 / 改优先级 / 返工 / 测试失败]
    O --> R[EvolutionEngine\nReplay + Shadow Gate + Git式 Diff/Rollback]
    R -.->|零退化才生效| F
```

### 核心设计原则
1. **硬红线 vs 软偏好严格分层**：安全红线留在极薄、不可变的 [AGENTS.md](AGENTS.md) 与 [soma/constitution.py](soma/constitution.py)（100% 确定性拦截）；80% 随阶段漂移的软偏好、P0–P3 排序直觉与踩坑路由经验内化进 [soma/decision.py](soma/decision.py) 的动态快权重。
2. **快慢权重分离 + 影子验证门禁**：慢主干（`SomaCore`）负责稳定表示与随真实时间 `dt` 衰减的用户兴趣态；在线反思仅更新约 **3.5 KiB** 的 `FastPreferenceAdapter`，配合 **Replay Buffer** 与 **Shadow Verification Gate**（[soma/evolution.py](soma/evolution.py)），在历史锚点集上验证不退化才正式提交新版本（`v1, v2, ...`），否则自动拒绝，支持一键 `rollback` 与人类可读的 `EvolutionDiff`。
3. **风险触发的对抗 Critic（超越静态 Swarm）**：[soma/arena.py](soma/arena.py) 不对所有任务盲目扇出多 Agent 群聊——低风险常规任务单 Worker 极速直出，命中高返工风险或高危区时才唤醒对抗 Critic 先行“做空拆台”，降低无效 Token 消耗。

---

## 快速开始

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt --torch-backend cpu

# 1. 运行全量主线单元测试
python -m unittest discover -s tests -v

# 2. 单任务分类、P0-P3 判级与协作拓扑路由
python -m soma decide --title "Urgent P0 hotfix: prod auth crash" --touches-prod

# 3. 根据真实客观反馈（改优先级 / 返工 / 单测失败）触发反思调权与影子验证
python -m soma reflect --title "Fix CSS layout overlap" --tags ui \
  --actual-priority P0 --rework-rounds 2 --tests-failed

# 4. 查看进化历史与一键回滚（Git for Learned Preferences）
python -m soma history
python -m soma rollback v0
python -m soma status
```

---

## 仓库结构

```text
soma/
├── AGENTS.md                 # 极薄不可变硬红线宪法与本地验证约定
├── soma/                     # 主包
│   ├── core.py               # 零词表脉冲核心 SomaCore（支持原生连续时间 dt 衰减）与 MultiAgentSoma
│   ├── schema.py             # TaskItem / TaskType / Priority(P0-P3) / CollabTopology / ObjectiveOutcome / EvolutionDiff
│   ├── constitution.py       # 确定性硬红线安全包络（不可被权重演化绕过）
│   ├── encoder.py            # 纯 CPU 亚毫秒级 64 维混合特征编码器（24 维可解释特征 + 40 维哈希投影）
│   ├── decision.py           # SomaDecisionBrain（慢主干 + ~3.5 KiB 快适配层 + P0-P3 自动排序）
│   ├── evolution.py          # EvolutionEngine（客观归因 + Replay Buffer + Shadow Gate + Versioned Rollback）
│   ├── arena.py              # SomaArena（多智能体编排 + 风险触发对抗 Critic + 反思演化闭环）
│   ├── cli.py                # `python -m soma` 交互式/脚本化 CLI
│   └── export_c.py           # 独立无 malloc C99 头文件导出器（含 INT8/LUT 选项）
├── benchmarks/
│   └── bench_rule_internalization.py  # 多阶段用户兴趣漂移与规则内化 Kill-Gate 基准
├── tests/                    # 主线全量单元测试
├── docs/
│   └── architecture.md       # 架构详解与课题/顶会评测路线
└── archive/                  # 早期纯 SNN 语言模型、历史诊断基准与 RV1106 实测的完整只读归档
```

---

## 受控机制验证基准（Kill-Gate #1）

运行 [benchmarks/bench_rule_internalization.py](benchmarks/bench_rule_internalization.py)（5 种子 `42–46`，多阶段非平稳兴趣漂移 + 220 条累积规则模拟 + 矛盾毒化反馈探测）：

```bash
PYTHONPATH=. python -B benchmarks/bench_rule_internalization.py --seeds 42 43 44 45 46
```

实测结果（受控合成多阶段基准，用于机制与防遗忘门禁验证；真实多项目轨迹与 `wayacuda` LLM Worker 端到端评测见后续里程碑）：

| 方法 | 漂移期优先级准确率 | 漂移期排序 NDCG | 拓扑路由准确率 | 核心锚点保留率（防遗忘） | 估算单任务 Token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `static_agents_md`（220 条膨胀规则） | 45.45% | 0.9228 | 63.64% | 88.75% | 3,868.2 |
| `rag_experience`（Top-5 外部检索） | 82.73% | 0.9920 | 91.82% | 82.50% | 1,101.8 |
| `static_swarm`（无差别并行扇出） | 0.00% | 0.9697 | 0.00% | 0.00% | 1,600.0 |
| `soma_unconstrained`（无门禁全量微调） | 55.91% | 0.9851 | 70.00% | 50.00% | 570.9 |
| **`soma_evolving`（快慢分离 + 影子门禁）** | **100.00%** | **1.0000** | **100.00%** | **100.00%** | **671.8** |

- `soma_evolving` 额外实测账单：毒化反馈拦截率 **100.0%**、动态快权重仅 **3,548 B（3.46 KiB）**、单次纯 CPU 决策延迟 **0.522 ms**。
- **边界声明**：上表为受控合成漂移流下的机制验证结果，仅证明快慢权重分离、经验回放与影子验证门禁能够防止灾难性遗忘并快速跟踪阶段性偏好突变，不直接等同于真实开放代码仓的端到端任务通过率；真实仓库日志与 `wayacuda`（4× RTX 4090）LLM Worker 闭环评测将在后续 Issue 中推进。
