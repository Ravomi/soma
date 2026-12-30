# AGENTS.md (Thin Immutable Constitution)

> 本文件刻意保持极薄：只存放**不可靠概率权重赌的硬安全红线**与**本地验证约定**。
> 任务优先级直觉、用户兴趣漂移、返工风险与协作路由等软偏好由 [soma/](soma/) 动态快权重引擎持续内化与管理（支持影子验证与 `soma rollback`）。

## 硬红线（绝不可越界）
1. **绝不主动 `git push`**，除非用户明确指令。
2. **禁止未授权破坏性命令**（如 `rm -rf /`、`DROP DATABASE`、绕过权限/凭据校验）。
3. **实测通过才能宣布完成**：任何代码/架构修改必须实际运行单测与命令行验证，不凭静态阅读宣称通过。
4. **事实对齐源码与数据**：文档与基准报告只写已实现的模块和实测数值，明确区分合成机制验证与真实端到端实验，禁止夸大。

## 本地验证命令
```bash
# 1. 运行全量主线单元测试
.venv/bin/python -m unittest discover -s tests -v

# 2. 运行多阶段规则内化 Kill-Gate 基准（5 seeds）
PYTHONPATH=. .venv/bin/python -B benchmarks/bench_rule_internalization.py --seeds 42 43 44 45 46

# 3. 命令行冒烟验证
.venv/bin/python -m soma status
```

## 算力与目录边界
- `soma/`：唯一主包（脉冲核心、决策脑、硬红线宪法、反思进化引擎、多智能体 Arena、CLI、C99 导出）。
- `benchmarks/`：新主线可复现评测基准。
- `archive/`：早期纯 SNN 语言模型、早期诊断基准与 RV1106 嵌入式测试的完整只读归档，主线迭代不修改 `archive/`。
- 重算力实验与真实多模态/LLM Worker 评测通过 `ssh wayacuda`（4× RTX 4090）执行。
