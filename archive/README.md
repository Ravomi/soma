# Archive · 历史研究线与嵌入式测试只读归档

本目录保留 Soma 重构前的全部历史实验代码、测试与文档（Git 历史完整保留），供历史结论复核使用；主线开发聚焦根目录 [soma/](../soma/)：

- `archive/benchmarks/` & `archive/tests/`：早期纯 SNN 固定状态记忆、静默记忆预注册、多智能体脉冲总线与免 BPTT 在线适应诊断脚本及对应单测。
- `archive/legacy/`：早期 6400 词表微型语言模型教程（`model/`, `dataset/`, `trainer/`, `eval_llm.py`）、Phase 1 机器人桥接原型（`app/`）与旧版根级 `export_soma_c_v1.py`。
- `archive/docs/`：早期实验记录（`experiment_log.md`、`calibration26.md`、`gate33.md`）。
- `archive/rv1106/`：RV1106 开发板（单核 Cortex-A7 + RKNPU）实测记录、脚本与测试归档。

## 历史归档复现提示

如需复核旧 SNN 诊断基准（因已迁入 `archive/legacy/`），请在仓库根目录指定搜索路径：

```bash
PYTHONPATH=archive/legacy:archive/benchmarks python -B archive/benchmarks/benchmark_silent.py --modes binary --seeds 42 --ages 4 64
```
