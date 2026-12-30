# Archive · 早期 SNN 记忆与机制诊断归档

本目录存放 Soma 早期脉冲语言模型与固定状态记忆机制的诊断基准脚本与单元测试（对应 [docs/experiment_log.md](../docs/experiment_log.md)、[docs/calibration26.md](../docs/calibration26.md) 与 [docs/gate33.md](../docs/gate33.md) 中记录的历史实验与负结果）。

## 运行方式

在仓库根目录执行：

```bash
# 运行全部归档单测
PYTHONPATH=.:archive/benchmarks python -m unittest discover -s archive/tests -v

# 运行单个历史基准示例
PYTHONPATH=.:archive/benchmarks python -B archive/benchmarks/benchmark_silent.py --modes binary --seeds 42 --ages 4 64
```
