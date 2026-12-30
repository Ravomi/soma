# SomaCore 与多智能体脉冲总线原型

新增模块：[model_soma_core.py](../model/model_soma_core.py)，单元测试：[test_soma_core.py](../tests/test_soma_core.py)。

不修改原有 `model/model_soma.py`、`eval_llm.py` 和现有基准脚本，避免影响正在复核的 `confirm28` 基线及其文件指纹。

## 设计改动

1. **零词表核心 `SomaCore`**
   - 将状态核心与 `Embedding(6400, d)` 解耦，输入/输出为 `(B, T, width)`。
   - 语言任务可外挂词表头；嵌入式用户兴趣任务可直接接轻量事件编码器，省掉词表占用的大部分参数与 Flash。
2. **轻量动态衰减 + 单变量开关**
   - `CoreSpikingBlock` 增加可选 `decay_proj = Linear(width, width, bias=False)`，权重零初始化。
   - 初始化时等价于原有静态 `decay_logit`，训练后可随输入动态调整遗忘速率。
   - `dynamic_decay=False` 退化为静态衰减，便于单变量公平对照。
3. **嵌入式友好约束**
   - `voltage_clamp`：对更新后与重置后的膜电位均做有界截断，防止长序列常驻运行溢出。
   - `hard_sigmoid=True`：用分段线性 `(0.2 * x + 0.5).clamp(0, 1)` 替代 `sigmoid`，避免 MCU 上的 `exp()` 开销。
   - `residual_scale`：默认 `1 / sqrt(num_hidden_layers)`，缓解加深层数时的残差幅度累积。
   - `state_bytes()`：直接统计每会话固定持久化状态字节数（每层 `voltage + spikes`）。
4. **最小多 Agent 脉冲总线 `MultiAgentSoma`**
   - 实例化多个可配置不同 `decay_init_range` 的 `SomaCore`（如快/慢双 Agent）。
   - 每步各 Agent 通过 `bus_out` 向共享总线发放 `bus_width` 位的二值脉冲（`Spike.apply`），打包体积为 `ceil(bus_width / 8)` 字节/Agent/步。
   - 下一步每个 Agent 仅通过 `bus_in` 接收其他 Agent 的总线脉冲汇总（不含自身）。
   - 支持 `collaborative=False` 开关，用于做“有通信 vs 无通信”消融。

## RV1106 板端基准

部署基准使用 IDO-EVB1106-V1 的单核 Cortex-A7 和 RKNPU。单个静态 SomaCore 的两层 `current` 可以分别编译为 RKNN INT8 的 1×1 卷积，CPU 继续更新膜电位、脉冲和稀疏读出。另有独立的视觉并发实验。实测方法和结果见 [RV1106 真机测试](rv1106.md)。

### 多智能体静态估算

以下预算由 `MultiAgentSoma.report_budget(weight_bytes=1, state_element_bytes=2)` 在快/慢双 Agent（`dynamic_decay=True`, `hard_sigmoid=True`, `bus_width=64`）配置下实测算出：

| 档位 | 结构（Agent × 层 × 宽） | 总参数量 | INT8 权重估算 | FP16 状态 RAM | 总线通信 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Tiny** | `2 × 2 × 64` | 82,560 | 80.6 KB | 1,040 B | 16 B/步 |
| **Small** | `2 × 2 × 128` | 296,192 | 289.2 KB | 2,064 B | 16 B/步 |
| **Medium** | `2 × 4 × 128` | 559,360 | 546.2 KB | 4,112 B | 16 B/步 |

上表仅估算双 Agent 的参数、状态和通信量。真机基准使用单个 SomaCore，C99 导出器按 FP32 膜电位和 `uint8_t` 脉冲存储状态，宽度 128、两层时为 1,280 B。模型文件、进程和 RKNN 缓冲区另占内存。

## 实测：单键无干扰写入 / 保持 / 读出诊断（`wayacuda` GPU 0）

按 `confirm28` 结论（保留静态二值，先从单键无干扰定位写入/保持/读出），使用 [benchmark_single_key.py](../archive/benchmarks/benchmark_single_key.py) 在 `wayacuda` GPU 0（`width=48, layers=2, steps=300, batch=64, eval_count=512, seeds=42/44/45, voltage_clamp=4.0, hard_sigmoid=False`）运行：

- **纯保持（`overwrite=False`，距离 `1/4/8/16/32/64`）**：
  - `static`（`14,352` 参数）和 `dynamic`（`18,960` 参数）在全部 3 个种子、全部 6 个距离上：**主干准确率 `100.0%`、第 0 层膜电位探针 `100.0%`、`readout_gap = 0.0`**。
  - `static` 在部分距离（如 seed 42 的 d=16 `48.05%`、d=64 `50.78%`；seed 44 的 d=8 `50.2%`、d=32 `51.17%`、d=64 `54.49%`）的单步 `l0_spike_probe_acc` 接近瞎猜，但膜电位探针与主干仍为 `100.0%`，说明信息稳定保持在膜电位中，脉冲呈稀疏/间歇编码。
- **单键反向覆盖（`overwrite=True`，先写反比特再写新比特）**：
  - 所有 6 组实验在全部距离上的 `l0_voltage_probe_acc` 均为 **`100.0%`**（写入与保持均未失效）。
  - 出现 2 次典型的读出/优化失稳：`static` seed 45 训练损失停在 `0.6804`（主干各距离 `47.66%~53.71%`，`readout_gap = 46.29%~52.34%`）；`dynamic` seed 44 在距离 1 主干 `48.44%`（其余距离 `100.0%`，`readout_gap = 51.56%`）。
- **结论**：默认保持 `dynamic_decay=False`（静态二值省 25% Flash/MAC）；在单键无干扰条件下，瓶颈不在写入或保持，而在**覆盖后的读出路径 / 训练收敛稳定性**。

## C99 导出与板端执行

[导出器](../export_soma_c.py) 支持逐行 INT8 权重量化、预计算静态衰减和跳过零脉冲。默认生成独立 CPU 头文件。在包含头文件前定义 `SOMA_PROJECT_CURRENT(layer, normed, current)`，可替换每层输入投影。RV1106 真机基准在同一程序中切换 CPU 标量、NEON 和 RKNN 路径。

## 尚未实现（不在当前原型内）

- INT8 / INT4 权重量化感知训练（QAT）；当前 [export_soma_c.py](../export_soma_c.py) 仅支持导出期 PTQ 对称 per-row INT8。
- 端到端在线三因子学习 / 误差脉冲反馈调制写入门。
- 不同 Agent 使用不同 `width` 的异构总线。
- GPU 上的并行时间扫描或 Triton 融合核（当前仍是 Python 逐时间步循环）。
