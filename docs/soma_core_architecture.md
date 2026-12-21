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

## 最低嵌入式部署基线：ESP32-S3 N16R8

以 **ESP32-S3 N16R8**（双核 LX7 240MHz / 512KB SRAM / 8MB PSRAM / 16MB Flash）作为**最低支持硬件**，更高算力平台（边缘 Linux / NPU / GPU）可按相同结构等比放大。

以下预算由 `MultiAgentSoma.report_budget(weight_bytes=1, state_element_bytes=2)` 在快/慢双 Agent（`dynamic_decay=True`, `hard_sigmoid=True`, `bus_width=64`）配置下实测算出：

| 档位 | 结构（Agent × 层 × 宽） | 总参数量 | INT8 权重估算 | FP16 状态 RAM | 总线通信 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Tiny** | `2 × 2 × 64` | 82,560 | 80.6 KB | 1,040 B | 16 B/步 |
| **Small（默认最低推荐）** | `2 × 2 × 128` | 296,192 | 289.2 KB | 2,064 B | 16 B/步 |
| **Medium** | `2 × 4 × 128` | 559,360 | 546.2 KB | 4,112 B | 16 B/步 |

**部署放置约束**：
- **片上 SRAM**：优先常驻每会话运行状态（1~4 KB）与当前步激活缓冲；Tiny 档权重亦可整体放入 SRAM，避免访问 PSRAM 带来的带宽延迟。
- **Flash / PSRAM**：Small 及以上档位权重放 Flash mmap 或 Octal PSRAM，但需注意开启 Wi-Fi/BLE 协议栈后的剩余片上 SRAM。
- **算子约束**：推理端优先使用 `hard_sigmoid=True` 避开 `exp()`，并将 `recurrent(spikes)` 与 `bus_in` 编译为稀疏条件加法（跳过二值 `0`）。

## 实测：单键无干扰写入 / 保持 / 读出诊断（`wayacuda` GPU 0）

按 `confirm28` 结论（保留静态二值，先从单键无干扰定位写入/保持/读出），使用 [benchmark_single_key.py](../benchmark_single_key.py) 在 `wayacuda` GPU 0（`width=48, layers=2, steps=300, batch=64, eval_count=512, seeds=42/44/45, voltage_clamp=4.0, hard_sigmoid=False`）运行：

- **纯保持（`overwrite=False`，距离 `1/4/8/16/32/64`）**：
  - `static`（`14,352` 参数）和 `dynamic`（`18,960` 参数）在全部 3 个种子、全部 6 个距离上：**主干准确率 `100.0%`、第 0 层膜电位探针 `100.0%`、`readout_gap = 0.0`**。
  - `static` 在部分距离（如 seed 42 的 d=16 `48.05%`、d=64 `50.78%`；seed 44 的 d=8 `50.2%`、d=32 `51.17%`、d=64 `54.49%`）的单步 `l0_spike_probe_acc` 接近瞎猜，但膜电位探针与主干仍为 `100.0%`，说明信息稳定保持在膜电位中，脉冲呈稀疏/间歇编码。
- **单键反向覆盖（`overwrite=True`，先写反比特再写新比特）**：
  - 所有 6 组实验在全部距离上的 `l0_voltage_probe_acc` 均为 **`100.0%`**（写入与保持均未失效）。
  - 出现 2 次典型的读出/优化失稳：`static` seed 45 训练损失停在 `0.6804`（主干各距离 `47.66%~53.71%`，`readout_gap = 46.29%~52.34%`）；`dynamic` seed 44 在距离 1 主干 `48.44%`（其余距离 `100.0%`，`readout_gap = 51.56%`）。
- **结论**：默认保持 `dynamic_decay=False`（静态二值省 25% Flash/MAC）；在单键无干扰条件下，瓶颈不在写入或保持，而在**覆盖后的读出路径 / 训练收敛稳定性**。

## 静态二值 ESP32-S3 C99 导出产物

使用 [export_soma_c.py](../export_soma_c.py)（`--static-decay --hard-sigmoid --voltage-clamp 4.0`）导出并经 `gcc -std=c99 -O2 -Wall -Wextra -Werror` 编译通过（预计算 `SOMA_STATIC_DECAY`、`recurrent`/`readout` 均启用二值脉冲稀疏跳过、`SomaCoreState.spikes` 压缩为 `uint8_t`）：

- `out/esp32/soma_core_tiny_static.h`（`64 × 2`）：`24,896` 参数，FP32 静态数组 `99,600 B`（`97.27 KiB`），INT8（含每行 FP32 scale 与 1D 向量）`27,408 B`（`26.77 KiB`），持久化状态 `640 B`（原 `1,024 B`），总 SRAM（状态 + 栈缓冲）`1,728 B`（`1.69 KiB`）。
- `out/esp32/soma_core_small_static.h`（`128 × 2`）：`98,944` 参数，FP32 静态数组 `395,792 B`（`386.52 KiB`），INT8（含每行 FP32 scale 与 1D 向量）`103,952 B`（`101.52 KiB`），持久化状态 `1,280 B`（原 `2,048 B`），总 SRAM（状态 + 栈缓冲）`3,456 B`（`3.38 KiB`）。

## 尚未实现（不在当前原型内）

- INT8 / INT4 权重量化感知训练（QAT）；当前 [export_soma_c.py](../export_soma_c.py) 仅支持导出期 PTQ 对称 per-row INT8。
- 端到端在线三因子学习 / 误差脉冲反馈调制写入门。
- 不同 Agent 使用不同 `width` 的异构总线。
- GPU 上的并行时间扫描或 Triton 融合核（当前仍是 Python 逐时间步循环）。
