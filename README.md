<div align="center">

# Soma · 索玛

**有限状态脉冲循环网络中的记忆、遗忘与读出瓶颈研究。**

[项目介绍](#intro) · [当前主线](#mainline) · [快速开始](#start) · [模型结构](#model) · [仓库结构](#layout) · [已有结论](#findings) · [研究路线](#roadmap) · [数据与分词器](#data)

Python 3.12 ｜ PyTorch ｜ CPU / Apple Silicon / CUDA

</div>

<a id="intro"></a>

# 📌 项目介绍

**核心问题：一个只有固定大小循环状态的脉冲网络，究竟保留了哪些信息、又为什么没能读出来？**

读到「小明把苹果放在桌子上，然后他……」时，Transformer 可以直接回头看历史 token 的表示；Soma 采用另一种设定：**每读入一个 token，神经元执行一次膜电位更新，超过阈值就发放二值脉冲并做减法重置。** 读到「他」时，模型只能依赖当前输入和每层固定大小的循环状态。我们把二值脉冲当作待检验的设计选择，在相同状态字节数、参数量和训练数据下对照四级、连续传出以及 LSTM / GRU / 对角线性 SSM。

| 想了解什么？ | 从这里读起 |
| --- | --- |
| 阶跃函数与脉冲时间循环 | [model/model_soma.py](model/model_soma.py) |
| NeurIPS 2027 论文大纲与判死线 | [docs/paper_outline.md](docs/paper_outline.md) |
| 研究协议与统计决策规则 | [docs/neurips_protocol.md](docs/neurips_protocol.md) |
| 已有探索实验完整日志（Ⅰ–XIII） | [docs/experiment_log.md](docs/experiment_log.md) |
| 逐 token 推理与整段前向一致性 | [tests/test_soma.py](tests/test_soma.py) |

> 当前为**研究原型，不包含已训练权重**。仓库附带的 4 条预训练文本和 2 条对话仅用于验证训练与推理流程，不代表通用语言能力。

<a id="mainline"></a>

# 📌 当前主线：Silent Memory

目标为 **NeurIPS 2027** 论文草案（工作标题：*Silent Memory: Spiking Recurrent Language Models Retain Facts They Cannot Transmit*，见 [docs/paper_outline.md](docs/paper_outline.md)）。核心假说：在二值通信的脉冲循环 LM 中，任务信息会在模型自身输出退化到随机水平之后，仍长期留在阈值下的膜电位中；这种「可解码但未被使用」的缺口大于等状态字节的门控循环网络。

### 已有探索证据（非确认性结果）

以下数据来自 3 个探索性种子（`42`、`44`、`45`），模型为 2 层、宽度 `48`、FP32 单序列状态 `768 B` 的二值 Soma，详见 [docs/experiment_log.md §Ⅻ](docs/experiment_log.md) 与 [docs/calibration26.md](docs/calibration26.md)：

- **距离 64 的可解码缺口**：主干全词表 top-1 单题准确率约 `50%`（GPU §Ⅻ 为 `50.0%`，CPU 复核为 `49.97%`；成对准确率 `2.8%`）；冻结主干后，查询前第一层膜电位线性探针为 `70.5%`（三个种子 `73.2%` / `66.5%` / `71.9%`），一层脉冲探针为 `51.2%`，训练与校准标签打乱 10 次后均值为 `49.9%`。
- **原路径干预**：仅交换配对中查询前第一层膜电位时，正确与相反答案的 logit 差平均变化在距离 4 为 `−3.35`，在距离 64 仅 `−0.009`。
- **跨距离读出失败**：固定距离 4 的膜电位读出器直接用于距离 64，单题仅 `50.10%`；按键仅调整阈值也只有 `50.81%`；按距离重拟合单题为 `71.03%`（成对 `42.19%`，配对排序 `98.70%`）。

**这些结果尚不能证明的内容：**

- 探针可解码 ≠ 原主干在使用该信息；
- 配对排序 `98.70%` 允许同时比较两个反事实样本的相对分数，不等于单样本部署能力；
- 目前仅为 3 个探索种子的现象，尚未在确认种子（`51–60`）、多训练预算、门控 RNN 基线和自然文本上检验。

### 计划实验（E1–E7，均未运行）

以下实验的完整协议、网格与判死标准见 [docs/neurips_protocol.md](docs/neurips_protocol.md) 与 [experiments/neurips/README.md](experiments/neurips/README.md)。在原始 JSONL 与汇总结果挂到对应 Issue 前，均不视为已有结果。

| ID | Issue | 问题 | 脚本 | 状态 |
| --- | --- | --- | --- | --- |
| E1 / E2 | [#38](https://github.com/Ravomi/soma/issues/38) | 768 B 状态下二值 Soma 缺口是否大于 LSTM/GRU？是否随更新步数与学习率消失？ | [benchmark_silent.py](benchmark_silent.py) | **已完成（触发止损）** |
| E3 | [#39](https://github.com/Ravomi/soma/issues/39) | 冻结主干，仅用距离 4/16/32 训练距离无关读出，能否恢复距离 64 单题准确率？ | [experiments/neurips/e3_readout.py](experiments/neurips/e3_readout.py) | 止损关闭（`not planned`） |
| E4 | [#41](https://github.com/Ravomi/soma/issues/41) | 缺口来自二值传出还是减法复位（`*-noreset` 析因）？读出方向如何随距离漂移？ | [benchmark_silent.py](benchmark_silent.py)、[experiments/neurips/e4_geometry.py](experiments/neurips/e4_geometry.py) | 止损关闭（`not planned`） |
| E5 | [#40](https://github.com/Ravomi/soma/issues/40) | 缺口是否扩展到更大宽度/层数与自然文本（PG-19 / enwik8、MQAR、SpikeGPT-216M）？ | 未编写 | 止损关闭（`not planned`） |
| E6 | [#42](https://github.com/Ravomi/soma/issues/42) | 能否以接近二值的通信量做最小修复并胜过等参加宽 Soma？ | 未编写 | 止损关闭（`not planned`） |
| E7 | [#43](https://github.com/Ravomi/soma/issues/43) | 缺口如何随状态字节（192 B–3 KiB）变化？对角线性 SSM 表现如何？ | [benchmark_silent.py](benchmark_silent.py)（`--width`、`ssm`） | 止损关闭（`not planned`） |

<a id="start"></a>

# 📌 快速开始

## 准备环境与验证

以下命令在仓库根目录执行，使用 [uv](https://docs.astral.sh/uv/)：

```bash
git clone https://github.com/Ravomi/soma.git
cd soma
uv venv --python 3.12
source .venv/bin/activate

# Linux CPU
uv pip install -r requirements.txt --torch-backend cpu
# macOS Apple Silicon：uv pip install -r requirements.txt
# NVIDIA GPU：uv pip install -r requirements.txt --torch-backend auto

python -m unittest discover -s tests -v
```

运行实验入口冒烟测试（数秒完成，仅校验脚本可执行，不产生科学结论）：

```bash
experiments/neurips/run.sh smoke
```

运行单个 E1 作业，复现 [docs/calibration26.md](docs/calibration26.md) 中种子 `42` 的主干基准（距离 4 单题/成对：`88.67 / 77.54`，距离 64：`49.80 / 3.32`）：

```bash
python -B benchmark_silent.py --modes binary --seeds 42 --ages 4 64
```

<details>
<summary>基础语言模型教程路径（从零预训练 / 对话微调 / 推理）</summary>

```bash
# 1. 预训练（Nano: width 64, layers 2, 434,496 参数）
export OMP_NUM_THREADS=4
python -m trainer.train --device cpu \
    --data dataset/pretrain.jsonl --out out/soma.pt \
    --width 64 --layers 2 --epochs 60 --lr 0.004

# 2. 对话微调（仅对助手回答与 EOS 计算损失；--init 会新建优化器）
python -m trainer.train --device cpu \
    --data dataset/sft.jsonl --init out/soma.pt \
    --out out/chat.pt --epochs 60 --lr 0.003

# 3. 推理（默认贪心解码；可加 --temperature 0.8 --limit 64）
python eval_llm.py --model out/soma.pt --prompt '你好'
python eval_llm.py --model out/chat.pt --chat --prompt '你好'
```

默认优先 CUDA，否则使用 CPU；Apple Silicon 可传 `--device mps`。换用自有语料时，可参考 Micro 默认配置（`--width 256 --layers 4 --batch 8 --length 128 --epochs 1 --lr 0.0003`）。

</details>

<a id="model"></a>

# 📌 模型结构

```mermaid
flowchart LR
    A[Token] --> B[Embedding] --> C[SpikingBlock × L] --> D[RMSNorm] --> E[共享词嵌入输出头] --> F[下一个 token]
    C -->|每层保留膜电位和脉冲| C
```

每个 `SpikingBlock` 将一个 token 作为一个时间步（对应 [model/model_soma.py](model/model_soma.py)）：

```python
voltage = decay * voltage + current + self.recurrent(spikes)
drive = voltage - 1.0
fired = Spike.apply(drive)
voltage = voltage - fired  # reset is independent of the communication rule
spikes = self.communicate(drive, fired)
```

1. **积累**：`current` 来自归一化输入投影，`decay` 为每神经元独立学习衰减系数。
2. **发放**：膜电位达到阈值 `1.0` 时 `fired` 为 `1`，否则为 `0`。
3. **重置**：减法重置保留超阈值残量（如 `1.3 → 0.3`）；与对外通信规则 `communicate` 解耦，方便析因对照。
4. **读出与反向**：脉冲经线性投影加回残差流。`Spike.backward` 用替代梯度 `1 / (1 + 2|x|)²` 近似阶跃导数（`x = voltage - 1.0`），沿样本时间步执行 BPTT。

| 配置 | 隐藏维度 | 层数 | 参数量 | 单序列循环状态（FP32） |
| --- | ---: | ---: | ---: | ---: |
| Nano · 示例 | 64 | 2 | 434,496 | 1 KiB |
| Micro · 默认 | 256 | 4 | 2,427,136 | 8 KiB |

默认模型单序列持久状态为 `2 × 4 × 256 × 4 = 8192` 字节，不随历史长度增长（不含权重、临时张量与反向传播缓冲）。**状态固定不等于能精确回忆任意长度的历史**；当前 PyTorch 实现仍执行稠密浮点矩阵运算，不能由发放率推算实际节能。

<a id="layout"></a>

# 📌 仓库结构

```text
soma/
├── model/                 # 核心模型 (model_soma.py)、无词表核心 (model_soma_core.py)、
│                          #   前缀缓存与关联/事件记忆原型、tokenizer.json
├── dataset/               # lm_dataset.py、示例 pretrain.jsonl / sft.jsonl
├── trainer/               # train.py（预训练与助手掩码微调）
├── eval_llm.py            # 流式生成入口
├── experiments/neurips/   # NeurIPS 批量启动器 run.sh、e3_readout.py (#39)、e4_geometry.py (#41)
├── docs/                  # paper_outline.md、neurips_protocol.md、experiment_log.md、
│                          #   calibration26.md、gate33.md、soma_core_architecture.md
├── export_soma_c.py       # 副线：无词表 SomaCore 导出为 C99 头文件 (ESP32-S3)
├── tools/                 # bench_c_step.c 嵌入式单步基准
├── tests/                 # 单元测试
└── benchmark_*.py         # 基准与诊断脚本：
    # 主线：benchmark_silent.py (#38/#41/#43)、benchmark_probe.py (#25)、
    #       benchmark_calibration.py (#26/#27)、benchmark_credit.py、benchmark_stream.py
    # 早期与机制诊断：benchmark.py、benchmark_prefix.py (#2)、benchmark_memory.py (#1)、
    #       benchmark_binding.py (#3)、benchmark_entities.py (#4)、benchmark_text.py (#4)、
    #       benchmark_overwrite.py (#5/#6)、benchmark_books.py (#7)、benchmark_fusion.py (#8)、
    #       benchmark_streaming_memory.py (#9)、benchmark_mention.py (#10)、benchmark_dt_decay.py (#12)、
    #       benchmark_cue_retention.py (#13)、benchmark_compositional.py (#14)、
    #       benchmark_paraphrase_query.py (#15)、benchmark_local_buffer.py (#16)、
    #       benchmark_eviction.py (#17)、benchmark_specialization.py (#18)、
    #       benchmark_topk_read.py (#22)、benchmark_future_rep.py (#23)、
    #       benchmark_surprise_vs_useful.py (#24)、benchmark_interest.py (#31)、
    #       benchmark_single_key.py (#33)、benchmark_core_decay.py、benchmark_multiagent.py
```

<a id="findings"></a>

# 📌 已有结论与负结果

完整实验条件、逐种子数据与局限均保留在 [docs/experiment_log.md](docs/experiment_log.md) 及对应专题文档中：

- **二值通信未见预测优势**：固定减法重置与保留状态时（种子 `42/44/45`），连续信号交叉熵最低（`1.546` vs 四级 `1.555` vs 二值 `1.573` nat/token），近距（`1–4`）准确率 `94.0%` / `91.6%` / `86.5%`（[§Ⅹ](docs/experiment_log.md)）。
- **关联记忆分支不及等参加宽**：跨作品字节级 PPL（《爱丽丝》训练、《傲慢与偏见》验证，3 种子），宽 `64` + 记忆（`49,730` 参数）为 `11.846 ± 0.134`，劣于近似等参的宽 `72` 基线（`49,896` 参数，`11.573 ± 0.163`）（[§Ⅸ](docs/experiment_log.md)）。
- **BPTT 长度影响近中距但不解决距离 64**：截断从 `32` 延至 `64` 时，距离 `16` 成对准确率从 `9.9%` 升至 `20.2%`，但距离 `64` 成对仍仅 `3.1%`、单题约 `50%`（[§Ⅺ](docs/experiment_log.md)）。
- **纯保持任务未见动态衰减收益**：在单键无干扰纯保持下，静态（`14,352` 参数）与动态衰减（`18,960` 参数）在全部 3 个种子、距离 `1/4/8/16/32/64` 上均达 `100.0%`，默认保留静态二值（省 25% Flash/MAC，见 [docs/soma_core_architecture.md](docs/soma_core_architecture.md)）。
- **单键按键更新与外挂分支局限**：原版二值 Soma 在 5000 步训练下短距成对准确率仅 `5.5%`；加关联分支后达 `100%`，但关闭分支即跌回 `0.0%–9.4%`，未证明脉冲主干学会更新（[§Ⅳ–Ⅴ](docs/experiment_log.md)）。
- **稀疏写入门未必带来端到端加速**：非相邻键值任务中连续门与二值稀疏门均可达 `100%`（`g=16` 开门率 `5.6%`）（[§Ⅵ](docs/experiment_log.md)）；CPU 跳写因索引开销未见稳定加速（[§Ⅶ](docs/experiment_log.md)）；GPU Triton 微基准仅覆盖矩阵更新步骤，不含主干与读出（[§Ⅸ](docs/experiment_log.md)）。
- **固定末尾位置存在位置捷径**：连续覆盖任务 500 步后单矩阵与双矩阵均为 `100%`，关闭慢通道仍为 `100%`，不能据此认定多尺度记忆有稳定收益（[§Ⅷ](docs/experiment_log.md)）。
- **单键覆盖失稳仅作独立诊断案例**：修复采样分布失配后（[#33](docs/gate33.md)），孤立 d=1 掉点消失但默认组 `4/6` 种子转为全距低分（`≤55%`），不并入流式主线论据。

<a id="roadmap"></a>

# 📌 研究路线与副线

任务与待办均通过 GitHub Issues 管理：

- **NeurIPS 2027 主线**：[#38](https://github.com/Ravomi/soma/issues/38)（E1/E2）、[#39](https://github.com/Ravomi/soma/issues/39)（E3）、[#41](https://github.com/Ravomi/soma/issues/41)（E4）、[#40](https://github.com/Ravomi/soma/issues/40)（E5）、[#42](https://github.com/Ravomi/soma/issues/42)（E6）、[#43](https://github.com/Ravomi/soma/issues/43)（E7）。阶段决策与判死线见 [docs/paper_outline.md](docs/paper_outline.md)。
- **嵌入式部署副线**：[#30](https://github.com/Ravomi/soma/issues/30)（ESP32-S3 N16R8 INT8 量化与真机延迟）、[#36](https://github.com/Ravomi/soma/issues/36)（`export_soma_c.py` 算子与内存精简），架构原型见 [docs/soma_core_architecture.md](docs/soma_core_architecture.md)。
- **多智能体与在线适应副线**：[#34](https://github.com/Ravomi/soma/issues/34)（门控脉冲总线）、[#35](https://github.com/Ravomi/soma/issues/35)（端侧免 BPTT 在线协同适应）。
- **基础工程与独立诊断**：[#37](https://github.com/Ravomi/soma/issues/37)（训练器有效 token 发放率掩码、验证集 PPL、断点续训）、[#33](https://github.com/Ravomi/soma/issues/33)（单键覆盖诊断复核）。

<a id="data"></a>

# 📌 数据与分词器

- **分词器**：[model/tokenizer.json](model/tokenizer.json)（6400 词表，`0`=填充，`1`=开始，`2`=结束），由 [dataset/lm_dataset.py](dataset/lm_dataset.py) 直接加载；仅复用分词器，不加载外部模型权重。
- **预训练与对话格式**：UTF-8 JSONL。预训练样本含 `{"text": "..."}`（见 [dataset/pretrain.jsonl](dataset/pretrain.jsonl)）；对话样本含 `{"conversations": [{"role": "user"|"assistant", "content": "..."}]}`（见 [dataset/sft.jsonl](dataset/sft.jsonl)）。标签在数据层左移一位，右侧填充与非助手内容不参与损失，超出 `--length` 的位置截断。

# 致谢

感谢 [MiniMind](https://github.com/jingyaogong/minimind) 提供从零训练小模型的参考。`model/tokenizer.json` 原样取自 [MiniMind 7ba28a9](https://github.com/jingyaogong/minimind/tree/7ba28a9/model)，原项目许可见 [model/LICENSE.minimind](model/LICENSE.minimind)。
