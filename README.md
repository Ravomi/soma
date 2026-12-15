<div align="center">

# Soma · 索玛

**从零训练一个脉冲语言模型**

[项目介绍](#intro) · [快速开始](#start) · [数据介绍](#data) · [模型结构](#model) · [实验记录](#experiments) · [研究路线](#roadmap)

Python 3.12 ｜ PyTorch ｜ CPU / Apple Silicon / CUDA

</div>

<a id="intro"></a>

# 📌 项目介绍

读到「小明把苹果放在桌子上，然后他……」时，模型怎么知道前面出现过「小明」？

Transformer 可以通过注意力访问先前 token 的表示。Soma 尝试另一种做法：**每读入一个 token，神经元更新一次膜电位，达到阈值就发放脉冲。** 读到「他」时，模型只能依赖当前输入和各层留下的状态。这样的记忆能保留多久？又会忘掉什么？这是 Soma 想用实验回答的问题。

受 [MiniMind](https://github.com/jingyaogong/minimind) 启发，Soma 把模型、数据和训练拆成几个可以独立阅读的 Python 文件。不需要先下载大模型，也不用安装专门的 SNN 框架。用普通笔记本就可以从随机权重开始，观察模型学会续写第一句话。

| 想了解什么？ | 从这里读起 |
| --- | --- |
| 阶跃函数如何反向传播？ | [Spike 与 SpikingBlock](model/model_soma.py) |
| 怎样让模型只学习助手的回答？ | [数据与标签](dataset/lm_dataset.py) |
| 怎样从零训练和微调？ | [训练循环](trainer/train.py) |
| 生成时怎样复用神经元状态？ | [自回归生成](eval_llm.py) |
| 逐 token 生成和整段计算是否一致？ | [单元测试](tests/test_soma.py) |

> 当前是研究原型。仓库附带 4 条预训练文本、2 条对话，不包含训练权重。下面先让小模型记住这几条样本，验证流程，再介绍如何换成自己的语料。示例结果不代表通用对话能力。

<a id="start"></a>

# 📌 快速开始

## 第 0 步：准备环境

以下命令使用 Linux / macOS 和 [uv](https://docs.astral.sh/uv/)，均在仓库根目录执行。

```bash
git clone https://github.com/Ravomi/soma.git
cd soma
uv venv --python 3.12
source .venv/bin/activate

# Linux CPU
uv pip install -r requirements.txt --torch-backend cpu

# macOS Apple Silicon：用下面这行替代上一行
# uv pip install -r requirements.txt

# NVIDIA GPU：用下面这行替代上一行
# uv pip install -r requirements.txt --torch-backend auto

python -m unittest discover -s tests -v
```

脚本默认优先 CUDA，否则使用 CPU。Apple Silicon 上可在训练和生成命令后加 `--device mps`；小模型建议也测一次 `--device cpu`。下文的示例在 CPU 上跑通。

## Ⅰ 🛠️ 从零训练

### 1. 预训练（Pretrain）

从 43 万参数的模型开始，任务是给定前文，预测下一个 token。

```bash
export OMP_NUM_THREADS=4
python -m trainer.train --device cpu \
    --data dataset/pretrain.jsonl --out out/soma.pt \
    --width 64 --layers 2 --epochs 60 --lr 0.004
```

看看它学会了怎样续写。程序只打印新生成的部分：

```bash
python eval_llm.py --model out/soma.pt --prompt '你好'
```

### 2. 指令微调（SFT）

加载上一步的权重，用对话数据训练。模型会读入用户的问题，但只对助手的回答和结束标记计算损失。

```bash
python -m trainer.train --device cpu \
    --data dataset/sft.jsonl --init out/soma.pt \
    --out out/chat.pt --epochs 60 --lr 0.003
```

`--init` 读取已有模型的结构和权重，重新创建优化器，不是断点续训。每轮结束会替换 `--out` 指定的文件，做对照实验时请使用不同文件名。

## Ⅱ 🚀 模型推理

```bash
python eval_llm.py --model out/chat.pt --chat --prompt '你好'
```

```text
你好，我是索玛。
```

`--chat` 会加上和微调一致的对话前缀。默认贪心解码；可以用 `--temperature 0.8 --limit 64` 观察采样结果。上面的问题出现在训练集中，试着换一个问法，看看模型还能不能答对。

<a id="data"></a>

# 📌 数据介绍

## Ⅰ Tokenizer

直接使用 MiniMind 的 6400 词表 [tokenizer.json](model/tokenizer.json)，不需要另外下载。`0` 为填充，`1` 和 `2` 分别表示开始和结束。只复用分词器，不加载 MiniMind 的模型参数。

## Ⅱ 预训练数据

UTF-8 JSONL，每行一个独立样本。参考 [pretrain.jsonl](dataset/pretrain.jsonl)。

```json
{"text":"膜电位达到阈值时，神经元发放脉冲。"}
```

## Ⅲ 对话数据

参考 [sft.jsonl](dataset/sft.jsonl)。支持多轮 `role` / `content` 文本对话，不处理工具调用。

```json
{"conversations":[{"role":"user","content":"你是谁？"},{"role":"assistant","content":"我是索玛。"}]}
```

训练器按行识别格式。标签在数据层左移一次，右侧填充不参与损失。每行只保留前 `--length` 个预测位置，截断后没有监督目标的行会被跳过。长文请先切段，按需要打乱行序，并在训练前单独留出验证集。

换成自己的数据后，可以从默认的 243 万参数配置开始：

```bash
python -m trainer.train --data /path/to/pretrain.jsonl \
    --width 256 --layers 4 --batch 8 --length 128 \
    --epochs 1 --lr 0.0003 --out out/base.pt
```

<a id="model"></a>

# 📌 模型结构

## Ⅰ 一个 token，一个时间步

```mermaid
flowchart LR
    A[Token] --> B[Embedding] --> C[SpikingBlock × L] --> D[RMSNorm] --> E[共享词嵌入输出头] --> F[下一个 token]
    C -->|每层保留膜电位和脉冲| C
```

每个 `SpikingBlock` 里，当前输入与上一步的脉冲共同改变膜电位。下面几行对应 [模型源码](model/model_soma.py) 中的时间循环：

```python
voltage = decay * voltage + current + self.recurrent(spikes)
spikes = Spike.apply(voltage - 1.0)
voltage = voltage - spikes
```

1. **积累**：`current` 来自归一化后的输入投影，`decay` 是每个神经元独立学习的衰减系数。
2. **发放**：膜电位达到 1 时输出 1，否则输出 0。每个时间步最多发放一次。
3. **重置**：发放后减去 1，保留超过阈值的部分。例如积累到 1.3，发放后还剩 0.3。
4. **读出**：将脉冲线性投影后加回残差流，交给下一层。

阶跃函数几乎处处梯度为零。训练时 `Spike.backward` 用 `1 / (1 + 2|x|)²` 近似它的导数，`x` 为膜电位与阈值的差。梯度沿样本内的时间步反向传播（BPTT）。

## Ⅱ 模型配置

| 配置 | 隐藏维度 | 层数 | 参数量 | 单序列循环状态（FP32） |
| --- | ---: | ---: | ---: | ---: |
| Nano · 快速示例 | 64 | 2 | 434,496 | 1 KiB |
| Micro · 默认 | 256 | 4 | 2,427,136 | 8 KiB |

每层只需把两个 `[batch, width]` 张量传给下一个时间步。默认模型单序列的持久状态为 `2 × 4 × 256 × 4 = 8192` 字节，不随历史长度增长。它不包含权重、临时张量和训练时保存的反向传播状态。**状态固定不等于能精确回忆任意长度的历史。**

脉冲是二值的，膜电位、权重和残差流仍为浮点数。当前 PyTorch 实现执行稠密矩阵运算，不会自动跳过零脉冲，不能由发放率推算实际节能比例。

<a id="experiments"></a>

# 📌 实验记录

## Ⅰ 训练吞吐量

Micro，FP32，batch 8，序列长度 128，随机 token。每步包含前向、交叉熵、反向、梯度裁剪和 AdamW 更新。预热 1 步后计时 5 步，共 5120 个预测位置；不含数据加载和保存权重。

| 设备 | 后端 | 两次短测 tokens/s（首次 / 复测） |
| --- | --- | ---: |
| Intel Core i9-13900H | CPU，6 线程 | 3,096 / 5,083 |
| Apple M4 | CPU，4 线程 | 17,446 / 17,837 |
| Apple M4 | MPS | 13,718 / 12,792 |

用 [benchmark.py](benchmark.py) 复测：

```bash
python benchmark.py --device cpu --threads 4
python benchmark.py --device mps --threads 4
```

同一台 M4 上，短测中 CPU 比 MPS 快。当前时间循环包含很多小算子，调度开销可能影响结果。样本很短，不能外推到更大模型、长时间训练或其他硬件。

## Ⅱ 小样本记忆实验

按快速开始的命令，在 Apple M4 CPU 上训练 Nano。两阶段各 60 轮，每轮 1 个 batch。

| 阶段 | 最后一轮训练 loss | 最后一步平均发放率 |
| --- | ---: | ---: |
| 预训练 | 0.1999 | 21.7% |
| 对话微调 | 0.0027 | 18.7% |

`spike_rate` 统计各层脉冲的均值，包含右侧填充位置。这里的 loss 是训练集交叉熵，不是验证集 PPL。不同设备和依赖版本可能产生不同结果。

<a id="roadmap"></a>

# 📌 研究路线

- [x] 循环 LIF、替代梯度、流式生成、预训练与对话微调。
- [ ] 增加验证集 PPL 和断点续训，记录每层有效 token 的发放率。
- [ ] 在相同语料和相近参数量下，对比 LIF、GRU 与 Transformer。
- [ ] 改变关键信息与问题之间的距离，测量模型记忆随距离如何变化。
- [ ] 比较自适应阈值、多时间尺度和脉冲注意力。

# 致谢

感谢 [MiniMind](https://github.com/jingyaogong/minimind) 提供从零训练小模型的参考。`model/tokenizer.json` 原样取自 [MiniMind 7ba28a9](https://github.com/jingyaogong/minimind/tree/7ba28a9/model)，原项目许可见 [model/LICENSE.minimind](model/LICENSE.minimind)。
