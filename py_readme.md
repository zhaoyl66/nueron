# 数据集构建与神经元计算使用说明

## 环境安装

```bash
pip install -i https://test.pypi.org/simple/ keyneuron==0.0.2
```

---

## 数据准备流程

### 第一步：过滤原始数据

从 `train.jsonl` 中过滤掉无问题的行，输出前 35 条有效数据：

```bash
python data/filter_train.py
```

输出：`data/train_filtered.jsonl`（只保留 `output` 不为 `原文中无问题。` 的行）

---

### 第二步：转换为 KeyNeuron 所需格式

将 `train_filtered.jsonl` 转换为 multi-choice QA 格式：

```bash
python data/convert_train_filtered.py
```

输出：`data/train_filtered_multi_choice_qa.json`

**转换逻辑：**

每条数据的 `output` 字段是一个 JSON 数组，每个元素包含：

| 字段 | 说明 |
|---|---|
| `文件内容中存在问题原文内容` | 存在问题的原文片段，用于构建题干 |
| `存在问题` | 问题描述，作为正确选项 |
| `依据` | 法规依据，作为 `relation_name` |

每条 issue 生成一道选择题：
- **题干**：`关于以下原文内容：「{原文片段}」以下哪项描述了该原文内容存在的问题？`
- **选项**：正确的「存在问题」文本 + 3 个来自其他 issue 的干扰项
- **变体**：用 3 种不同 prompt 模板各生成一次，每次重新打乱选项，确保正确答案字母不同

其他数据集的转换：

```bash
python data/convert_concepts.py    # → data/concepts_multi_choice_qa.json
python data/convert_intention.py   # → data/intention_multi_choice_qa.json
python data/convert_tests.py       # → data/tests_multi_choice_qa.json
```

---

## 神经元计算

### 运行 KeyNeuron Pipeline

```bash
python run_keyneuron.py \
    --data data/train_filtered_multi_choice_qa.json \
    --model meta-llama/Llama-2-7b-chat-hf \
    --result_dir results/train_filtered/
```

所有参数均有默认值，最简运行：

```bash
python run_keyneuron.py
```

### 参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--data` | `data/train_filtered_multi_choice_qa.json` | 输入数据集路径 |
| `--model` | `meta-llama/Llama-2-7b-chat-hf` | HuggingFace 模型 ID，推荐使用指令微调模型 |
| `--result_dir` | `results/` | 输出目录 |
| `--attr_threshold` | `0.2` | 神经元归因分数相对阈值（× 最大分数），用于初筛 |
| `--common_threshold` | `0.3` | 出现在超过该比例查询中的神经元视为通用神经元 |
| `--top_v` | `20` | 每条查询最终保留的关键神经元数量 |
| `--batch_size` | `8` | integrated gradients 计算的批大小 |
| `--steps` | `16` | integrated gradients 的积分步数，越大越精确但越慢 |

---

## 输出文件

运行完成后，`result_dir` 目录下生成三个文件：

### `neuron_attr_score.json`（JSONL）

每行对应一条查询的原始神经元归因分数：

```json
{"uuid": "...", "neurons": [[layer, pos], ...], "attr_scores": [...], "neuron_freq": [...]}
```

- `neurons`：神经元坐标列表，每个元素为 `[层索引, 层内位置]`
- `attr_scores`：对应神经元的归因分数
- `neuron_freq`：该神经元在该查询的多个 prompt 变体中出现的频次

### `common_neuron.json`

跨查询的通用神经元（出现频率超过 `common_threshold`）：

```json
{"common_neuron": [[layer, pos], ...]}
```

### `key_neuron.json`（JSONL）

每行为一条查询的关键神经元（已排除通用神经元，按 NAICA 分数降序）：

```json
{"uuid": "...", "neurons": [[layer, pos], ...], "scores": [...]}
```

**NAICA 分数** = 归因分数（NA）× `log(查询总数 / 神经元出现次数)`，同时衡量神经元的重要性与查询特异性。

---

## 完整示例

```bash
# 1. 过滤数据（已有 train_filtered.jsonl 可跳过）
python data/filter_train.py

# 2. 转换格式
python data/convert_train_filtered.py

# 3. 计算神经元
python run_keyneuron.py \
    --data data/train_filtered_multi_choice_qa.json \
    --model /data2/zyl2023/pretrained_models/Qwen3-4B-Instruct \
    --result_dir results/train_filtered/ \
    --top_v 20 \
    --steps 16
```
CUDA_VISIBLE_DEVICES=0 nohup python run_keyneuron.py \
    --data /data2/zyl2023/projects/neuron/qrneuron/data/all_multi_choice_qa.json \
    --model /data2/zyl2023/pretrained_models/Qwen3-4B-Instruct \
    --result_dir results/all_common/ \
    --top_v 20 \
    --batch_size 1 \
    --steps 16 > intention.log 2>&1 &