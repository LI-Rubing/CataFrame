# CataFrame 实现规格（第一阶段：用均匀采样跑通全流程）

## 0. 项目目标

在 Cataract-101 白内障手术视频上，研究**选帧（keyframe extraction）方法**对小型视觉语言模型（VLM）做手术阶段识别的影响。

- 模型：Qwen3-VL-8B-Instruct，zero-shot，不做任何训练或微调。
- prompt 固定，所有实验共用同一个 prompt。
- 唯一的研究变量是"给模型哪几帧"。另外几个实验因素是：帧数 K、clip 长度、clip 数量、手术阶段。
- **第一阶段的任务**：用最简单的均匀采样（uniform）把整条流程跑通，并把选帧部分设计成可插拔的接口，之后组员各自实现其他选帧方法，直接替换即可。

整条流程：

```
原始视频 + 阶段标注
  → [1] 解析标注，得到逐帧阶段标签
  → [2] 统计各阶段时长
  → [3] 生成固定的 clip 列表（CSV）
  → [4] 对每个 clip 抽候选帧并缓存
  → [5] 选帧（可插拔，默认 uniform）
  → [6] VLM 推理（Qwen3-VL-8B）
  → [7] 解析输出、保存原始结果
  → [8] 评估与汇总
```

---

## 1. 运行环境与约束

**总原则：能轻量就轻量，优先保证尽快跑出第一批结果。** 第一阶段的目标是流程能跑通、结果可信，不追求工程上的完善。

- **不绑定特定平台**：代码要能在本地 GPU、实验室服务器或 Colab 上直接运行，不依赖某个平台特有的功能（例如不在主代码里写 Colab 挂载 Drive 的语句，这类代码只放在 notebook 里）。
- **依赖尽量少**：只用必需的库（torch、transformers、opencv-python、numpy、pandas、scikit-learn、matplotlib、Pillow；量化时再加 bitsandbytes）。不引入大型框架，也不搭复杂的配置系统，一个简单的 YAML 或命令行参数就够了。
- **所有路径**都通过配置文件或命令行参数传入，不要写死。
- **自动适配硬件**：
  - 有 GPU 就用 GPU；显卡支持 bf16 就用 bf16，否则用 fp16（例如 T4 只能用 fp16）。
  - 提供参数 `--quant {none,4bit,8bit}`，显存不够时可以量化，默认 `none`。
  - 模型名做成参数。**调试流程时先用小模型**（例如 Qwen3-VL-2B-Instruct），确认流程无误后再换成 8B 跑正式实验。
- **先小后大**：所有脚本都支持 `--limit N`，先用少量数据跑通、测速，再决定正式规模。默认配置就应该是小规模、几分钟内能出结果的设置。
- **能缓存就缓存**：抽好的帧、选帧结果、模型输出都存到磁盘，重复运行时不重新计算。
- **支持断点续跑**：运行中断（断线、显存溢出、手动停止）后重新运行时，已经有结果的 clip 自动跳过。
- 所有随机过程都要固定随机种子（默认 `seed=42`）。
- 仓库里**不能**放数据、视频、缓存帧和模型权重（`.gitignore` 里排除 `data/`、`cache/`、`results/`、`*.mp4` 等）。

---

## 2. 数据：Cataract-101

- 101 段白内障手术视频，720×540，25 fps，平均时长约 8 分钟，总共约 14 小时，压缩包约 9 GB。
- 标注给出的是**每个阶段在视频中的起始帧号**，不是逐帧标签；另有每段视频的元数据（帧数、帧率、主刀医生 ID、经验水平）和阶段名称表。
- 10 个阶段（编号和名称以数据集自带的阶段表为准）：Incision, Viscous agent injection, Rhexis, Hydrodissection, Phacoemulsification, Irrigation and aspiration, Capsule polishing, Lens implant setting-up, Viscous agent removal, Tonifying and antibiotics。

**给实现者的要求**：不要假设文件格式。先写一个小脚本，打印数据包里各 CSV 文件的文件名、分隔符、列名和前几行，确认格式之后再写解析代码。

---

## 3. 各模块详细说明

### [1] 解析标注 → 逐帧标签（`data_prep.py`）

- 根据"阶段起始帧"推出每一帧所属的阶段：从一个阶段的起始帧到下一个阶段起始帧的前一帧，都属于这个阶段。最后一个阶段延续到视频结束。
- 一个阶段在同一段视频里可能出现不止一次，要能正确处理。
- 第一个标注之前的帧，如果没有阶段，就标记为无标签，后续直接丢弃。
- 输出 `segments.csv`：每一行是一个**连续的同阶段片段**，列为 `video_id, phase_id, phase_name, start_frame, end_frame, duration_sec`。

### [2] 统计阶段时长（`stats.py`）

- 根据 `segments.csv` 统计每个阶段的片段数量和时长分布（最小值、中位数、平均值、最大值）。
- 统计每个阶段有多少片段的长度 ≥ 10 秒、≥ 30 秒、≥ 60 秒。
- 打印表格，并保存为 `phase_stats.csv` 和一张时长分布图（箱线图）。
- 这一步的结果用来决定 clip 长度和每阶段抽多少个 clip。

### [3] 生成 clip 列表（`make_clips.py`）

**clip 的定义**：从一个同阶段片段内部截出的一段固定长度的视频窗口，**必须完整落在同一个阶段内，不能跨阶段**。所以每个 clip 只有一个阶段标签。

- 参数：`clip_len_sec`（例如 10、30、60）、`stride_sec`（默认等于 `clip_len_sec`，即互不重叠）、`clips_per_phase`（每个阶段抽多少个 clip）、`split`、`seed`。
- 在每个同阶段片段里，按步长滑窗生成所有候选 clip。片段长度小于 `clip_len_sec` 的，不生成 clip，但要记录被跳过的数量。
- **数据划分按视频进行**，不能按帧或按 clip 随机划分。划分为：
  - `val`：约 10 段视频，用于预实验、调 prompt、测速度；
  - `test`：其余视频，用于正式结果。
  - 尽量让每个主刀医生在两个集合里都有视频（按医生分层）。划分结果保存为 `splits.json`，一旦生成就固定不变。
- 在每个集合中，**每个阶段随机抽取相同数量的 clip**（`clips_per_phase`），并尽量分散到不同视频上，避免某一段视频占太多。如果某个阶段的候选 clip 不够，就全部使用，并打印警告。
- 输出 `clips_{split}_len{L}.csv`：列为 `clip_id, video_id, phase_id, phase_name, start_frame, end_frame, clip_len_sec`。
- **这份 clip 列表生成一次之后就固定下来**，所有人、所有选帧方法都使用同一份。

### [4] 抽候选帧并缓存（`extract_frames.py`）

- 对 clip 列表中的每个 clip，按 `candidate_fps`（默认 5 fps）从视频中抽帧，作为"候选帧"。
  - 例如 10 秒的 clip 得到 50 帧候选，60 秒的 clip 得到 300 帧。
  - `candidate_fps` 要做成参数。
- 抽出来的帧缩放到最长边 `cache_size`（默认 448 像素），保持宽高比，存为 JPEG（质量 90）。
- 存储位置：`cache/frames/{clip_id}/{index:05d}.jpg`，并为每个 clip 保存一个 `meta.json`，记录每张候选帧对应的原始视频帧号。
- 已经缓存过的 clip 自动跳过。
- 使用 OpenCV（`cv2.VideoCapture`）读取视频。按帧号定位（seek）读帧要正确，必要时可以改为顺序读取。

### [5] 选帧（`selectors/`，可插拔）

所有选帧方法都实现**同一个接口**：

```python
# selectors/base.py
from typing import Protocol
import numpy as np

class FrameSelector(Protocol):
    name: str
    def select(self, frames: list[np.ndarray], k: int) -> list[int]:
        """
        frames: 一个 clip 的全部候选帧（RGB, HxWx3, uint8），按时间顺序排列
        k:      需要选出的帧数
        返回:   选中帧在 frames 中的下标，长度为 k，按时间升序排序，不能重复
        """
```

- 用一个注册表按名字取选帧器：

```python
SELECTORS = {"uniform": UniformSelector, ...}
selector = SELECTORS[args.selector]()
```

- **第一阶段只需要实现 `uniform`**：在 `[0, len(frames)-1]` 区间等间隔取 k 个下标（取整，并去重）。
- 选帧器只能看到帧本身，**不能看到标签、阶段名称或 clip 在整段视频中的位置**。
- 每次选帧的结果（选中的下标和对应的原始帧号）都要保存到结果文件中。
- 留好空文件或说明，方便组员新增选帧方法，例如 `selectors/histogram.py`、`selectors/sift_ransac.py` 等。**具体用哪些方法还没有确定**，第一阶段不要实现，只保证接口清楚、加新方法时不需要改主流程。

### [6] VLM 推理（`vlm.py`）

- 模型：`Qwen/Qwen3-VL-8B-Instruct`（**Instruct 版本，不要用 Thinking 版本**）。模型名做成参数，方便换成 2B 或 4B 做对照。
- 使用 Hugging Face `transformers` 加载（需要支持 Qwen3-VL 的较新版本）。通过 `processor.apply_chat_template` 构造多图输入：一条 user 消息里先放 K 张图片，再放文字 prompt。
- 图片分辨率：所有设置统一使用 `cache_size` 缩放后的图片，不要再放大。
- 解码：greedy（`do_sample=False`），`max_new_tokens` 设得较小（例如 10）。
- 支持按 batch 推理（batch 大小可配置）。如果显存不够，退回到 batch=1。
- 记录每个 clip 的推理耗时。

**固定 prompt**（放在 `prompts.py` 中，所有实验共用；阶段名称和编号以数据集阶段表为准）：

```
You are given {K} frames, in temporal order, from a short clip of a cataract surgery video.
Which surgical phase is shown in this clip? Choose exactly one of the following phases:

1. Incision: <一句话描述>
2. Viscous agent injection: <一句话描述>
3. Rhexis: <一句话描述>
...
10. Tonifying and antibiotics: <一句话描述>

Answer with the phase number only.
```

- 每个阶段的一句话描述由小组成员撰写（描述这个阶段在做什么、用什么器械），写在 `prompts.py` 中。prompt 只能根据 val 集上的结果修改，**不能根据 test 集的结果去调**。
- `prompts.py` 中保存一个 `PROMPT_VERSION` 字符串，写进每条结果记录，方便追踪。

**text-only 对照**：同一个 prompt（把 "You are given {K} frames…" 改成不提图片的问法，例如 "This is a short clip of a cataract surgery video."），**不附任何图片**。因为每个 clip 的输入完全相同，所以只需调用模型一次，然后把这个答案作为所有 clip 的预测来计算指标。

### [7] 输出解析与结果保存（`run.py`）

- 解析规则：在模型输出中找到第一个 1–10 之间的整数，作为预测的阶段编号。找不到就记为 `invalid`，在计算指标时算作错误，并单独统计 invalid 比例。
- 每个 clip 的结果追加写入一个 JSONL 文件，**每处理完一个 clip 就写一行**（这样断线后不会丢失已有结果）：

```json
{
  "clip_id": "...", "video_id": "...", "phase_id": 5,
  "selector": "uniform", "k": 4, "clip_len_sec": 10,
  "selected_indices": [0, 16, 33, 49], "selected_frame_numbers": [ ... ],
  "model": "Qwen/Qwen3-VL-8B-Instruct", "quant": "4bit", "prompt_version": "v1",
  "raw_output": "5", "pred_phase_id": 5, "valid": true,
  "latency_sec": 1.8
}
```

- 结果文件命名：`results/{split}/{selector}_k{K}_len{L}_{model_short}.jsonl`。
- **断点续跑**：开始运行时，先读取已有的结果文件，跳过已经完成的 `clip_id`。

主程序的命令行示例：

```bash
python run.py --split val --selector uniform --k 4 --clip_len 10 \
    --model Qwen/Qwen3-VL-8B-Instruct --quant 4bit --limit 20
python run.py --split test --selector uniform --k 4 --clip_len 10
python run.py --split test --text_only
```

- `--limit N`：只跑前 N 个 clip，用于快速测试流程和测速。

### [8] 评估（`evaluate.py`）

对每个结果文件计算：

- Accuracy
- Macro-F1
- 每个阶段的 precision、recall、F1
- 混淆矩阵（保存为图片）
- 预测分布：模型预测了每个阶段多少次（用来发现模型是否总猜同一个阶段）
- Invalid 输出的比例
- 平均推理耗时

另外生成一张**汇总表** `results/summary.csv`：每一行是一个实验设置（selector, K, clip_len, model），每一列是上面的主要指标。这样之后加入新的选帧方法时，重新运行 `evaluate.py` 就能自动更新整张对比表。

同时在汇总中列出两个参考值：

- 随机猜测的准确率（1/10）；
- "总是预测最常见阶段"的准确率（直接根据测试集标签计算）。

---

## 4. 实验因素（之后要跑的组合）

第一阶段只需要保证以下这些都能**通过参数切换**，不需要一次全部跑完：

| 因素 | 取值 |
|---|---|
| 选帧方法 `--selector` | uniform（第一阶段），其余方法待定 |
| 帧数 `--k` | 2, 4, 6 |
| clip 长度 `--clip_len` | 例如 10, 30, 60 秒（根据 [2] 的统计结果最终确定） |
| clip 数量 `--clips_per_phase` | 根据测速结果决定 |
| 模型 `--model` | 主实验 8B，可以用 2B/4B 做对照 |

按阶段的分析通过 `evaluate.py` 中的逐阶段指标实现。

**补充实验（之后再做，第一阶段不实现）**：在 prompt 中加入时序上下文（例如前一个阶段），观察结果如何变化。主实验中不加入上下文，因为上下文会让模型依赖阶段顺序，从而掩盖选帧的影响。

---

## 5. 仓库结构

```
CataFrame/
├── README.md
├── SPEC.md                # 本文件
├── requirements.txt
├── configs/
│   └── default.yaml       # 路径、seed、candidate_fps、cache_size 等
├── data_prep.py           # [1] 解析标注 → segments.csv
├── stats.py               # [2] 阶段时长统计
├── make_clips.py          # [3] 划分数据 + 生成 clip 列表
├── extract_frames.py      # [4] 抽候选帧并缓存
├── selectors/
│   ├── __init__.py        # SELECTORS 注册表
│   ├── base.py            # FrameSelector 接口
│   └── uniform.py         # [5] 均匀采样
├── prompts.py             # 固定 prompt 和 PROMPT_VERSION
├── vlm.py                 # [6] 模型加载与推理
├── run.py                 # [7] 主流程
├── evaluate.py            # [8] 评估与汇总
└── notebooks/
    └── quickstart.ipynb   # 可选：安装依赖、跑通一遍（需要时在这里加 Colab 挂载 Drive 等平台相关代码）
```

---

## 6. 第一阶段的验收标准

1. `data_prep.py` 和 `stats.py` 能正常运行，并输出各阶段时长统计表。
2. 生成 val 集的 clip 列表（10 秒 clip，每阶段 10 个），并完成帧缓存。
3. 用 `uniform`、K=4，在 val 集上跑完 `run.py --limit 100`，结果写入 JSONL，中断后重新运行能接着跑。
4. text-only 对照能跑通。
5. `evaluate.py` 能输出各项指标、混淆矩阵和 `summary.csv`。
6. 打印每个 clip 的平均推理时间，用来估算正式实验的总耗时。
7. 新增一个选帧方法时，只需在 `selectors/` 中加一个文件并在注册表里登记，主流程完全不用改。
