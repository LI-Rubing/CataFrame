# CataFrame

Effect of keyframe selection on zero-shot surgical phase recognition with a small VLM
(Qwen3-VL-Instruct) on Cataract-101. See `SPEC.md` for the full specification.

## What is in git and what you must create yourself

| in git (fixed, do not regenerate) | not in git (create locally) |
|---|---|
| code, `configs/`, `notebooks/` | `data/`: the Cataract-101 videos (~9 GB zip, ~17 GB after unzipping) |
| `meta/splits.json`, `meta/clips_*.csv`: the fixed val/test split and clip lists | `cache/`: extracted candidate frames, rebuilt by `extract_frames.py` |
| `meta/segments.csv`, `meta/videos.csv`, `meta/phase_stats.csv` | `results/`: your own run outputs |
| | your Python environment (`pip install -r requirements.txt`) |

The videos are not redistributed here. Download them from the official dataset page. Frames are
not shared either: `extract_frames.py` rebuilds exactly the same frames from the videos and the
fixed clip lists.

## Setup from a fresh clone

**1. Environment**

```bash
pip install -r requirements.txt          # transformers must support Qwen3-VL (>= 4.57)
pip install bitsandbytes                 # optional, only for --quant 4bit|8bit
```

**2. Dataset** (Cataract-101, CC BY-NC 4.0, http://ftp.itec.aau.at/datasets/ovid/cat-101/)

```bash
mkdir -p data && cd data
curl -LO http://ftp.itec.aau.at/datasets/ovid/cat-101/downloads/cataract-101.zip   # 8.96 GB
unzip cataract-101.zip -x "__MACOSX/*" && cd ..
```

Expected layout. These paths are the defaults in `configs/default.yaml`. If your copy lives
elsewhere, pass `--videos_dir`, `--annotations_csv`, etc.

```
data/cataract-101/
├── annotations.csv  phases.csv  videos.csv  README.md  LICENSE.txt
└── videos/case_269.mp4 … case_934.mp4      (101 videos, 25 fps, 720×540)
```

Optional check: `python data_prep.py --check_videos` compares each video's frame count with
the annotations and should report 0 mismatches. It also rewrites `meta/segments.csv` and
`meta/videos.csv`, which are deterministic, so `git diff meta/` should stay empty.

**3. Candidate frames.** Extract them once per clip list you need:

```bash
python extract_frames.py --split val  --label_set rel4    # 64 clips,  ~70 MB
# final results only: the 400-clip test list
python extract_frames.py --split test --label_set rel4 --list_tag n100    # ~440 MB
```

Frame settings are part of the experiment. Keep the defaults so that everyone's frames are
identical:

| setting | value | meaning |
|---|---|---|
| `candidate_fps` | 5 | candidate frames per second of clip (10 s clip → 50 candidates) |
| `cache_size` | 448 | longest image side in pixels (never upscaled) |
| `jpeg_quality` | 90 | JPEG quality of cached frames |
| `clip_len` | 10 | seconds; must match the clip list file name (`_len10`) |

Frames go to `cache/frames/{clip_id}/` together with a `meta.json` that holds the original
frame numbers. A clip that already has its `meta.json` is skipped, so the command can be
re-run safely after an interruption. If you change any frame setting, delete `cache/` first.

**4. Run and evaluate**: see *Label sets* below and `notebooks/quickstart.ipynb`.

**Do not run `make_clips.py`** after a fresh clone. The split and clip lists in `meta/` are
fixed so that all results are comparable. `make_clips.py` refuses to overwrite them without
`--force`.

Paths and defaults are in `configs/default.yaml`; every value can be overridden on the
command line (`--videos_dir ...`).

## Pipeline (how `meta/` was built; for reference)

```bash
python inspect_data.py                    # print CSV formats of the dataset (check first)
python data_prep.py                       # [1] meta/segments.csv, meta/videos.csv
python stats.py                           # [2] meta/phase_stats.csv + boxplot
python make_clips.py --split val --clip_len 10 --clips_per_phase 10   # [3] meta/splits.json + clip list
python extract_frames.py --split val --clip_len 10                    # [4] cache/frames/...
python run.py --split val --selector uniform --k 4 --clip_len 10 --limit 100   # [5-7]
python run.py --split val --clip_len 10 --text_only                   # text-only control
python evaluate.py                        # [8] results/summary.csv + per-file plots
```

- Debug with `--model Qwen/Qwen3-VL-2B-Instruct` (default), then
  `--model Qwen/Qwen3-VL-8B-Instruct` for the real experiments.
- `--quant 4bit|8bit` needs `bitsandbytes`. bf16 is used on GPUs with compute capability
  >= 8 (A100, RTX 30xx/40xx), fp16 otherwise (T4, V100, P100), fp32 on CPU.
- `--limit N` runs only the first N clips. The clip lists are ordered round-robin over
  phases, so the first N clips stay phase-balanced.
- Interrupted runs resume: `run.py` skips `clip_id`s already in the JSONL file.
- Clips are cut only from the inner part of each phase segment: `--margin_sec 1` (default) drops
  1 s at both ends, because phase boundaries are only accurate to ±1 s (dataset README) and the
  last phase runs to the end of the video.
- Fixed clip lists: `val` 10 s × 10 clips/phase (prompt tuning, speed tests);
  `test` 10 s × 50 clips/phase = 500 clips from 91 videos (final results only).
- `notebooks/quickstart.ipynb` runs everything once (with optional Colab/Drive cells).
- `meta/splits.json` and `meta/clips_*.csv` are created once and then fixed; everyone uses
  the same files (they are small and are meant to be committed). `make_clips.py` refuses to
  overwrite a clip list unless `--force` is given.

## Label sets (which phases are classified)

`--label_set` (default in `configs/default.yaml`: `rel4`) chooses the classes, defined in
`label_sets.py`:

| label set | classes | chance |
|---|---|---|
| `rel4` (main) | 1 Rhexis (phase 3) · 2 Phacoemulsification (5) · 3 Irrigation and aspiration (6 + 9 merged) · 4 Lens implantation (8) | 25 % |
| `all10` | the 10 original phases | 10 % |

`rel4` follows the four medically relevant phases defined with medical experts by the dataset's
own authors (Ghamsarian et al., "Relevance Detection in Cataract Surgery Videos by
Spatio-Temporal Action Localization", ICPR 2020; dataset CatRelDet), where irrigation-aspiration
and viscoelastic suction form one class. Clips of other phases are not used. A merged class takes
equal shares of clips from its phases. Clip lists and result files of `rel4` carry the suffix
`_rel4`; `all10` files keep their original names.

Fixed `rel4` clip lists:

| list | clips | use |
|---|---|---|
| `val` | 16/class = 64 (10 videos) | prompt tuning, hyperparameters, speed tests |
| `test --list_tag n100` | 100/class = 400 (91 videos) | **final results** |
| `test` | 50/class = 200 (89 videos) | the first 200 clips of `n100`; kept for reference |

`--list_tag` selects a clip list by the suffix of its file name
(`meta/clips_test_len10_rel4_n100.csv`). It is accepted by `extract_frames.py`,
`check_selectors.py` and `run.py`, which also adds it to the result file name. With 400 clips the
standard error of an accuracy around 0.4 is about 2.4 points instead of 3.5. Frames cached for the
200-clip list are reused.

```bash
python make_clips.py --split val  --label_set rel4 --clips_per_phase 16
python make_clips.py --split test --label_set rel4 --clips_per_phase 50
python make_clips.py --split test --label_set rel4 --clips_per_phase 100 --list_tag n100
python extract_frames.py --split val --label_set rel4
python run.py --split val --label_set rel4 --k 4 --model Qwen/Qwen3-VL-8B-Instruct
```

## Adding a frame selection method

1. Copy `frame_selectors/_template.py` to e.g. `frame_selectors/histogram.py`, implement
   `select(frames, k, query=None) -> list[int]` (RGB uint8 frames in temporal order; return k
   sorted, distinct indices; look only at pixels). `query` holds the prompt's descriptions of all
   classes, for query-aware methods; other methods ignore it.
2. Register it in `frame_selectors/__init__.py`: `SELECTORS["histogram"] = HistogramSelector`.
3. Test it without a GPU: `python check_selectors.py --selectors histogram`. It checks the
   output, measures the selection time and saves pictures of the selected frames in
   `results/selector_check/`.
4. `python run.py --selector histogram --k 4 ...` then `python evaluate.py`.

Put hyperparameters in the method's name (`motion_max_w5`), because result files are named after
it. You never have to clear the selection cache by hand. Selections are recomputed when the method's
file (or a file in `frame_selectors/` that it imports at the top), its instance attributes, the
class descriptions or the frame extraction settings change, and `run.py` then refuses to add to a result file made with the old version: rename or delete that
file. If a method's settings live outside the instance, or its attributes are not JSON-compatible,
add a method `cache_parameters()` that returns all settings as a dictionary.

### Methods that ask the model (HypoKFS-style)

A method may ask the VLM itself while it selects frames. Set `uses_model = True` in the class
and add a `scorer` argument:

```python
class MySelector:
    name = "my_method"
    uses_model = True

    def select(self, frames, k, query=None, scorer=None):
        probs = scorer.class_probs([[frames[i]] for i in range(0, len(frames), 5)])
        ...  # probs[j]: the model's probabilities of the 4 classes for that frame alone
```

- `scorer.class_probs(frame_lists)` takes a list of frame lists and returns, for each, the
  probabilities of the answer options with the experiment's own prompt for that many frames.
  It needs a label set with at most 9 classes (`rel4`). It never knows the correct class.
- Every call is counted. Result records get `select_model_calls` (inputs scored) and
  `select_model_images` (images in them); `select_sec` includes the model time, so the cost of
  asking the model shows up in the comparison with cheap methods.
- Selections depend on the model, so the model name, quantisation and prompt version are part
  of the selection cache key.
- `check_selectors.py` gives these methods a fake model (made-up probabilities): it checks the
  rules but not whether the method works. Try it for real with `run.py --limit 8` on `val`.

The package is called `frame_selectors/` rather than `selectors/` (as in SPEC.md) because a
top-level `selectors` package shadows Python's standard-library `selectors` module, which
`subprocess`, torch and transformers import.

## Running many settings

Loading the model takes about a minute, so use `sweep.py` to run several methods and K values
with one load:

```bash
python sweep.py --selectors uniform uniform_ends --ks 2 4 6 --text_only \
    --split val --label_set rel4 --model Qwen/Qwen3-VL-8B-Instruct
python evaluate.py
```

Without `--selectors` it runs every registered method. All other arguments go to `run.py`, and the
result files are the same as with `run.py`, so an interrupted sweep continues where it stopped.
A setting that fails does not stop the others; failures are listed at the end.

## Class probabilities and calibration

For label sets with at most 9 classes (`rel4`), every record also stores `probs`, the probability
of each answer option: a softmax over the option tokens "1", "2", ... at the first generated
position. It comes from the same `generate()` call as the text answer, so it costs nothing extra.
`all10` has no probabilities, because "10" starts with the same token as "1".

The model prefers some classes whatever the images show. `evaluate.py` corrects this in two ways.
Both divide `probs` by an estimate of that preference before taking the most probable class
(contextual calibration, Zhao et al., ICML 2021), and neither uses the label of any clip:

| name | divides by | extra cost |
|---|---|---|
| `cal_grey` | the probabilities for K grey images with the same prompt (`cf_probs`) | one model call per run |
| `cal_mean` | the mean probabilities of `uniform` on `val`, with the same K, model and prompt | none |

- `cal_mean` needs the `uniform` results on the full `val` list (64 clips), also for `test`. All
  selection methods share this prior.
- `cal_mean` assumes that all classes are equally frequent, which is true for our clip lists.
- `cal_grey` can over-correct: with Qwen3-VL-2B and K = 6 it turned 57 of 64 answers into "Lens
  implantation", because any real image raises that class compared with a grey one.

| columns in `summary.csv` | prediction |
|---|---|
| `accuracy`, `macro_f1` | the generated number (as before) |
| `prob_*` | most probable class; `prob_agreement` is the share of clips where it equals the generated number and should be close to 1 |
| `cal_grey_*`, `cal_mean_*` | most probable class after calibration |

`*_mean_logp` is the mean log-probability of the true class. Result files made before
probabilities were saved can be evaluated, but not resumed: rename or delete them.

## Outputs

| file | content |
|---|---|
| `meta/segments.csv` | contiguous same-phase segments |
| `meta/phase_stats.csv`, `meta/phase_durations.png` | phase duration statistics |
| `meta/splits.json` | video-level val/test split (stratified by surgeon) |
| `meta/clips_{split}_len{L}[_{label_set}][_{list_tag}].csv` | fixed clip lists |
| `cache/frames/{clip_id}/` | candidate frames (JPEG) + `meta.json` with original frame numbers |
| `results/{split}/{selector}_k{K}_len{L}[_{label_set}][_{list_tag}]_{model}.jsonl` | one record per clip |
| `results/selector_check/` | pictures of selected frames from `check_selectors.py` |
| `results/{split}/eval/` | per-phase metrics and confusion matrix per result file (`*_cal_*`: after calibration) |
| `results/summary.csv` | one row per setting: accuracy, macro-F1, invalid rate, latency, baselines |

## Notes from the first test run (2026-12, val, 4× P100 12 GB)

- 60 s clips are not feasible: Capsule polishing has no segment >= 60 s and Viscous agent
  injection has only 2 (see `meta/phase_stats.csv`). For 30 s clips Capsule polishing has only
  15 non-overlapping clips in the whole dataset.
- Speed (K=4, batch 1, fp16): 2B ≈ 0.9 s/clip on one P100; 8B ≈ 2.9 s/clip split over two
  P100s, about the same in 4-bit on one P100. Model loading takes about 1 min.
- `all10`, prompt v1: both 2B and 8B answer "5" (Phacoemulsification) for most clips
  (val accuracy ≈ 0.10, same as text-only). fp16 and fp32 give identical outputs and the model
  does describe the images correctly, so this is model behaviour, not a pipeline bug. This is
  why the main label set became `rel4`.
- `rel4`, 8B, uniform (the version now called `uniform_ends`), val (64 clips), prompt v2:
  accuracy 0.375 / 0.391 / 0.438 for K = 2 / 4 / 6 (text-only 0.25). Irrigation and aspiration
  is almost always predicted as Phacoemulsification. Note that val is small (SE ≈ 6 points).
- Multi-GPU loading (`device_map="auto"`) needs `psutil`.

## Prompt

`prompts.py` holds the fixed prompt and `PROMPT_VERSION`. The `all10` phase descriptions (`v1`)
follow the official phase definitions in the dataset paper (Schoeffmann et al., MMSys'18,
Sec. 2.2: same hospital and annotator as the labels), rephrased around what is visible
(instruments, state of the lens). Notes from the paper: Viscous agent injection happens twice
(before the rhexis and again before the lens implant) and both share one label because they look
the same; "Tonifying" means hydrating the corneal incisions so they swell shut. The `rel4`
descriptions (`v2-draft`) additionally stress the cues that separate Phacoemulsification from
Irrigation and aspiration: whether the lens nucleus is still there, and which handpiece is used. The team should
review the descriptions and bump the version on every change. Tune the prompt only
on `val`, never on `test`.


我把最新版本拉下来了，和我上次推的 5500dd9 一样，这段时间没有别人改过。下面是逐章检查的结果，按你问的四类整理，行号都对应 main.tex。

一、根本没写的
位置	现状
标题和作者（第 24–25 行）	标题只有 "CataFrame"，作者是空的。页眉写着 "Working draft"
摘要（第 27 行）	还是 "Working paper draft…"，而且写着 "selection method … remain under development"，和现在的内容不符
引言最后一段（第 55–56 行）	占位符，应该写主要发现和贡献列表
6.7 Phase-centered 分类（第 836 行起）	只有方法描述，结果是 "[Results to be added.]"
7 讨论	只有 4 条要点，外加我加的 Limitations 段
8 结论	只有一句占位
二、写了，但明显是早期版本，没跟上后来加的内容
引言承诺的概念，正文没有兑现（第 51–53 行）
引言说要用 "substitutability" 和 "retention value" 来分析证据，并说定义在第 4 章。但第 4 章一次都没出现这两个词。
引言还说用了 "visual verification"，指的是 4.3 的 AI 视觉审查，这部分的状态还没定。
第 3 章 Splits 和事实矛盾（第 128 行左右）
原文写 "test videos are used only for final evaluation"。
但 Limitations 写了 test91 在开发中被看过；6.4 的 transition 变体也是看着 test 结果调的。两处说法互相打架。
第 3 章评估指标承诺了没做的东西（第 150 行）
写了 "boundary diagnostics in further analysis"，但全文没有边界诊断。
写了逐实例恢复（one-to-one match at IoU 0.25），但只在 4.1 的 val 上用过，test 上没有报告。
4.4 小结只总结了前一半
只有三条：压缩退化、相似度、变化帧覆盖边界。
4.3 后半部分加的"视觉内容审查"结论没有写进小结。
6.2 主表的 PRISM 没有讨论
PRISM 是后来加的基线，表里有一行，但结果段只讨论了 VideoSum，完全没提 PRISM。
6.2 说 "Edit and F1@10 remain auxiliary diagnostics"（第 554 行），但 test 上从来没有报告这两个指标。
6.4 的 transition 变体没有定义
"transition penalty"、"before/after retention around candidate transitions" 在方法章节里从没介绍过，读者不知道是什么。
而且 "Before/after retention" 在 4 个指标上都超过了 Ours。审稿人一定会问：为什么不用它？现在只有一句"看过 test 所以不换"。
第 5 章缺计算成本：删掉旧 6.7 之后，全文没有选帧耗时或显存的数字。
三、写得有问题的
位置	问题
6.1 EFS（第 548 行）	没有引用，也没说 EFS 是什么方法的缩写，只写了 "a reimplementation of the original method"
6.1 VideoSum	用脚注放 arXiv URL，没有进参考文献，和其他基线的引用方式不一致
6.1 DINO clustering	写的是 "DINO-small features"，方法章节用的是 DINOv2-small，名字不一致
主表标题（第 558 行）	还有 "Historical DINO, BLIP, QCA, and EFS runs retain documented sampling…"，上次去 AI 痕迹时漏了
6.4 消融	没有配对区间，结论却写 "support"。6.2 和 6.3 都有区间，这里没有
6.5 / 6.6（我们的）和主表	方法名不统一：主表叫 DINO clustering、BLIP Top-K；我们图里叫 DINOv2 coverage、BLIP top-k，是两套不同的实现。6.5 正文没有说明这一点
第 5 章 "two-frame units"（第 484 行）	说是为了 "preserve the downstream processor's temporal grouping"，但没解释原因。其实是 Qwen 视频输入每两帧合成一组，应该明说
第 5 章（第 481 行）	"The budget follows the existing approximately 0.25 fps protocol"，"existing" 指的是哪个协议，没交代
4.1（第 276 行）	"since the model can still guess the typical surgical sequence" 是推测，没有证据支持
4.3 视觉内容审查	由 AI 打标签，等你们决定是人工重标、抽查，还是降级处理
四、AI 痕迹仍然很重的
上次处理了 4、6 章的结果段，剩下的主要在下面几处：

引言第 3–4 段（第 39–53 行）：
抽象术语堆叠，比如 "Rather than attributing universal assumptions about frame redundancy to existing selectors, we treat representative selection objectives as controlled diagnostic probes"、"defined relative to the task, downstream model, and retained context"。
读起来空泛，没有具体内容。
第 3 章评估指标段（第 150 行）：
一段话塞了任务拆分、指标定义和限定说明，例如 "provide complementary downstream evaluation evidence rather than complete measures of either capability"。
是典型的 AI 长句。
第 5 章方法的防御式否定句，几乎每段都有一句"不做什么"：
"it does not predict surgical phases or require their boundaries"
"Neither stage accesses ground-truth labels…"
"A node is a compression unit and carries no predicted surgical phase label."
"This signal … does not provide a surgical boundary annotation."
合并成一句说明就够了。
6.1 基线列表：
每条都带限定，例如 "excludes KTV's token-pruning stage"、"Hugging Face/BLIP adaptation"。
PRISM 那段还有 "official-code adaptation… adds an average of 34.16 frames beyond that set"。
全文否定句：仍有约 40 处（not / does not / cannot），主要分布在引言、第 3 章和第 5 章。
建议的分工
我可以直接改：
第三类的主表标题、DINO 名称、"existing"、"two-frame units" 的解释、4.1 的推测句；
第二类的 Splits 矛盾、指标段承诺、4.4 小结、PRISM 讨论；
第四类的引言、指标段、方法章节去 AI 化；
起草摘要、引言结尾、讨论、结论。
需要组员提供信息：
EFS 是什么方法、引用哪篇；
VideoSum 的正式文献；
transition 变体的定义；
6.4 的配对区间；
选帧耗时；
PR #6 的结果；
4.3 的标注怎么处理；
作者信息。
要我先把"我可以直接改"的部分改掉吗？摘要、引言结尾、讨论和结论我会先用中文给你看草稿，确认后再写进论文。





