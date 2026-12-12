# Reproduce the frame selectors

Run model inference only on the designated HAPI Linux CUDA host. All selectors
use the existing fixed clip lists; do not rebuild `meta/`. No training is used.

## Setup

On the remote host, use Python 3.11 and a CUDA 12.8 compatible PyTorch environment:

```bash
python -m pip install -r requirements-selectors.txt
export CATAFRAME_REMOTE_RUN=HAPI
export CUDA_VISIBLE_DEVICES=0  # choose a verified available GPU
```

Reuse model snapshots already in the remote Hugging Face cache where available.
The model IDs and immutable revisions below must be preserved. In the internal
HAPI environment, acquire missing snapshots through the existing HOPE Hub tooling;
use the platform's documented procedure. No login credentials or models are bundled.
With complete snapshots cached, `HF_HUB_OFFLINE=1` prevents network fetching.

Prepare Cataract-101 at the paths in `configs/default.yaml`, or override the data
paths as described in README. Extract the fixed candidate frames on the remote host:

```bash
python extract_frames.py --split val --label_set rel4
python extract_frames.py --split test --label_set rel4 --list_tag n100
```

The setting is 10-second phase-interior clips, 5 fps, approximately 50 RGB candidates,
448-pixel longest side, JPEG quality 90. Val has 64 clips; test n100 has 400 clips.
This evaluates clip classification, not whole-video phase segmentation.

### Experiment 1: whole phase with context (`ctx25`)

The main setting of experiment 1. Each sample is one whole rel4 phase segment plus 25% of
its length of neighbouring video on each side (clipped at the video ends), so the target
phase fills about two thirds of the sample (0.67-0.80). Every rel4 segment of the split is
used, no sampling: val 54, test 482 (I/A 201, Rhexis 94, Lens 94, Phaco 93). Samples last
12-730 s; candidates are taken at 2 fps (24-1459 per sample, median 131). The prompt asks
"Which surgical phase takes up most of this segment?" (recorded as
`prompt_version = v2-draft+majority`); the default prompt is unchanged. Report macro-F1,
since the classes are not balanced. The design follows untrimmed video classification
(ActivityNet, Caba Heilbron et al., CVPR 2015) and the context extension of SSN (Zhao et
al., ICCV 2017).

The fixed lists are `meta/clips_{val,test}_lenphase_rel4_ctx25.csv`. They were made with
`python make_clips.py --split {val,test} --label_set rel4 --clip_len 0 --context 0.25
--clips_per_phase 0`; do not rebuild them. Run and analyse:

```bash
python extract_frames.py --split val --label_set rel4 --clip_len 0 --list_tag ctx25
python sweep.py --split val --label_set rel4 --clip_len 0 --list_tag ctx25 --ks 2 4 6 \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --selectors uniform sharpness_uniform hist_coverage motion_max motion_min dinov2_coverage oracle \
  --text_only
python analyze.py --split val --label_set rel4 --clip_len 0 --list_tag ctx25
```

Run test only once, after val, with `--split test`. The BLIP-based methods and
`dafs_cached` (at most 64 candidates) are not part of experiment 1. The complete experiment
(all methods, the ctx0 and 10-second controls, the position hint and video input) is one
Slurm script; see `docs/EXPERIMENT1.md`.

## Methods

| Registry name | Selection policy | Extra model |
|---|---|---|
| `uniform` | Equal-interval midpoints | None |
| `uniform_ends` | Uniform positions including endpoints | None |
| `sharpness_uniform` | Sharpest frame in each equal temporal interval | None |
| `hist_coverage` | Histogram coverage with temporal intervals and clarity term | None |
| `dinov2_coverage` | DINOv2 feature coverage with the same interval objective | DINOv2 small |
| `dafs_cached` | Official DAFS option-attention scoring/pooling over fixed candidates | Qwen3-VL 2B |
| `focus_blip_hf` | Pinned FOCUS policy with Hugging Face BLIP ITM scores | BLIP ITM large |
| `blip_topk_hf` | Top K over all candidates using the same BLIP scores | BLIP ITM large |
| `bolt_blip_hf` | BOLT inverse transform sampling over the same BLIP scores | BLIP ITM large |
| `random_s0` … `random_s4` | K random frames, one seed per name (chance reference) | None |
| `motion_max` / `motion_min` | Per equal temporal interval, the frame with the most / least residual motion (Farneback flow minus a SIFT + RANSAC homography) | None |
| `hist_diff` | Largest HSV colour-histogram change from the previous candidate (Bhattacharyya), at least n/(2K) apart; uniform midpoints fill up | None |
| `bolt_clip` | BOLT as in the paper: CLIP ViT-L/14 relevance (max over the class descriptions) + the inverse transform sampling of `bolt_blip_hf` | CLIP ViT-L/14 |
| `oracle` | Upper bound, analysis only: scores ≤ 32 candidates one at a time and keeps the K with the highest probability of the **true** class | The experiment's VLM |

All query-aware selectors receive descriptions of **all** classes, never the true
class. The one exception is `oracle` (`uses_label`, see `frame_selectors/base.py`): it sees
the true class, so it is never ranked; it shows whether the bottleneck is the model (oracle
close to uniform) or the selection (oracle far above every method). BLIP averages scores equally over class descriptions, each truncated to 35
tokens. FOCUS seed is 42, fps 5, min_gap_sec 0, with upstream constructor defaults.

`bolt_blip_hf` follows BOLT (Liu et al., CVPR 2025; official `select_frames.py`):
min-max normalised scores raised to alpha = 2.5 (the paper's value for EgoSchema,
LongVideoBench and NextQA), then the inverse CDF at K quantiles. It uses the BLIP scores of
`blip_topk_hf` instead of CLIP ViT-L/14, so the two differ only in the sampling rule.
Quantiles are (i + 0.5)/K (the official code's linspace(1/K, 1 - 1/K, K) repeats the same
quantile for K = 2); equal scores therefore give the uniform midpoints. Repeated frames,
which the official code keeps, are replaced by the nearest free frame. All settings were
fixed before running and are not tuned.

`random_s0` to `random_s4` draw K frames without replacement. The draw depends on the seed
and on the clip (a hash of subsampled pixels, used only as a seed), so it differs between
clips and repeats exactly on reruns. Their spread is the chance band for the other methods.

FOCUS uses an HF BLIP adapter rather than the authors' LAVIS scorer: it is an
adaptation, not a numerically verified reproduction. DAFS is adapted to fixed cached
short clips, not its original long-video evaluation. Its settings are layer 14,
144 pooled tokens/frame, one temporal unit per vision chunk, CUDA BF16, SDPA,
stable NumPy ranking of temporal units, and a maximum of 64 candidate frames.
FOCUS can underfill on very small candidate pools; the pipeline rejects this rather
than padding the result. The evaluated approximately 50-frame pools passed validation.

## Pinned models

| Role | Model | Revision |
|---|---|---|
| Answerer, BF16, no quantization | `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| DAFS selector | `Qwen/Qwen3-VL-2B-Instruct` | `89644892e4d85e24eaac8bacfd4f463576704203` |
| DINOv2 selector | `facebook/dinov2-small` | `ed25f3a31f01632728cabb09d1542f84ab7b0056` |
| BLIP selector | `Salesforce/blip-itm-large-coco` | `19502f1e215844f7e48bd48473f86932486d3441` |

## Run one method

```bash
python run.py --split val --label_set rel4 --selector sharpness_uniform --k 6 \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --model_revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --quant none --batch_size 4 --results_dir results_selectors
python evaluate.py --results_dir results_selectors
```

Change `--selector` to any name in the table. Use a fresh results directory when
checkpoint, prompt or selection settings change. Cache identities include selector
source/settings, query and candidate extraction settings. The DAFS source fingerprint
and FOCUS source SHA are included too. Existing results from another checkpoint
revision cannot be resumed into the same file.

## Full benchmark (HAPI H20)

Select a GPU with at least 30 GiB free memory. This runs 14 methods (counting each
random seed as one) x K={2,4,6}, plus text-only, on both splits of the 10-second setting:
**86 settings and 19,952 prediction records**.
The script enforces Transformers 5.5.4 and a single visible H20.

```bash
export CATAFRAME_GPU=0
export CATAFRAME_PYTHON=/absolute/path/to/remote/venv/bin/python
export CATAFRAME_BENCH_OUTPUT=results_selectors_full
bash scripts/run_h20_full_benchmark.sh
python scripts/summarize_full_benchmark.py results_selectors_full \
  --output results_selectors_audit
```

JSONL predictions go to `{output}/{val,test}/`; `evaluate.py` writes summary.csv
and evaluation plots. The audit checks clip identity, class labels, method/K,
checkpoint revision, unique sorted selected indices, and matching candidate-cache IDs,
then produces REPORT.md and paired.json. Report raw generated-answer accuracy and
macro-F1 separately from the optional calibration columns.

## CPU policy checks

```bash
python tests/validate_standalone_selectors.py
python check_selectors.py --label_set rel4
```

The first command uses synthetic images/scores and never imports torch or loads a
checkpoint. The second requires cached frames and defaults to the four CPU methods.
Explicitly selecting a learned method requires the remote execution environment.

## Third-party code

`third_party/focus/` contains the unmodified FOCUS core at commit
`d469757cd89976117467294fd1f177026d1a627d` (Apache-2.0).
`third_party/dafs/` contains the unmodified Qwen dependency subset from DAFS commit
`4725cd8875cd8ab63aefc911d0f91eb99bea2c54` (MIT).
Each has its original LICENSE and SOURCE.json recording provenance and file hashes.
The remaining upstream backends are not included. No model weights, videos, cached
frames, prediction records or credentials are distributed in this change.
