# Experiment 1: which frames to show the model

Zero-shot Qwen3-VL-8B-Instruct, rel4 (Rhexis, Phaco, I/A, Lens), K frames per sample. The
only variable is how the K frames are chosen. Main metric: macro-F1 after grey-image
calibration (`cal_grey`), with 95% CIs from a cluster bootstrap over videos, exact McNemar vs
uniform and Holm correction over the primary comparisons (`analyze.py`).

## Samples

| Design | List tag | What a sample is | val / test |
|---|---|---|---|
| **Main: whole phase + context** | `ctx25` | a whole rel4 phase segment plus 25% of its length of neighbouring video on each side; the target fills 2/3 (0.67-0.80); asked "which phase takes up most of this segment" | 54 / 482 |
| Control: whole phase | `ctx0` | exactly the segment, asked the same way | 54 / 482 |
| Control: 10-second clips | (val) / `n100` (test) | 10 s inside a phase, 1 s margin, the original setting | 64 / 400 |

Candidates: 2 fps for whole phases (24-1459 per sample), 5 fps for 10 s clips (50).
The split (10 val videos, 91 test videos, by surgeon) is the one of `meta/splits.json`.
ctx25 follows untrimmed video classification (ActivityNet, CVPR 2015) and the context
extension of SSN (ICCV 2017).

## Blocks

| Block | Question | Samples | Selectors | K | Input |
|---|---|---|---|---|---|
| E1 main | H1 selection vs uniform, more at small K; H2 cheap cues vs DINOv2; H3 query relevance (CLIP); H4 per class; oracle: model or selection the bottleneck | ctx25 | uniform, uniform_ends, random_s0-s4, sharpness_uniform, hist_coverage, hist_diff, motion_max, motion_min, dinov2_coverage, bolt_clip, oracle, text-only | 2, 4, 6 | images |
| E2 sample design | does the way samples are cut change the conclusions; do neighbouring phases make selection matter more | ctx0, 10 s | uniform, sharpness_uniform, hist_coverage, hist_diff, motion_max, motion_min, oracle, text-only | 2, 4 | images |
| E3 temporal context | H5: does telling the model where the segment lies in the surgery shrink the gap between methods | ctx25 | uniform, motion_min, text-only | 2, 4, 6 | images + position hint |
| E4 video input (reference) | does the video path with timestamps beat separate images; does showing 16 frames beat choosing | ctx25 | uniform | 2, 4, 6, 16 | as one video; K = 16 also as images |
| Analyses (no model runs) | longer vs shorter samples of each class; I/A by source phase (6 vs 9); share of frames equal to uniform; selection time | from E1 | | | |

Chosen in advance and not changed after seeing test:
- Primary comparisons (Holm): every E1 method vs uniform at every K, except uniform_ends, the
  random seeds and the oracle. E2-E4 are secondary; their CIs are reported, not ranked.
- motion_min is in E3 because it was the strongest method on val (54 samples).
- All selector settings are fixed (see docs/FRAME_SELECTORS.md); nothing is tuned on test.

How E2 is read: if the gap between methods and uniform (and between oracle and uniform) is
larger on ctx25 than on ctx0 and 10 s clips, selection matters when the sample holds frames
of other phases, which is the situation of whole-video recognition (experiment 2).

How E1 is read, decided before test:

| Result | Conclusion |
|---|---|
| some methods clearly above uniform | H1 holds; the cue that works (clarity, change, motion) goes into experiment 2 |
| methods = uniform, oracle far above | good frames exist but current methods do not find them: room for a new method |
| methods = uniform, oracle close to uniform | the model, not the selection, is the bottleneck |
| motion_min > motion_max | still, sharp frames are more useful than frames with instrument motion (opposite of H4) |

## How to run (telecom, Slurm)

On the login node:

```bash
git pull
python scripts/exp1/download_models.py        # once
bash scripts/exp1/submit_exp1.sh smoke        # one GPU job: every setting on 2 val samples
# its log, logs/exp1_<job>.log, must end with "EXP1 smoke part all: ALL STEPS DONE"
bash scripts/exp1/submit_exp1.sh val          # 7 jobs, see below
python scripts/exp1/summary.py --split val --results_dir results_exp1   # look at it together
bash scripts/exp1/submit_exp1.sh test         # ONCE
python scripts/exp1/summary.py --split test --results_dir results_exp1
```

`submit_exp1.sh val|test` submits: `prep` (CPU partition: extracts the candidate frames) ->
parts 1-5 (one A40 each, all at the same time once prep succeeded) -> `analyze` (CPU, once
all parts ended; writes results_exp1/analysis/ and prints the summary). The parts:

| Part | Runs |
|---|---|
| 1 | E1 uniform, uniform_ends, random_s0-s4, text-only |
| 2 | E1 sharpness_uniform, hist_coverage, hist_diff, motion_max, motion_min |
| 3 | E1 dinov2_coverage, bolt_clip, oracle |
| 4 | E2 ctx0 and 10-second clips |
| 5 | E3 position hint, E4 video input and 16 frames |

Each part writes its own result files, so they cannot clash. A part that stopped (time limit
of 24 h, an error) is re-submitted alone and continues where it stopped:
`sbatch -p A40 --gres=gpu:1 scripts/exp1/run_exp1.sh test 3`, then the analysis:
`sbatch -p CPU scripts/exp1/run_exp1.sh test analyze`. Other partitions:
`GPU_PARTITION=A100 CPU_PARTITION=CPU bash scripts/exp1/submit_exp1.sh val`.

Results go to `results_exp1/` (the smoke run to `results_smoke/`), apart from older runs in
`results/`. Disk: test candidates take about 2.5 GB (ctx25) + 1.6 GB (ctx0).

Optional, after test: E5 model scale (Qwen3-VL-2B / 4B, uniform and the best method,
`--model`), and E6 how many samples a conclusion needs (resampling of E1, no model runs;
not written yet).
