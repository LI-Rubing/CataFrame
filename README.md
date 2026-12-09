# CataFrame

Effect of keyframe selection on zero-shot surgical phase recognition with a small VLM
(Qwen3-VL-Instruct) on Cataract-101. See `SPEC.md` for the full specification.

## Setup

```bash
pip install -r requirements.txt          # transformers must support Qwen3-VL (>= 4.57)
# dataset (CC BY-NC 4.0): http://ftp.itec.aau.at/datasets/ovid/cat-101/
mkdir -p data && cd data && curl -LO http://ftp.itec.aau.at/datasets/ovid/cat-101/downloads/cataract-101.zip && unzip cataract-101.zip && cd ..
```

Paths and defaults are in `configs/default.yaml`; every value can be overridden on the
command line (`--videos_dir ...`). The defaults are small, so each step finishes in minutes.

## Pipeline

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

Fixed `rel4` clip lists: `val` 16 clips/class = 64 clips (10 videos), `test` 50 clips/class =
200 clips (89 videos).

```bash
python make_clips.py --split val  --label_set rel4 --clips_per_phase 16
python make_clips.py --split test --label_set rel4 --clips_per_phase 50
python extract_frames.py --split val --label_set rel4
python run.py --split val --label_set rel4 --k 4 --model Qwen/Qwen3-VL-8B-Instruct
```

## Adding a frame selection method

1. Copy `frame_selectors/_template.py` to e.g. `frame_selectors/histogram.py`, implement
   `select(frames, k) -> list[int]` (RGB uint8 frames in temporal order; return k sorted,
   distinct indices; look only at pixels).
2. Register it in `frame_selectors/__init__.py`: `SELECTORS["histogram"] = HistogramSelector`.
3. `python run.py --selector histogram --k 4 ...` then `python evaluate.py`.

The package is called `frame_selectors/` rather than `selectors/` (as in SPEC.md) because a
top-level `selectors` package shadows Python's standard-library `selectors` module, which
`subprocess`, torch and transformers import.

## Outputs

| file | content |
|---|---|
| `meta/segments.csv` | contiguous same-phase segments |
| `meta/phase_stats.csv`, `meta/phase_durations.png` | phase duration statistics |
| `meta/splits.json` | video-level val/test split (stratified by surgeon) |
| `meta/clips_{split}_len{L}.csv` | fixed clip list |
| `cache/frames/{clip_id}/` | candidate frames (JPEG) + `meta.json` with original frame numbers |
| `results/{split}/{selector}_k{K}_len{L}_{model}.jsonl` | one record per clip |
| `results/{split}/eval/` | per-phase metrics and confusion matrix per result file |
| `results/summary.csv` | one row per setting: accuracy, macro-F1, invalid rate, latency, baselines |

## Notes from the first test run (2026-12, val, 4× P100 12 GB)

- 60 s clips are not feasible: Capsule polishing has no segment >= 60 s and Viscous agent
  injection has only 2 (see `meta/phase_stats.csv`). For 30 s clips Capsule polishing has only
  15 non-overlapping clips in the whole dataset.
- Speed (K=4, batch 1, fp16): 2B ≈ 0.9 s/clip on one P100; 8B ≈ 2.9 s/clip split over two
  P100s, about the same in 4-bit on one P100. Model loading takes about 1 min.
- With the draft prompt both 2B and 8B answer "5" (Phacoemulsification) for most clips
  (val accuracy ≈ 0.10, same as text-only). fp16 and fp32 give identical outputs and the model
  does describe the images correctly, so this is model behaviour, not a pipeline bug: the
  prompt needs work on val.
- Multi-GPU loading (`device_map="auto"`) needs `psutil`.

## Prompt

`prompts.py` holds the fixed prompt and `PROMPT_VERSION`. The phase descriptions (`v1-draft`)
follow the official phase definitions in the dataset paper (Schoeffmann et al., MMSys'18,
Sec. 2.2: same hospital and annotator as the labels), rephrased around what is visible
(instruments, state of the lens). Notes from the paper: Viscous agent injection happens twice
(before the rhexis and again before the lens implant) and both share one label because they look
the same; "Tonifying" means hydrating the corneal incisions so they swell shut. The team should
review the descriptions and bump the version on every change. Tune the prompt only
on `val`, never on `test`.
