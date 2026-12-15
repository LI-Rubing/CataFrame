# CataFrame

Clean code release for the CataFrame frame-selection and phase-recognition pipeline.

The clean package and frozen source release add source code, method specifications, example configuration and tests. They exclude surgical videos, model weights, feature caches, raw model responses, experiment job queues, logs and internal cluster paths. Existing upstream clip-experiment files and `meta/` annotations remain in the repository.

## Layout

- `cataframe/`: Python package
  - `tree.py`: normalized DINO features, pairwise distances, and coverage tree
  - `selection.py`: per-video even-K Uniform, floor+Tree, and no-floor Tree selectors
  - `video.py`: 1 fps candidate-pool and selected-frame decoding
  - `vlm.py`: Qwen3-VL prompt construction, processing, and greedy inference
  - `evaluation.py`: rel4 frame and segment metrics
  - `config.py`: local configuration loading
- `scripts/`: command-line entry points
- `tests/`: synthetic unit tests for budget and selection invariants
- `docs/`: method, evaluation, and cost-audit documentation

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[vlm,report,dev]"
```

Heavy dependencies are only needed for the corresponding commands. The selection and evaluation code requires NumPy and SciPy; video and VLM code also requires OpenCV, Pillow, PyTorch, and Transformers.

## Configure

Copy `config.example.json` to a location outside the repository and edit it:

```json
{
  "model_path": "/absolute/path/to/Qwen3-VL-32B-Instruct",
  "data_root": "/absolute/path/to/cataract-101",
  "work_root": "/absolute/path/to/cataframe-output"
}
```

Paths can also be set with `CATAFRAME_MODEL_PATH`, `CATAFRAME_DATA_ROOT`, and `CATAFRAME_WORK_ROOT`. Environment variables take precedence over the JSON file. No credentials are required.

## Select frames

```bash
python scripts/select_frames.py \
  --config /safe/path/config.json \
  --features /safe/path/feature_cache/vid_001 \
  --video-id 001 \
  --duration-sec 500 \
  --fps 25 \
  --rate-fps 0.25 \
  --method ours
```

The selector never reads ground truth. `uniform` requires no features. `ours` and `tree_nofloor` require cached `dino_cls.npy` and `dino_patch.npy` files for the same candidate pool.

## Run inference

```bash
python scripts/run_inference.py \
  --config /safe/path/config.json \
  --video-path /safe/path/case_001.mp4 \
  --selection /safe/path/selection.json
```

The VLM uses greedy decoding, 4096 maximum new tokens, 256x192 images, and real source-frame timestamps. Model loading is intentionally kept separate from per-video timing.

## Evaluate

Use `scripts/evaluate.py` with a prediction JSONL file and an annotation CSV. The evaluator is post-hoc only and should not be imported by selection or inference code.

## Data and model policy

This project does not redistribute the Cataract-101 dataset, annotations, DINO weights, or Qwen weights. Obtain them under their respective licenses and store them outside this repository.

For the actual frozen paper evaluator, batch experiment sources, baselines and report generators, see [the reproduction guide](../REPRODUCIBILITY.md). The helper evaluator above is not the official pooled paper evaluator.
