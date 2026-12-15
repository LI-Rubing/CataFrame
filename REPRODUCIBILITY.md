# Paper experiment reproduction

The reusable package is in `cataframe/`. The actual experiment implementations and report generators are in [`experiments/frozen/`](experiments/frozen/), with a [directory index](experiments/README.md) and [source hash manifest](experiments/SOURCE_MANIFEST.json). Frozen directories retain their original names so cross-run cache and exact-input reuse references remain explicit. Historical EFS iterations and old dense Tree are separate protocols; they are not interchangeable ablation arms.

## Paper-to-code map

All paths below are relative to `experiments/frozen/` unless stated otherwise. Chapter numbers follow the current paper outline; experiment IDs, not chapter renumbering, identify the implementation.

| Paper content | Source |
|---|---|
| Chapter 5: Uniform, coverage floor + Tree, no-floor | Repository root package: `cataframe/selection.py`, `cataframe/tree.py`; frozen main implementation: `cataframe-chapter6-efficiency-20261213-r1/selector.py` |
| 6.2: whole-video 32B inference, formal rel4 evaluation | `cataframe-chapter6-efficiency-20261213-r1/inference_worker.py`, `evaluate.py`, `common.py`, `vendor/`; original comparison: `cataframe-uniform-tree-test91-20261213-r1/` |
| 6.2: DINO clustering, BLIP Top-K, QCA adaptations | `cataframe-whole-video-val10-20261212/selectors_impl.py`, `run_32b_selectors_val10.py`, `run_val10_sota_selectors_v2.py`; also `cataframe-rel4-launch-20261212/` |
| 6.2: EFS | `cataframe-efs-20261213-r1/methods.py`, `feature_worker.py`, `inference_worker.py`, `evaluate.py`; r2–r6 retain separately frozen historical iterations |
| 6.2: PRISM test91 | `cataframe-prism-test91-20261213-r1/prism_selector.py`, `prism_worker.py`, `inference_worker.py`, `evaluate.py`, `report.py`; val adaptation: `cataframe-prism-rajpal-20261213-r1` |
| 6.2: VideoSum Inception / UID / SCDA | `cataframe-videosum-20261213-r1/videosum_adapter.py`, `feature_worker.py`, `inference_worker.py`, `evaluate.py`, `report.py` |
| 6.3: floor/no-floor and existing visual λ=0.25 arm | `cataframe-chapter6-efficiency-20261213-r1/selector.py`, `report_test.py`; historical visual source: `cataframe-uniform-tree-boundary-20261213-r1/selector.py` |
| 6.3: three transition controls | `cataframe-uniform-tree-transition-test91-20261213-r1/transition_signal.py`, `frozen_selector.py`, `selector_test.py`, `report_test.py`; val sources in `cataframe-uniform-tree-transition-20261213-r1/` |
| 6.4: four output budgets | `cataframe-chapter6-efficiency-20261213-r1/selector.py`: 0.25 / 0.125 / 0.0625 / 0.03125 fps; fixed dense backbone |
| 6.4: paired bootstrap and actual-K curves | `cataframe-chapter6-efficiency-20261213-r1/report_test.py` generates `paired.csv`, `paired_summary.json`, `budget_curves.png/pdf`, `main.csv`, `per_video.csv`, ablation table and failure record |
| Compute costs | `cataframe-chapter6-cost-20261213-r1/cost_worker.py`, `report_cost.py`; val10, two budgets, three warm repetitions, separately measured cold feature cost |
| Preprocessing: DINO CLS/patch extraction | `cataframe-efs-20261213-r1/feature_worker.py --stage visual`: normalized fp16 CLS and 16×16 patch arrays; `common.py` fixes pool decode; `--stage semantic` adds BLIP2 scores |
| Chapter 4: compression/similarity/boundary/content diagnostics | `cataframe-chapter4-evidence-20261213-r1/analyze_cpu.py`, `diagnostic_worker.py`, `supplement_cpu.py`, `report_diagnostic_v2.py`; low-change review sample builders: `cataframe-chapter4-43-lowchange-20261213-r1/scripts/` |
| Chapter 3 / appendix evidence perturbations | `cataframe-chapter3-evidence-20261212-r1/`, `cataframe-chapter3-e3-pairs-20261213-r1/`, `cataframe-chapter3-e3-sparse-20261213-r1/`, `cataframe-chapter3-e45-20261213-r1/` |
| Ten-phase 8B/32B/API preliminary runs | `cataframe-whole-video-val10-20261212/run_whole_video_v2.py`, `run_whole_video_32b_v2.py`, `run_api_val10.py`, `run_api_budget025.py`, `eval_val10.py` |
| Sensitivity / processor-size / leave-one-video-out diagnostics | `cataframe-val10-evidence-analysis-20261212-r1/curve_diagnostics.py`, `analyze_cpu.py`, `write_report.py` |
| Appendix / 7.2–7.3: 8B selector sensitivity | Repository root `Code_RubingLi/01_8b_frame_selection_sensitivity/`: budget/window runs, frame scoring and plots |
| Appendix: 8B bias probes | Repository root `Code_RubingLi/02_bias_probe/`: option-order and content-free probes, frame sampling, plots |
| Appendix: 8B timeline postprocessing | Repository root `Code_RubingLi/03_postprocessing/`: `postprocess_timeline.py`, `plot_postprocess.py`; shared evaluator in `Code_RubingLi/shared/` |
| Existing clip-level 8B calibration and PR6 | Repository root `evaluate.py`, `run.py`, `sweep.py`, `frame_selectors/`; preserved separately from whole-video evaluation |

The modern `scripts/evaluate.py` is a small per-video helper. **Use the frozen evaluator for paper numbers**: it implements the original known-timeline mask, rel4 mapping, pooled confusion matrix, pooled segment counts, and missing-video/parse-error accounting. Aggregate scores and mean paired per-video differences are distinct statistics.

An API preliminary script is not evidence that every provider/model was measured. The API scripts retain their original Gemini model defaults, with the credential supplied through `CATAFRAME_API_KEY`. The concurrently added upstream `Code_RubingLi/` commit (`0837734`) supplies the 8B sensitivity, bias-probe and postprocessing sources; it is preserved in this branch and indexed above. Existing clip calibration code is also included. Source presence alone does not establish which appendix result/configuration was measured. Human content-review scripts create materials, not human judgements.

For `Code_RubingLi` scripts, add `Code_RubingLi/shared` and the corresponding experiment subdirectory to `PYTHONPATH`; `bias_probe.py` additionally expects `WORK` to identify its shared module directory. These inherited interfaces are preserved. They use their own budgets and protocol, rather than the Chapter 6 whole-video 32B four-budget protocol.

## Stage deployment paths

Frozen sources contain `@@CATAFRAME_*@@` placeholders in place of internal paths and endpoints. They are source templates: stage them before executing. Model and data paths are deployment settings; scientific constants and prompts are unchanged. Use a clean external run root, then provide the original permitted input artifacts under the corresponding run names.

```bash
python scripts/stage_experiments.py \
  --config /path/to/your-paths.json \
  --destination /path/to/external-runs
```

Start from [`experiments/paths.example.json`](experiments/paths.example.json). `CATAFRAME_RUNS_ROOT` is set automatically to the destination, `CATAFRAME_CODE_ROOT` defaults to this checkout, and `CATAFRAME_PYTHON` defaults to the staging interpreter (override it for the remote inference environment). Staging checks every path before writing, refuses to replace differing source files, and does not change existing result/job/claim files. The staged manifest records the rendered source hashes. Original source hashes remain in the tracked manifest; runtime paths change config/input hash values, so regenerate deployment hashes and verify actual images/timestamps before reusing predictions.

Use Python 3.10+; CPU reports need NumPy, SciPy and Matplotlib. Frozen VLM runs used Transformers 5.5.4 and Qwen3-VL-32B-Instruct BF16. See `requirements-experiments.txt`; VideoSum's sklearn-extra adapter needs its own compatible environment. Heavy models, videos, clinical annotations, feature caches, existing predictions, manifests with local paths, queues, credentials and human review records are external inputs, not source files in this release.

## Rebuild completed Chapter 6 reports on CPU

Stage sources into an external copy of the completed run artifacts. For efficiency, provide `evaluations/test_*/metrics.json`, `per_video.json`, `results/*/attempt_*/prediction.json`, `audit/SELECTION_AUDIT.json`, and an empty `reports/` directory. The historical reporter selects the evaluation directory with the latest modification time; keep only the intended evaluation in the reproduction copy or preserve its ordering explicitly.

```bash
python /path/to/external-runs/cataframe-chapter6-efficiency-20261213-r1/report_test.py
python /path/to/external-runs/cataframe-chapter6-cost-20261213-r1/report_cost.py
```

Cost reconstruction uses `events/cost_rows/row_*.json`, `base_*.json`, hardware events and DINO/VLM load events. The frozen reporter explicitly checks 120 rows, 10 video bases and 8 hardware/load records. Preserve warm/cold distinctions and model-load exclusions; the report does not launch new measurements.

To recompute formal evaluation first, supply `manifests/test91_manifest.json` and the permitted annotation CSV (`CATAFRAME_ANNOTATIONS`), then run:

```bash
python /path/to/external-runs/cataframe-chapter6-efficiency-20261213-r1/evaluate.py --split test
```

The efficiency report uses a seeded 10,000-sample per-video paired bootstrap. Its confidence intervals are for mean paired video differences; they are not confidence intervals for the pooled aggregate metric.

## Pinned upstream source

PRISM and VideoSum adapters load original upstream source blocks. Third-party checkouts are supplied separately to preserve their provenance and licensing. No weights or upstream API client initializers are redistributed here.

| Adapter | Source checkout and exact commit |
|---|---|
| PRISM | https://github.com/Shreyarajpal12/PRISM-code at `2c781b7a9d9997acb2f46dd340ed6920edf4c3bb` |
| VideoSum v0.0.8 | https://github.com/luiscarlosgph/videosum at `1fc094f694321b38caa15e8792e6fa41f387196a` |

Given existing checkouts at those commits, copy only required source files into a staged run:

```bash
python scripts/prepare_experiment_upstream.py --method prism \
  --checkout /path/to/PRISM-code \
  --run-dir /path/to/external-runs/cataframe-prism-test91-20261213-r1
python scripts/prepare_experiment_upstream.py --method videosum \
  --checkout /path/to/videosum \
  --run-dir /path/to/external-runs/cataframe-videosum-20261213-r1
```

This helper reads pinned Git objects, verifies the commit and prints file hashes; it neither downloads models nor executes upstream modules. VideoSum additionally requires the exact FID Inception weights and `WEIGHTS_READY.json` expected by `feature_worker.py`; ordinary torchvision weights are incompatible.

## GPU stages

GPU stages are source artifacts in this release, not automatic background services. Use only the remote Linux GPU host after checking current ownership and resource state. Launch missing work through the installed shepherd, for example a DINO visual worker for a prepared manifest/queue:

```bash
~/.local/h20-shepherd/h20-shepherd run -- env CUDA_VISIBLE_DEVICES=0 \
  /path/to/remote/python -I -u \
  /path/to/external-runs/cataframe-efs-20261213-r1/feature_worker.py \
  --gpu 0 --split val --stage visual
```

This command assumes manifests, feature jobs and output directories were prepared. Consult each run's `prepare*.py` and selector source before preparing a queue: historical builders can depend on previously frozen manifests, audit gates or reference runs. The release is not a one-command replacement for the original cluster coordinator. Site-specific daemons, scheduler probes, resource ownership tools, downloads and process-control utilities are listed as omitted in the manifest; the existing unified shepherd remains the scheduling authority.

No experiment is rerun merely to package sources. No ground truth enters selection. Test results do not choose parameters. Four-budget efficiency keeps the ~500-frame dense backbone fixed and reports actual unique K per video; old dense and transition variants remain separate from the floor ablation. Only measured budgets can support equal-effect frame-reduction claims.
