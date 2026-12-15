# CataFrame Chapter 6 efficiency and floor ablation, frozen r1

This run is test91 only. It does not modify, delete, push, or overwrite any
historical run. The model is Qwen3-VL-32B-Instruct BF16, the prompt is the
frozen whole-video rel4 v2 prompt, decoding is greedy with max new tokens
4096, each processor image is 256x192 with `do_resize=false`, and timestamps
are real source-frame timestamps. All GPU work runs on designated-gpu-node under one formal
`h20-shepherd run --` wrapper.

## Candidate pool, budget, and backbone

Use the existing frozen approximately 1 fps common candidate pool (maximum
1024). For every video and every method, the target unique frame count is the
existing even real-pair budget rule applied to the requested equivalent frame
rate: 0.25, 0.125, 0.0625, or 0.03125 fps. It is `max(2, min(1024,
round(duration*rate)))`, rounded down to an even K. K is per-video and is
reported as its actual mean; no fixed K=125 is imposed.

The dense backbone is fixed for all budgets in this chapter as
`N=min(pool_count, 4*K0)`, where `K0` is the existing 0.25 fps budget, then
rounded down to an even count and sampled with numpy `rint(linspace)` inside
the same frozen pool. Consecutive dense positions form real two-frame leaves.
This preserves the approximately 500-frame reading scale of the current
coverage+Tree implementation. This is a deliberate difference from naively
rerunning the old selector with `4*K` at every smaller budget, because that
would change candidate reading volume simultaneously with output K. The
difference and rationale are recorded before inference.

## Methods

- **Uniform**: common-pool positions selected by numpy
  `rint(linspace(0,pool_count-1,K))`, in chronological source order.
- **Ours / floor+Tree**: the frozen coverage_tree lambda=0 method. At each K,
  Uniform pairs at leaf positions 0,2,4,... plus the final pair are protected.
  Dense leaves whose closed time interval overlaps a protected pair are
  excluded. The remaining flexible pair count is exactly `K/2 - protected`.
  Distances and the adjacent sum-medoid tree are unchanged. Output is the
  protected real pairs plus real representative dense pairs, sorted and exactly K.
- **Tree no-floor** (0.25 fps core ablation only): the same fixed dense
  backbone, feature pooling, distance, and tree are used, but protected anchors
  and overlap exclusion are removed. The tree is cut to exactly `K/2` real
  dense-pair nodes. This changes only the floor constraint and node count.
- **floor+Tree+lambda0.25 visual change** (0.25 fps core ablation only): the
  historical boundary_tree lambda=.25 setting on the same dense backbone,
  features, anchors, and overlap rule. Its completed test91 prediction is
  reused only after exact selection/input hash verification.

The transition-aware penalty/retain/both arms are already completed extras in
`@@CATAFRAME_RUNS_ROOT@@/cataframe-uniform-tree-transition-test91-20261213-r1`; they are not used
as substitutes for the no-floor control.

## Reuse and inference

At 0.25 fps, existing Uniform, coverage_tree, and boundary_tree predictions
are reused only after exact ordered frame indices, real timestamp pairs,
prompt, model, BF16 dtype, processor grid, and selection hashes are verified.
New inference is only for missing lower-budget Uniform/Ours jobs and the
no-floor 0.25 arm. The queue is finite and recoverable. Every job has durable
claims and exact-input reuse; no successful prediction is rerun. Selection and
worker code do not read GT or downstream output. GT is read only after
inference by the frozen evaluator.

No method parameter is changed and no version is selected by test score.
The 0.25 fps result is exploratory because this test split was previously
exposed; the same caveat applies to all curves in this chapter.

## Reporting

Report pooled Accuracy, Macro-F1, F1@25, and F1@50 against actual mean K.
Edit and F1@10 are auxiliary. Report paired per-video differences and
percentile video bootstrap intervals for Uniform versus Ours at each tested
budget. Claim equal-quality frame reduction only at a budget that was actually
measured. Selection timing, cached-feature timing, inference timing, and peak
GPU memory are reported separately; cold DINO extraction and historical model
loading costs remain separate or explicitly marked missing.
