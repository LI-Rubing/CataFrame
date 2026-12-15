# CataFrame method summary

CataFrame selects a fixed number of unique real frames from an approximately 1 fps candidate pool. For each video, `K = max(2, min(1024, round(duration * rate)))`, rounded down to an even number. The code reports actual per-video K rather than assuming a constant K.

The dense backbone is `min(pool_count, 4*K0)`, also even, sampled with NumPy `rint(linspace)`, where `K0` is the 0.25 fps budget. This keeps candidate reading scale fixed across smaller output budgets.

`Uniform` selects `K` pool positions with NumPy `rint(linspace)`.

`Ours` protects Uniform pairs at leaf positions 0, 2, 4, ... plus the final pair. Dense pairs whose closed interval overlaps a protected pair are excluded. The remaining flexible pair count is exactly `K/2 - protected`. Pairwise distances use DINO CLS and pooled patch tokens. The adjacent sum-medoid tree is cut to the required flexible-node count. Protected and selected real pairs are sorted and the output is exactly K.

`Tree no-floor` keeps the same backbone, features, distances, and tree but removes protected anchors and overlap exclusion, cutting to `K/2` dense-pair nodes. It is the single-factor floor ablation.

The default distance mode preserves the exact flattened pooled-patch reshape used by the frozen reported runs. A `region` mode is provided for future controlled experiments, but it is not the default and was not used for reported results.

Ground truth is never used for selection.
