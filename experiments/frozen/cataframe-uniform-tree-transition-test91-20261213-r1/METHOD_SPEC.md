# Transition-aware Uniform + Tree v4 r1: direct test91 continuation

The user explicitly instructed after val completion: “不要再跑val了 就用test去看”.
This supersedes the prior assistant-defined val acceptance gate. No further
val selection, inference, or evaluation is run. Historical val records and
METHOD_SPEC_VAL_ORIGINAL.md remain intact. This is a direct test91 comparison
of all four previously specified factorial arms, not a val-selected winner.

The frozen transition score, 3+3 windows, robust regional pooling, conservative
one-cell translation check, lambda .25, Q90 events, 6s NMS/search, floor(F/4)
cap, clarity measure, locks, merge implementation, exact per-video K, Uniform
anchors, eligible dense pairs and all model settings are unchanged. The
selector_test.py tree implementation is AST-identical to frozen_selector.py;
transition_signal.py is byte-identical to the val frozen source.

Four arms: existing coverage_tree, transition_penalty, transition_retain,
transition_both. Additional historical Uniform and old boundary_tree are
reused for context. Use test91 manifest entries with split == test only;
val entries present in the combined manifest are explicitly skipped.
No GT or downstream output is used to choose frames. Existing downstream
outputs are read only to verify exact-input/protocol reuse after choices.

Test has no pre-exported JPEG pool. For sharpness only, decode the exact same
eligible source frames to 256x192 using the existing decoder, encode in memory
as JPEG quality80 subsampling2, then read grayscale and compute Laplacian
variance. These codec settings match metadata of the historical cached JPEGs;
this is input-cache reconstruction, not a new hyperparameter or candidate
pool. The model itself uses the unchanged original source decoder, no JPEG
round trip. All DINO features are existing frozen caches, no new downloads.

273 new jobs, 273 historical reference results (91 per reference). Exact-input
duplicates may be reused with explicit audit. Freeze all test selections and
sources before new inference; report Accuracy, Macro-F1, Edit, F1@10/25/50,
boundary/instance diagnostics and costs. Do not adjust parameters or implement
new selector versions after viewing test scores. Test exposure is acknowledged;
this is exploratory evaluation, not a pristine generalization claim.

designated-gpu-node currently runs VideoSum test with PRISM test queued after it. Prepare
CPU selections now; enqueue after both existing finite queues and their formal
shepherd wrappers finish. Every GPU task must use the existing formal
h20-shepherd run -- entry. Never terminate other jobs or modify infrastructure.
Preserve all source/results; no push or Overleaf changes.
