# Transition-aware Uniform + Tree, independent v4 r1

Val10 only. Specification frozen before new downstream inference. No test jobs
are created. Existing test exposure is acknowledged; no test results are used
for this version's decisions. GT is available only to offline audit scripts.

## Why this version
Old v3 boundary_tree biases the representative toward large within-pair visual
distance (lambda=.25). It does not test persistence and can preserve glare,
blur or camera displacement. Existing val audit: coverage_tree 23/54 missed
IoU25 instances, old biased tree 29/54. Their cross-boundary merge rates are
128/1196 and 127/1196 respectively. Merely choosing larger differences failed.

The cache audit confirms finite [N,16,16,384] DINO patches on all val10.
Correct 4x4 pooling averages axes (2,4), retaining channel 384. Same-grid
short-window signals are translation-sensitive: up to 42.9% of high-signal
positions gain >.02 cosine after one-cell coherent translation. Therefore
use existing cached descriptors with a conservative integer translation
check; no new model or download, optical flow, or pixel registration.

## Fixed candidate pool and budgets
Exactly the v3 coverage_tree common1fps pool, dense backbone min(N,4K),
eligible real temporal pairs, original Uniform protected anchors at stride2
plus end guard. Per-video actual unique K and ordered pairing stay exact.
The original coverage_tree is the baseline of the 2x2 factorial. Uniform and
old boundary_tree are additional reused references. All reuse is audited.

## Persistent local transition score
For every split t in common pool, use preceding3 and following3 frames.
For each region r, calculate cross-window nine cosine distances /2 and
within-side nine distances /2. Let
 d_r=max(0,Q25(cross_r)-2*max(mean(within_before_r),mean(within_after_r))).
Score is mean of largest4 regional d_r, requiring >=2 regions >1e-4.
The lower cross quartile requires persistent separation rather than one
outlier; within-side instability suppresses transient blur/glare/motion.
There is no semantic phase classifier and no guarantee that all true changes
are detected. Coherent persistent lighting changes remain a limitation.

Compare normalized window mean 4x4 maps at all integer shifts in [-1,1]^2.
If the best nonzero shift improves mean cosine by >.02 over same-grid,
recompute the same persistent regional score on the translated overlap;
retain min(original, aligned). This is a conservative nuisance check, never
an increase based on motion. No shift is treated as a phase boundary.
Normalize positive scores by video Q95, clip[0,1]. Eligible join edge weight
is the maximum normalized score between the centers of adjacent leaves.

## Four arms; one preregistered setting, no grid search
- coverage_tree: original v3 lambda0, exact old predictions reused.
- transition_penalty: original sum-medoid merge increment plus
  .25*(union leaf count)*persistent_score_at_join; representative unchanged.
- transition_retain: original merge increment, with locked before/after pairs.
- transition_both: penalty and same locks together.

Retention events are local maxima at or above positive score Q90. Take
highest-first with >=6 seconds separation. At most floor(F/4) events, where
F is the fixed flexible-pair budget. For each event take one eligible real
pair entirely before and one entirely after, within6 seconds of event;
choose highest minimum per-frame Laplacian variance, ties nearest event,
then earlier pair. If either side missing, skip event. Thus <=F/2 pairs lock.
This tests clear before/after evidence while keeping exactly the old K and
original Uniform anchor skeleton. Never add input frames. Clarity is visual
sharpness only, not clinical validity. Candidate set stays identical.

A locked node must retain its locked representative. Merging two nodes each
with a lock is forbidden. Other nodes use original earliest medoid. Adjacent
merges stop at F. Deterministic chronological ties. Compare heap algorithm
against exhaustive greedy including locked and tied cases before inference.

## Frozen inference and acceptance
Unmodified Qwen3-VL-32B BF16, rel4 v2 original prompt, 256x192,
do_resize=false, greedy max4096, same decode, real source timestamps,
unique chronological exact per-video K. Hash code, params and all selections
before inference. Four main factorial arms plus two historical references.
Report Accuracy, Macro-F1, Edit, F1@10/25/50 separately; no composite ranking.
Freeze this configuration regardless of val result. Only consider a test91
run if combined improves F1@25 over coverage_tree, does not degrade its
F1@50/Macro-F1, and improves at least one of Accuracy/Edit. If rejected,
report rejection and do not test. No test-dependent changes.

CPU feature/selector audit and clarity use only caches/source pixels. Offline
GT audit covers original and mapped boundaries, crossings, one-to-one
directed-transition errors (including unmatched denominator), before/after
evidence distances, IoU25 missed instances and fragmentation. Non-target0
transitions are disclosed separately. No medical semantic validation claim.
All GPU work through existing remote shepherd run --. Preserve old outputs,
no infrastructure edits, no push, no Overleaf. Report cached cost separately
from unknown cold DINO extraction cost and historic reused inference timing.
