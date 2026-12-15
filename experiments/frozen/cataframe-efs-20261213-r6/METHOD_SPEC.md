# EFS paper reimplementation and local-loss Ours candidate

Frozen before any downstream EFS score was inspected on 2026-12-13, US/Pacific.

## Identity and provenance

Paper: Wang Chen, Yongdong Luo, Yuhui Zeng, Luojun Lin, Tianyu Xie, Fei Chao, Rongrong Ji, Xiawu Zheng, **Event-Anchored Frame Selection for Effective Long-Video Understanding**, arXiv:2603.00983v1, 1 March 2026 (not a future paper relative to this run).

Source audit: the arXiv source archive and HTML were read. Section 3.3 says the initial visual events are local minima of a DINOv2 temporal-similarity curve, then adjacent events are iteratively merged by cosine similarity of their mean DINOv2 features until `M` events remain. Each event receives its highest BLIP2-ITM frame as an anchor, followed by anchor-guided adaptive threshold refinement (Algorithm 1). A GitHub repository search and the paper source found no EFS code URL. WFS-SB at `MAC-AutoML/WFS-SB@a424fc4528ecbe57edc93413826a2f2b8bb2c203` is a different paper (`arXiv:2603.00512`) and is used only as a reference for the available BLIP2-ITM extractor interface. No WFS-SB component is renamed EFS.

The paper omits the local-minimum detector details, the Algorithm 1 increment `delta`, and a fallback when refinement returns fewer than `k` frames. This implementation records those decisions explicitly:

- Candidate pool: the frozen common 1 fps pool, capped at 1024 frames by the existing decoder.
- Temporal neighborhood: `l=3`; exclude the frame itself; linearly decreasing weight `w_d = 1 - d/(l+1)`.
- Event boundary: a strict local minimum in the interior temporal-similarity curve. If this yields more than the target event count, use the paper's adjacent mean-DINO cosine merge.
- Target events: `M=min(10, K, candidate_count)`. This uses the paper's headline VideoMME setting (`M=10`) rather than dataset-specific tuning. If the initial curve yields fewer events, no artificial split is created.
- Relevance: mean BLIP2-ITM foreground probability over the same four rel4 phase descriptions used by the frozen downstream prompt. This is query-neutral across phases and reads no ground truth.
- Adaptive refinement: `alpha=0.5`; `delta` is the exact sweep increment `(theta_loose-theta_strict)/100`, because the paper does not state it. This fixed 20-step sweep covers the full strict-to-loose interval. Frames are visited in descending relevance, stable chronological tie-break.
- If adaptive refinement returns fewer than requested `K`, retain the returned set. For Qwen temporal patch size 2 and unique chronological input, drop the final selected frame only when the count is odd. The actual count is recorded; it is never silently padded.
- Ground truth, phase annotations, target-instance labels, and diagnostic labels are never read by feature extraction, selection, or inference.

## EFS-paper arm

For an adjacent event pair `A,B`, with mean normalized DINOv2 CLS features `g(A)` and `g(B)`:

```text
c_global(A,B) = 1 - cos(g(A), g(B))
c_merge(A,B) = c_global(A,B)
```

The minimum-cost adjacent pair is merged repeatedly until `M` events remain. A merge tree records the original frame span, event IDs, costs, and representative frame at every merge.

## Ours candidate: one change only

The only algorithmic change is the merge cost for adjacent event pairs. All feature sources, event anchors, candidate budgets, timestamps, prompt, processor, model, decoding, and adaptive refinement remain identical.

For each frame, the DINOv2 ViT patch tokens are L2-normalized and reshaped to the original 16x16 spatial grid. Each adjacent 4x4 block of patch tokens is mean-pooled into one local-region descriptor, producing a fixed 4x4 region grid; the pooled vectors are again L2-normalized.

For adjacent events A and B, choose the provisional representative frame `r` from their union as the real source frame most cosine-similar to the union's normalized global feature mean. For each of the 16 grid regions, compare the representative's region token with the merged event's region mean using 3x3 spatial-neighbor matching:

```text
coverage_p = clip((1 - max_{q in neighborhood(p)} cos(rep_p, mean_q)) / 2, 0, 1)
dispersion_p = clip((sum_i ||patch_i,p||^2)/n
                    + ||mean_p||^2
                    - 2 (sum_i patch_i,p)/n dot mean_p, 0, 2) / 2
local_region_p = 0.5 * coverage_p + 0.5 * dispersion_p
```

The dispersion term prevents regional means from hiding local variation. Aggregate all 16 region losses robustly:

```text
c_local(A,B) = 0.5 * median_p(local_region_p) + 0.5 * Q90_p(local_region_p)
c_merge(A,B) = 0.5 * c_global(A,B) + 0.5 * c_local(A,B)
```

The 4x4 pooled patch matrix products are evaluated on the worker's assigned GPU in float32. The same path is used for the local and scrambled-local arms. `median + Q90` protects against a single noisy region while retaining weight for coherent local change. This is a visual local-difference proxy, not whole-frame motion and not a semantic instrument/tissue label.

## Scrambled-local control

A fixed per-video seed (`20261213 + video_id`) creates a deterministic derangement of source frames. The DINOv2 global CLS features and every other EFS step stay fixed; only the association between a frame and its patch tensor is scrambled. Repeating the same local-loss calculation tests whether the spatial/frame association of the patch signal matters.

## Pre-registered endpoint

Equal weight is given to Macro-F1, Edit, F1@25, and F1@50 for the aggregate method score. Accuracy and all endpoints are reported separately. The method is frozen after the val10 result; no score-driven patch weight, threshold, or event-count search is permitted. Any one correction requires a written failure diagnosis and a newly versioned specification.

## Scope limits

These are visual evidence selections on a four-class phase-recovery evaluation. Even if a selected frame contains an instrument or tissue change, no semantic verification exists in this experiment. Neither local cosine loss nor classification change proves a surgical interaction, causal effect, or clinically meaningful evidence.

## Ours v2: local-coverage adaptive MMR (preregistered before val evaluation)

The v1 merge-cost tradeoff is retained unchanged as the `efs_local_loss` ablation,
but it is not the v2 candidate. V2 keeps the exact EFS-paper adjacent merge tree,
10 BLIP anchors, 20-step strict-to-loose adaptive-MMR sweep, K budget, timestamp
rules and output pairing unchanged.

For each video, let `P_i[r]` be the normalized DINOv2 patch feature in spatial
region `r in {1..16}` of candidate frame `i`, and let `A_r` be the normalized
mean patch feature of the initial BLIP anchors in the same spatial region.
Using identical region correspondence:
`coverage_i = clamp(cos(P_i[r], A_r), -1, 1)`,
`d_i[r] = (1 - coverage_i[r]) / 2`,
`novelty_i = 0.5 * median_r(d_i[r]) + 0.5 * Q90_r(d_i[r])`.

Both `novelty_i` and BLIP relevance are min-max normalized over the video. The
fixed candidate score is
`score_i = 0.75 * normalized_relevance_i + 0.25 * normalized_local_novelty_i`.
Within each adaptive-MMR threshold layer, candidates are ordered by
`(-score_i, -relevance_i, i)`. The CLS MMR eligibility condition, thresholds,
K and even-count rule are unchanged. The configuration is fixed at patch grid
4x4, local MMR weight 0.25, same-region matching, and robust median+Q90
aggregation; no grid search is performed.

Selection reads only DINO/ BLIP cached features and never reads GT or the
downstream model. The initial val10 run is used solely to accept or reject this
single preregistered v2; test91 will be run only after v2 is frozen.

## Ours v3: event-budgeted representative coverage (preregistered before val evaluation)

V3 is a new candidate after the numeric v2 failure. It keeps the EFS-paper
initial events, strict adjacent mean-DINO merge tree, `M=10`, DINO source,
BLIP2 phase relevance, and exact even K unchanged. It replaces the final
global adaptive-MMR ordering, whose selection distribution was measured to
cluster after v2 failed.

For each final merged event `j` with source span length `n_j`, allocate K using
Hamilton apportionment proportional to span length with at least one slot per
event. Thus `sum(q_j)=K`, and total duration coverage itself is part of the
intervention. The highest-BLIP frame in event `j` remains the event anchor.
Partition the event's chronological span into `q_j` equal-width index buckets.
Keep the anchor in its own bucket and choose one frame from each remaining
bucket. For a candidate `i` in event `j`:

```text
rel_norm_i = video_minmax(BLIP2_phase_mean_i)
bank_j,r = normalize(mean_{t in event_j}(P_t,r))
cov_i,r = cosine(P_i,r, bank_j,r)
local_rep_i = 0.5 median_r(cov_i,r) + 0.5 Q10_r(cov_i,r)
local_norm_i = event_minmax(local_rep_i)
bucket_score_i = 0.75 rel_norm_i + 0.25 local_norm_i
```

`P_i,r` is one of the same 4x4 DINO region descriptors used by the frozen cache;
region `r` is compared only with the same spatial region. The Q10 term asks each
selected frame to be representative for most regions and avoids one noisy
region dominating. No patch nearest-neighbor search or new DINO inference is
performed. The default parameter set is fixed at weight `0.75/0.25`, 4x4 grid,
and Q10=0.10 for the first and only v3 run; no grid search is allowed.
Selections are sorted by true source-frame time and exactly K unique even-count
frames are emitted. GT, phase intervals, target-instance labels, and downstream
scores are not read by selection or inference.

The experiment can support a numerical statement about whether EFS event
structure plus explicit event-span/time-bucket coverage changes phase recovery
under the common protocol. It cannot by itself show that a selected frame proves
a surgical operation or that local patch representativeness is a semantic
instrument/tissue label.

## Ours v4: event-aware uniform-bin refinement (preregistered before val evaluation)

V4 responds to the concrete v3 failure: its event-length Hamilton budget
improved accuracy/content but lost Edit and F1@25. V4 retains EFS-paper's
initial-event DINO segmentation and adjacent merge tree, but makes only one
final-selection change. Use exactly the Uniform arm's K equal chronological
index buckets and choose exactly one frame from each bucket. Candidates never
cross a bucket, so K, temporal support and bucket count match Uniform.

For each candidate `i` in bucket `j`, let `E(i)` be the final merged EFS event
containing `i`, with the same 4x4 same-region patch bank used in v3:

```text
rel_norm_i = video_minmax(BLIP2_phase_mean_i)
local_rep_i = event_minmax(0.5 median_r cos(P_i,r, bank_E(i),r)
                           + 0.5 Q10_r cos(P_i,r, bank_E(i),r))
center_i = clip(1 - |i-center(bucket_j)| / half_width(bucket_j), 0, 1)
score_i = 0.60 rel_norm_i + 0.20 local_rep_i + 0.20 center_i
```

The bucket maximum is selected with deterministic score/center/index tie breaks.
No GT, target instance, downstream output, new model, or grid search is used.
The weight triplet `0.60/0.20/0.20`, 4x4 grid and Q10=0.10 are fixed for the
single v4 run. The method can test whether event-aware local content changes
frame placement while preserving Uniform's temporal support; it cannot by
itself establish surgical semantics.



## Ours v5: uniform temporal skeleton with local-aware EFS event anchors

V5 is preregistered after the completed v3 and v4 val10 evaluations and before
the v5 val10 inference.  The failure diagnosis is explicit: v3 retained the
event structure but allocated many slots inside long events, while v4 kept the
Uniform bins but changed roughly two thirds of their representative frames.
V3 gained classification in some videos but lost Edit/F1@25 on others; v4
recovered Accuracy/Edit in some cases but still lost long-horizon segmental
F1.  V5 therefore treats the frozen common-pool Uniform selection as the
temporal skeleton and limits the local evidence intervention to at most one
frame in each uniform bin.

Let `U={u_q}_{q=1..K}` be the exact existing common-pool Uniform positions
`sorted(set(round(linspace(0,n-1,K))))`.  Run the unchanged EFS-paper DINO
event detector and adjacent-mean merge until `M=10`.  For each final merged
event `j`, compute within-event min-max normalized BLIP2 relevance `r_i` and
same-region local representativeness `l_i`, where `l_i` is the v3 robust
measure against the event's 4x4 region bank:

```text
l_i = 0.5 * median_r cos(P_i,r, bank_j,r)
    + 0.5 * Q10_r cos(P_i,r, bank_j,r)
s_i = 0.75 * minmax_event(r_i) + 0.25 * minmax_event(l_i)
a_j = argmax_i s_i                         (chronological tie-break)
```

Map `a_j` to the Uniform anchor whose Voronoi bin contains it.  The bin
boundaries are the midpoints between consecutive `u_q`, so every `u_q` remains
in its own bin and replacements never cross bins.  If multiple final events map
to the same Uniform bin, retain only the proposal with the largest `s_i`.
Start from `U`, replace `u_q` by `a_j` only in bins that received a retained
event proposal, and sort by true source-frame timestamp.  Thus the output has
exactly K unique frames and exactly the same number of temporal bins as
Uniform.  At most ten bins, one per final EFS event, can change.  For the val10
k range 62--216 this means at most 16.1% of bins and as little as 4.6%.
No location can move across its declared bin.

The blend, 4x4 same-region correspondence, Q10, `M=10`, and cap of one
replacement per bin are one fixed configuration; there is no grid search.
Selection reads cached DINO/BLIP features only, never GT, phase intervals,
target-instance labels, baseline outputs, or v5 downstream scores.

### Preregistered acceptance rule

V5 will be frozen and run on test91 only if all of the following hold on
val10:

1. Primary (equal mean of Macro-F1, Edit, F1@25, F1@50) exceeds both Uniform
   and EFS-paper.
2. It is not worse than Uniform on F1@25 or F1@50.
3. Accuracy and Macro-F1 are not both below Uniform.

Otherwise v5 is rejected on val and no test91 run is made.  This rule is set
before v5 inference and is not changed after seeing the result.  Even if it
passes, conclusions are numerical phase-recovery effects under a single seed;
without semantic review they are not evidence of a verified instrument-tissue
interaction.


## Ours v6: locally representative guard on v5 (one correction)

This is the single preregistered correction permitted after v5 val10.  The
observed failure is concrete: v5's primary and F1@25 remained below Uniform,
and its largest paired losses were videos 896 and 921, where some retained
BLIP anchors had zero normalized local representativeness.  V6 does not change
the Uniform K bins, EFS M=10 merge tree, 0.75/0.25 anchor score, feature cache,
processor, model, prompt or decoding.  It adds an event-relative validity
condition before a bin can change:

```text
raw_local_anchor_j >= median_i(raw_local_i in event_j)
and max_i(raw_local_i) > min_i(raw_local_i)
```

The first condition ensures that the BLIP-selected anchor is not locally
atypical relative to its own event; the second rejects a constant local signal,
which cannot support a patch-based choice.  These are median/constant guards,
not a hand-tuned numeric threshold.  Events failing the guard retain the
Uniform frame.  When multiple events map to one Uniform bin, the prior
higher-score policy applies.  At most ten bins can change.

The same preregistered acceptance rule as v5 applies.  In addition, no further
parameter correction will be made if v6 fails; the v6 val result will close this
iteration and test91 will not be run.
