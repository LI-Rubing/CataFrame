# Dense Uniform to fixed-budget pair-tree v2

Correct the experiment axis: the old tree compressed an already sparse ~125
frame Uniform input to ~93. This experiment selects ~125 from denser ~250/~500
candidate backbones. No inference budget advantage is claimed.

On val10 only, reuse the frozen common1fps candidate cache and DINOv2-small
CLS/16x16 patch384 features. For each video K is exactly the existing even
target_k(duration)=round(duration*.25), rounded down to even. K varies with
duration; 125 is an approximate dataset mean, not a fixed per-video K.
Arms tree_dense2 and tree_dense4 use N=min(pool_count,2K) and min(pool_count,4K)
uniformly spaced common-pool positions (numpy rint linspace), respectively.
All N are even. Leaf i is consecutive dense-backbone pair [2i,2i+1].
Both arms cut the tree to exactly K/2 leaves and retain each node's real pair
medoid. No new timestamps or representative images are synthesized. Both
outputs are sorted, unique and exactly K, as is reused common1fps Uniform.
The common1fps pool is shared; dense2 uses a uniform subset of that pool.
Record pool_count, dense_count and effective fps separately for every video.

Distance and merging remain unchanged from corrected pair-tree v1:
normalize CLS and correctly spatially pool raw patches via mean axes (2,4)
of [N,4,4,4,4,D], yielding [N,4,4,D]. Compare corresponding positions only,
without motion/patch neighborhood correspondence. For each ordered pair slot,
global distance is (1-cosine)/2; local distance is .5 median+.5 Q90 of the
16 corresponding region distances. Average the two slots, then combine
.5 global+.5 local. These are local visual differences, not surgical labels.
For contiguous interval S use its actual leaf medoid minimizing sum of all
within-S distances. Merge only adjacent intervals with minimum incremental
sum-medoid distortion; earliest chronological candidate wins exact ties.
The heap implementation caches unchanged edges; it must match the old
exhaustive implementation on random, tied and zero-distance CPU tests.
No extra temporal regularizer or parameter search is introduced here.

Qwen3-VL-32B-Instruct BF16, original v2 prompt, true timestamp video metadata,
256x192 do_resize=false and greedy max_new_tokens4096 are unchanged from the
audited common1fps reference. Dense pair span differs from sparse Uniform
pair span; record these input differences and do not infer pure visual causality.
Compare six metrics plus Primary=(pooled Macro-F1 + mean-video Edit + pooled
F1@25 + pooled F1@50)/4; paired per-video means are separate. Record K,
tokens, selection cost and inference time; cold feature extraction not timed.

Freeze this document, source hashes and all20 selections before any new
downstream inference. No GT/downstream reads in selection. Evaluate val10
first; both density arms are disclosed, never report only the better arm.
This is a follow-up after a failed test91 candidate, not a fresh untouched
test claim. No new test predictions are part of this val phase.
