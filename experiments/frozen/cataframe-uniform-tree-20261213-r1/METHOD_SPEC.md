# Uniform temporal-pair compression tree, v1

New method; not EFS-paper and not a claim of original adjacent agglomeration.
Frozen before this candidate's validation scores. Val10 only; test91 untouched.

Uniform full-K at 0.25fps is the reference. Original Uniform chronological
pairs are leaves. Merge only contiguous adjacent leaf intervals. Each node
keeps ONE original real temporal pair; no synthetic/averaged image or time.
The total remaining pair count fixes actual even K. Ratios fixed: 0.75 and
0.50 of full pair count, rounded with Python round, at least 1 pair.

Frozen DINO CLS and 16x16 patch cache only. No BLIP, GT, output or test scores.
Correct pooling: reshape [N,16,16,D] to [N,4,4,4,4,D] and mean axes (2,4),
which preserves D and yields [N,4,4,D]. Old v1-v6 averaged (3,5), incorrectly
averaging the feature channel; their numeric outcomes remain historical but
claims about the specified spatial-patch semantics are withdrawn.

Normalize raw region means and CLS. For leaves a,b compare the first frame
with first, second with second. d_global is mean((1-cos)/2) across the two
frames. d_region is (1-cos)/2 at corresponding 4x4 spatial regions, aggregated
as 0.5*median + 0.5*Q90 separately per frame and averaged across two frames.
d(a,b) = 0.5*d_global + 0.5*d_region. No optical correspondence or local search.
These are local visual descriptors, not semantic operation labels.

For contiguous interval S choose a real leaf medoid r minimizing
L(S)=sum_{i in S} d(i,r). Ties choose earliest rank. Merge adjacent A,B by
minimum incremental loss L(A union B)-L(A)-L(B), ties earliest interval.
Record the full tree to one node; cut the SAME tree at target pair counts.
For each cut emit its node medoids chronologically, preserving original leaf
pair members, original within-pair span, and pair mean timestamp exactly.
Time coverage and long gaps may change; quantify them instead of claiming
pure visual intervention. Nodes cover all Uniform leaves, but retained pairs
are not guaranteed to hit every GT instance; posthoc instance audit reports it.

Arms: full Uniform reused; tree75, tree50, and standard common1fps Uniform75,
Uniform50 with exactly matching actual K per video. Uniform reduced arms use
round(linspace(0,pool_count-1,K)); they may form different input pairs.

Primary fixed: equal mean pooled Macro-F1, mean-video Edit, pooled F1@25/50.
Report all six metrics, per-video paired deltas, actual K, visual tokens,
prefill proxy processor/input costs, generation costs and feature/selection
costs separately. Full cached-feature extraction is a sunk research cost;
report cold cost unknown unless independently measured; no speedup claim
from token count alone. Cached-feature selection timing is reported.

Exploratory near-retention: Primary within 2 percentage points of full
Uniform AND each Macro-F1/Edit/F1@25/F1@50 within 3 points. Fixed practical
tolerances, not theoretical/statistical noninferiority margins. Compare same
budget Uniform too. Val10 reused repeatedly: descriptive feasibility only,
not statistical proof or independent generalization. No post-result tuning.
No automatic test launch in this phase; deliver the compression curve first.
