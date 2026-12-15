# Uniform coverage + visual-change-biased Tree, v3

Registered before new downstream scores, 2026-12-13. User authorized testing
the proposed coverage/boundary setting on test91. Run val10, then test91 with
the SAME pre-frozen configuration regardless of val outcomes. No tuning on
either split in this run. Earlier methods have exposed test91; no pristine
test-set or medical causal claim. Preserve all historical outputs.

## Common budget and coverage anchors
For each video use existing target_k(duration), ~.25fps, even K, identical to
the audited common1fps Uniform. Let M=K/2 and U be that Uniform's ordered
frame pairs. Keep pairs U[0],U[2],U[4],... and U[M-1] (end guard), with no
duplicates. This reserves approximately half the pairs, including both ends.
It limits gaps through real retained anchors rather than assigning a fake
timestamp to a medoid. Record actual max gap and pair spans. F=M-|anchors|
remaining pairs are selected by a tree from a dense candidate backbone.

The dense backbone is N=min(common1fps pool size,4K), even, rint-linspace
positions within the SAME frozen pool, typically ~500 frames for K~125.
Consecutive dense positions form disjoint real two-frame leaves. Remove any
leaf whose closed time interval overlaps a protected Uniform pair interval;
this also prevents sorted model inputs from interleaving/splitting pairs. All remaining
leaves are chronologically ordered. Nodes are contiguous intervals in this
remaining-leaf sequence; their real temporal envelopes may contain protected
anchors that are separately preserved. No cross-video or synthetic frames.

## Frozen visual signals
Use existing DINOv2-small CLS and16x16 patch384 cache. Correct spatial pooling
is mean axes(2,4) of [N,4,4,4,4,D] -> [N,4,4,D], L2 normalize. Corresponding
4x4 patch locations only, no optical flow/neighborhood correspondence.
d_frame(a,b)=.5*(1-cos(CLS_a,CLS_b))/2 +
 .5*(.5 median_r patch_dist_r + .5 Q90_r patch_dist_r),
where patch_dist_r=(1-cos(patch_ar,patch_br))/2.
d_pair(i,j)=.5*[d_frame(i_first,j_first)+d_frame(i_second,j_second)].
Divide d_pair by Q95 of positive off-diagonal distances, clip[0,1].
b_i=d_frame(i_first,i_second), divided by Q95 of positive b across eligible
leaves, clipped[0,1]. If no positive values exist, use scale1 and zero signal.
This measures visual change WITHIN a real dense pair; changes between dense
pairs can be missed. It is not a learned/verified surgical phase boundary.

## Two pre-registered arms (only lambda differs)
coverage_tree: lambda=0.
boundary_tree: lambda=.25.
For interval S and representative leaf j in S:
 C(S,j)=sum_{i in S} d_pair_norm(i,j) + lambda*|S|*(1-b_j).
Representative is the earliest minimizer, C(S)=min_j C(S,j).
Start with singleton leaves. Merge only adjacent nodes minimizing
C(A union B)-C(A)-C(B), earliest chronological tie. Stop at exactly F nodes;
retain each real representative pair plus protected Uniform pairs. Cache
unchanged edge objectives with a heap; verify against exhaustive greedy
algorithm on random, zero-distance and tied CPU cases before inference.
For lambda0 this is normalized sum-medoid distortion. For lambda.25 it is
a visual-change preference objective, not a theoretical semantic loss.

Output sorted unique exactly K, true source/native-fps timestamps. Fixed
anchors and dense pool are identical between arms; selected time coverage
and other pair members can differ, so this is not pure visual causality.

## Inference and reporting
Unmodified Qwen3-VL-32B-Instruct BF16 worker, original rel4 v2 prompt,
256x192 do_resize=false, actual timestamp tokens, greedy max_new_tokens4096.
Audit full Uniform input reuse per video; never substitute a differing old
baseline. No GT/downstream access in selection or worker. Selection JSON
contains only method/video/split/K/source frames/real timestamps and flags.
Freeze sources and all val+test selections BEFORE any new inference.

Main table: actual K, Accuracy, Macro-F1, F1@25/50, inference/selection cost.
No weighted composite ranking. Edit and F1@10 are auxiliary diagnostics.
Keep evaluator's legacy composite fields only for historical compatibility.
After inference use GT offline for original/mapped instance diagnostics,
one-to-one IoU25 matches, boundary-near evidence and sequence oscillations.
Original phases6/9 merge in rel4; non-target mapped0 is not medical idle.
Frame Acc excludes unknown annotations; sequence metrics exclude0 runs.
No human surgical semantic validation. No cold DINO cost/speedup claim.
Compare both new arms to same-K Uniform and each other. Include already
evaluated EFS-paper only with per-video K/protocol mismatch disclosure.
