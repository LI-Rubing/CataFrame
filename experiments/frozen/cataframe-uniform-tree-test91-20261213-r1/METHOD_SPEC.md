# Frozen Uniform pair-tree v1: test91 confirmation

Chosen from val10: Tree75. No Tree50 or weight/threshold search on test.
User authorized full91 on 2026-12-13 after val report. Scientific functions
norm/pool_patch/distances/build_tree are an exact byte copy of val source
(tree_selector.py); no modification to global/local weights, patch pooling,
medoid cost, adjacency, chronological ordering or tie breaks.

Leaf count L = full common1fps Uniform K / 2. Remaining pairs
max(1,round(L*0.75)); actual K = 2*remaining pairs. Three new arms per video:
tree75, standard common-pool uniform75, original-pair-preserving uniform_pair75.
Full common-pool Uniform reused only after exact input/protocol audits;
otherwise enqueue matching full Uniform, never silently substitute older
uniform0.25fps with different source frames.

Same 1fps candidate cache, Qwen3-VL-32B-Instruct BF16, rel4 v2 prompt,
256x192 processor do_resize=false, greedy max_new_tokens4096. Real source
timestamps only, original temporal pairs unchanged in tree and pair control.
No GT or model outputs read by selection. Record tree intervals, medoids,
merge loss, actual frame counts and hashes before any new test inference.

Fixed metrics: Accuracy, Macro-F1, Edit, F1@10/25/50. Primary = equal mean
pooled Macro-F1, mean-video Edit, pooled F1@25 and F1@50. Paired per-video
means reported separately. Descriptive near-retention tolerances unchanged:
Primary loss <=2pp, each Macro-F1/Edit/F1@25/F1@50 loss <=3pp vs full Uniform.
These are practical tolerances, not statistical noninferiority proof.

Report actual K, visual/input tokens, decode/processor/generation cost, cached
selection cost; do not call reduced tokens cold end-to-end speedup. Report
instance IoU25 one-to-one matches, evidence coverage and boundary errors.
No post-test adjustment. Complete even if frozen method loses.

This dataset test91 has previously been viewed for other methods; candidate
selection here used only val10. No claim of a never-exposed test set or clinical
causality. Original phases6/9 merge under the rel4 evaluation mapping.
