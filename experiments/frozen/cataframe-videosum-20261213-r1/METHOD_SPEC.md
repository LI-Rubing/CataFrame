# VideoSum official v0.0.8, fixed r1

Paper: Garcia-Peraza-Herrera, Ourselin, Vercauteren, VideoSum: A Python Library for Surgical Video Summarization (2023), arXiv:2303.10173. Official https://github.com/luiscarlosgph/videosum. Use published tag v0.0.8, commit1fc094f694321b38caa15e8792e6fa41f387196a; preserve the initially inspected newer main separately. This is a library of algorithms, not one monolithic method.

## Frozen algorithms and scope

Evaluate official `inception`, `uid`, `scda` separately. `time` uses round(linspace(0,N-1,K)) in official code, exactly the current common-pool Uniform; verify and reuse it, not a new GPU arm. All three algorithms are evaluated on val10; the same frozen algorithms then run on test91 without choosing settings or methods by scores. No Ours tuning, test-dependent adjustment, push, deletion or Overleaf edits.

Common frozen approximately1fps candidate pool, cap1024, actual original indices and timestamps. K=existing per-video .25fps-equivalent even budget (same as Uniform). No GT is used for features or selection. Original VideoSum ffmpeg reader is replaced by this shared pool; collage rendering is excluded, so individual original frames with true times reach the unchanged32B worker. State these task/input adaptations when citing results.

## Official visual feature extractor

Use official `src/inception.py`, default FID InceptionV3, output block3. Required exact weight file is `pt_inception-2015-12-05-6726825d.pth` from the upstream URL embedded in that module. Do not replace it with ordinary torchvision Inception, DINO or a different FID architecture. Source retrieval must honor the user's model-download constraint; no GPU launch until correct weights are available and verified.

RGB uint8→float32/255; bilinear299x299 align_corners=False; scale2x-1, exactly official forward. Compute unpooled N×2048×8×8 tensor once in float32, obtain official global2048D pooled vector by spatial mean and official SCDA descriptor from the same tensor. Official SCDA: sum over channels, threshold strictly above mean, skimage connected components, select largest component, binary_fill_holes; concatenate descriptor channel mean and max. Empty masks cause an explicit failure, not silently fabricated features. No mixed precision or patch-label substitute.

## Official clustering

Execute the upstream source blocks rather than an invented new selector. Inception uses FAISS METRIC_L2 (squared Euclidean in code), clipped nonnegative and divided by its maximum; KMedoids(metric='precomputed',method='pam',init='k-medoids++',random_state=0). UID uses the official numba_uid univariate Wasserstein distance from each global vector's mean/std (eps1e-6), normalized by matrix maximum, same PAM settings. SCDA uses official cosine distance, normalized by maximum; KMedoids leaves method unspecified (sklearn-extra0.3.0 default alternate), init k-medoids++,random_state0. These details differ from the paper's shorthand L2 description for SCDA: follow released code and disclose the discrepancy.

Time smoothing=0, the official default, for all methods. No grid search. Default max_iter300. CPU FAISS1.7.4 and sklearn-extra0.3.0 in an isolated dependency directory; GPU feature extraction only on8h20-3 under one formal shepherd run. CPU FAISS preserves the official distance API, not a replacement clustering algorithm. Shared system dependencies are not downgraded.

Sort medoid indices by actual source time for inference; audit unique count exactlyK, candidate membership, actual timestamps, temporal-pair membership after sorting, processor grid and prompt. Save labels, medoids, distances/descriptor hashes, iteration counts, objective and elapsed times. No silent filling if underfull or duplicate selection; fail the audit instead.

## Evaluation

Same Qwen3-VL-32B-Instruct BF16, rel4v2 prompt, actual256x192 grid, greedy max_new_tokens4096 as current paired Uniform/Tree experiments. Reuse the existing worker and evaluator. Main Accuracy/Macro-F1/F1@25/F1@50 and actualK; auxiliary Edit/F1@10 and per-video paired results. Report feature extraction, clustering and downstream inference costs separately; no weighted composite ranking. Model classes/instance labels never enter selection. Freeze source, config and upstream commit before downstream scoring; preserve actual model checksum and runtime version metadata.
