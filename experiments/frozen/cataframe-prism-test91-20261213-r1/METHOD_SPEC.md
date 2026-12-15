# PRISM official-code adaptation, frozen r1

Target: Rajpal et al., Less is More: Label-Guided Efficient Summarization of Procedural and Instructional Videos, arXiv:2601.12243v3 (PDF archived). Official repository https://github.com/Shreyarajpal12/PRISM-code, commit 2c781b7a9d9997acb2f46dd340ed6920edf4c3bb. Historical method_id prism_fl is unrelated and untouched.

Display name: **PRISM (official-code adaptation; Qwen32B labels; fixed-K)**. This is not an exact reproduction of the paper's captioning experiments. Code and configuration are frozen before new downstream scores. No tuning on val or test in this run.

## Official behavior retained

Use the existing frozen common approximately 1fps candidate pool, capped at1024; retain actual original frame indices. This differs from official native every-integer-second extraction. ResNet-18 microsoft/resnet-18 logits (1000D, as official code, rather than paper's512D pooled embedding); consecutive Euclidean difference; threshold30; ruptures PELT l2 penalty1, default min_size2 and jump5. Official map_frames_bidirectional neighbor_threshold3, take_both=False. Official 1-based indexing retained until mapping to common pool positions.

Adaptive groups of10 filtered frames; group mean consecutive feature differences compared to median of group means; high groups select the source frames preceding their two largest differences, low groups select one random frame. Seed20261213+video_id. Call once (the official caller's unpack/retry would call its random sampler twice). A singleton group is emitted once, correcting the official accidental duplicate. These are explicit engineering fixes, not silently claimed exact bitwise reproduction. Empty sets stay empty; no synthetic label or forced visual anchor fallback.

## Semantic anchoring

Frozen Qwen3-VL-32B-Instruct BF16 replaces MiniCPM/Ollama captioning and GPT-4o label extraction/validation, using three separate greedy calls per adaptively sampled frame: visual caption,5–6 word specific label, then0/1 importance validation. Save all three raw answers. Prompts mention surgical procedure only as domain context; contain no target phase list, video GT, timestamps, instance IDs or downstream predictions. Validation is model-generated, not human verified. Max new tokens96/40/8 respectively. No external paid API call.

CLIP openai/clip-vit-base-patch32 (official encoder), text prefix 'a photo of '. Image and text vectors L2 normalized; save actual cosine matrix and per-image min–max rescaling. Follow official rescaled threshold0.9. This often makes the maximum approximately1, so this is not calibrated semantic confidence; explicitly record pass counts. No switch to literal raw cosine0.9 if that produces few/no matches. All filtered frames (not just adaptive anchors) are scored, as official function does. Generated labels retain duplicates, matching official behavior.

## Fixed-budget transfer to stage recovery

Official full_pipeline_example already exports a score for every candidate. Reproduce its final four-channel average: (1) video-min–max next-frame ResNet difference; (2) within10 original-candidate group min–max difference for adaptive frames, zero otherwise; (3) maximum normalized CLIP-label score for semantically accepted filtered frames, zero otherwise; (4) label-frequency/4 within consecutive groups of four adaptive frames, zero for an incomplete group. Last difference repeats the preceding difference. Preserve official None-label frequency behavior in the score channel, recording groups for audit.

Take highestK scores, ties by earliest real timestamp, then sort by real time. K is exactly the existing Uniform budget round(duration*.25), rounded down to even, maximum1024. This is an explicit fixed-K score adaptation, not a native PRISM fixed-budget algorithm; it may include unanchored frames via the official dense difference channel. Also save native Stage1/adaptive/semantic sets and all score channels, not just the final selection. No hidden padding. Stage3 four-image collages/recursive prose summaries/audio are excluded: the shared downstream evaluator requires actual individual frames with true times. Record natural selected count, fixed-K count, flexible pair spans, candidate hash, prompts and runtime separately.

## Evaluation

First complete val10. Reuse only exactly audited Uniform inputs. Same rel4v2 prompt,32B BF16,256x192 actual processor input,greedy4096 and true sorted timestamps as existing common-pool table. Accuracy/Macro-F1/F1@25/F1@50 main; Edit/F1@10 auxiliary. No composite winner. Selection labels never reach downstream worker. Freeze source hashes before first downstream score; do not choose parameters by test. Initial scope is working implementation and val10 validation; do not present a PRISM test91 number until actually completed.


## Test91 continuation
All scientific parameters and prompts are unchanged from completed val10. Worker adaptations only parameterize split paths and filter actual test rows. No test-score-based tuning. Preserve original val source and results. Exact common-pool Uniform controls are reused after the same101-row audit in the VideoSum run. This remains an official-code Qwen-label/fixedK task adaptation, not an exact paper reproduction.
