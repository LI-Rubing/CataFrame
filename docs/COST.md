# Cost measurement protocol

Use separate timing boundaries:

- 1 fps pool decode: source-video decode and resize for the candidate pool.
- DINO extraction: processor plus forward over the candidate pool; cold state only.
- Selection: cached feature load, patch pooling, distance, and tree construction.
- VLM decode: selected-frame source decoding.
- Processor: Qwen processor time.
- Generation: model prefill and decode.
- Model load: recorded separately; do not include it in per-video timings.

Report cold and warm feature states separately. Cold end-to-end includes 1 fps pool decode, DINO extraction, selection, selected-frame decode, processor, and generation. Warm end-to-end excludes pool decode and DINO extraction but includes cached-feature selection. Do not treat cached selection time as a complete cold cost.
