#!/usr/bin/env bash
# Full frozen rel4 benchmark, executed only on the designated HAPI H20 node.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CATAFRAME_GPU:?Set the verified GPU index}"
: "${CATAFRAME_PYTHON:?Set the isolated remote Python}"
: "${CATAFRAME_BENCH_OUTPUT:?Set a dedicated result directory}"
export CUDA_VISIBLE_DEVICES="$CATAFRAME_GPU"
export CATAFRAME_REMOTE_RUN=HAPI
export TOKENIZERS_PARALLELISM=false
"$CATAFRAME_PYTHON" - <<'PY'
import platform
import torch, transformers
assert platform.system() == 'Linux'
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert 'H20' in torch.cuda.get_device_name(0)
assert transformers.__version__ == '5.5.4', transformers.__version__
assert torch.cuda.mem_get_info(0)[0] >= 30 * 2**30
print('Full benchmark:', torch.cuda.get_device_name(0), torch.__version__, transformers.__version__, flush=True)
PY
common=(--label_set rel4 --clip_len 10
  --model Qwen/Qwen3-VL-8B-Instruct
  --model_revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
  --quant none --batch_size 4 --max_new_tokens 10 --seed 42
  --results_dir "$CATAFRAME_BENCH_OUTPUT")
methods=(uniform uniform_ends sharpness_uniform hist_coverage dinov2_coverage
  dafs_cached focus_blip_hf blip_topk_hf bolt_blip_hf
  random_s0 random_s1 random_s2 random_s3 random_s4)
# Fixed settings on both splits; no fitting or prompt edits between them.
"$CATAFRAME_PYTHON" -u sweep.py "${common[@]}" --split val \
  --selectors "${methods[@]}" --ks 2 4 6 --text_only
"$CATAFRAME_PYTHON" -u sweep.py "${common[@]}" --split test --list_tag n100 \
  --selectors "${methods[@]}" --ks 2 4 6 --text_only
"$CATAFRAME_PYTHON" - "$CATAFRAME_BENCH_OUTPUT" <<'PY'
import csv, json, sys
from pathlib import Path
root = Path(sys.argv[1])
methods = ['uniform', 'uniform_ends', 'sharpness_uniform', 'hist_coverage',
           'dinov2_coverage', 'dafs_cached', 'focus_blip_hf', 'blip_topk_hf', 'bolt_blip_hf',
           *(f'random_s{s}' for s in range(5))]
n_settings = n_records = 0
for split, suffix, count in [('val', '', 64), ('test', '_n100', 400)]:
    with open(f'meta/clips_{split}_len10_rel4{suffix}.csv') as stream:
        expected = {r['clip_id'] for r in csv.DictReader(stream)}
    assert len(expected) == count
    names = [f'{method}_k{k}_len10_rel4{suffix}_Qwen3-VL-8B-Instruct'
             for method in methods for k in (2, 4, 6)]
    names.append(f'textonly_len10_rel4{suffix}_Qwen3-VL-8B-Instruct')
    for name in names:
        path = root / split / (name + '.jsonl')
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        assert len(records) == count, (path, len(records), count)
        assert {r['clip_id'] for r in records} == expected, path
        assert all(r['model_revision'] == '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
                   for r in records), path
        n_settings += 1
        n_records += len(records)
print(f'Verified all {n_settings} settings and {n_records} prediction records.', flush=True)
PY
"$CATAFRAME_PYTHON" evaluate.py --results_dir "$CATAFRAME_BENCH_OUTPUT"
printf '\nFULL BENCHMARK COMPLETED: %s\n' "$CATAFRAME_BENCH_OUTPUT"
