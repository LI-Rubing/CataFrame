"""CPU-only audit and paired comparisons for the complete frozen rel4 benchmark."""
import argparse
import csv
import json
from pathlib import Path

METHODS = ('uniform', 'uniform_ends', 'sharpness_uniform', 'hist_coverage',
           'dinov2_coverage', 'dafs_cached', 'focus_blip_hf', 'blip_topk_hf', 'bolt_blip_hf',
           *(f'random_s{s}' for s in range(5)))
REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'


def metrics(records):
    correct = sum(r['pred_class_id'] == r['class_id'] for r in records)
    f1 = []
    for label in (1, 2, 3, 4):
        tp = sum(r['class_id'] == label and r['pred_class_id'] == label for r in records)
        fp = sum(r['class_id'] != label and r['pred_class_id'] == label for r in records)
        fn = sum(r['class_id'] == label and r['pred_class_id'] != label for r in records)
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
    return correct, correct / len(records), sum(f1) / 4


def audit(root, meta_dir):
    tables = {}
    frozen = set()
    for split, suffix, n in [('val', '', 64), ('test', '_n100', 400)]:
        with (meta_dir / f'clips_{split}_len10_rel4{suffix}.csv').open() as stream:
            expected = {r['clip_id']: int(r['class_id']) for r in csv.DictReader(stream)}
        assert len(expected) == n
        settings = [(m, k) for m in METHODS for k in (2, 4, 6)] + [('text_only', 0)]
        for method, k in settings:
            prefix = 'textonly' if k == 0 else f'{method}_k{k}'
            path = root / split / f'{prefix}_len10_rel4{suffix}_Qwen3-VL-8B-Instruct.jsonl'
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            table = {r['clip_id']: r for r in records}
            assert len(records) == len(table) == n, (path, len(records), len(table), n)
            assert set(table) == set(expected), path
            for clip, r in table.items():
                assert r['class_id'] == expected[clip], (path, clip)
                assert (r['selector'], r['k']) == (method, k), path
                assert r['model'] == 'Qwen/Qwen3-VL-8B-Instruct', path
                assert r['model_revision'] == REVISION and r['quant'] == 'none', path
                assert r['label_set'] == 'rel4' and r['list_tag'] == suffix.lstrip('_'), path
                frozen.add(r['prompt_version'])
                if k:
                    idx = r['selected_indices']
                    assert len(idx) == len(set(idx)) == k and idx == sorted(idx), (path, clip)
                    assert all(0 <= i < 50 for i in idx), (path, clip, idx)
            tables[split, method, k] = table
    assert len(frozen) == 1, frozen
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path)
    p.add_argument('--meta-dir', type=Path, default=Path('meta'))
    p.add_argument('--output', type=Path, required=True, help='New directory; must not exist')
    args = p.parse_args()
    tables = audit(args.results, args.meta_dir)
    n_records = sum(len(t) for t in tables.values())
    lines = ['# Full rel4 benchmark', '',
             f'Verified: {len(tables)} complete settings, {n_records} records, '
             'frozen 8B revision and prompt.', '',
             'Raw generated predictions; invalid outputs count as errors. FOCUS uses HF BLIP adaptation.', '']
    paired = []
    for split in ('val', 'test'):
        lines += [f'## {split}', '',
                  '| Method | K | Correct / N | Accuracy | Macro-F1 | Invalid | Wins / losses vs uniform |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for (s, method, k), table in tables.items():
            if s != split:
                continue
            records = list(table.values())
            correct, acc, f1 = metrics(records)
            invalid = sum(r['pred_class_id'] not in (1, 2, 3, 4) for r in records)
            wins = losses = 0
            if k:
                base = tables[split, 'uniform', k]
                for clip, r in table.items():
                    b = base[clip]
                    assert r['frame_cache_id'] == b['frame_cache_id'], (split, method, k, clip)
                    wc = r['pred_class_id'] == r['class_id']
                    bc = b['pred_class_id'] == b['class_id']
                    wins += wc and not bc
                    losses += bc and not wc
                    paired.append(dict(split=split, method=method, k=k, clip_id=clip,
                                       class_id=r['class_id'], pred=r['pred_class_id'],
                                       uniform_pred=b['pred_class_id'],
                                       outcome='win' if wc and not bc else 'loss' if bc and not wc else 'tie',
                                       selected_indices=r['selected_indices']))
            lines.append(f'| {method} | {k} | {correct}/{len(records)} | {acc:.4f} | {f1:.4f} | {invalid} | {wins}/{losses} |')
        lines.append('')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    (args.output / 'paired.json').write_text(json.dumps(paired, indent=2))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
