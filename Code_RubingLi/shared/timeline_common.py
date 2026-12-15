"""Timeline helpers."""
import argparse
import glob
import json
import os

import pandas as pd

from common import load_results, model_short

RESULTS_DIR = "results_timeline"


def add_common_args(p: argparse.ArgumentParser, model: bool = True):
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--label_set", default="rel4")
    p.add_argument("--meta_dir", default="meta")
    p.add_argument("--cache_dir", default="cache")
    p.add_argument("--timeline_dir", default=RESULTS_DIR,
                   help="results of the timeline experiment (not the clip results dir)")
    p.add_argument("--limit_videos", type=int, default=None, help="only the first N videos")
    p.add_argument("--shard", type=int, default=0, help="this process runs videos i, i+n, ...")
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    if model:
        p.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
        p.add_argument("--model_revision", default=None)
        p.add_argument("--quant", default="none", choices=["none", "4bit", "8bit"])
        p.add_argument("--batch_size", type=int, default=8)
        p.add_argument("--max_new_tokens", type=int, default=10)


def load_timeline(meta_dir: str, split: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(meta_dir, f"timeline_{split}.csv"))


def my_videos(tl: pd.DataFrame, args) -> list[int]:
    """Videos of this shard, in a fixed order."""
    videos = sorted(tl.video_id.unique())
    if args.limit_videos:
        videos = videos[:args.limit_videos]
    if not 0 <= args.shard < args.n_shards:
        raise SystemExit(f"--shard must be in [0, {args.n_shards})")
    return videos[args.shard::args.n_shards]


def result_file(args, stem: str) -> str:
    """{results_dir}/{split}/{stem}_{model}[__s{i}of{n}].jsonl; shards are merged when read."""
    name = f"{stem}_{model_short(args.model, args.quant)}" if hasattr(args, "model") else stem
    if args.n_shards > 1:
        name += f"__s{args.shard}of{args.n_shards}"
    return os.path.join(args.timeline_dir, args.split, name + ".jsonl")


def load_merged(results_dir: str, split: str, name: str) -> dict:
    """All records of one setting, merging its shard files. name: file name without
    .jsonl and without the shard suffix."""
    out = {}
    pattern = os.path.join(results_dir, split, glob.escape(name))
    for path in sorted(glob.glob(pattern + ".jsonl") + glob.glob(pattern + "__s*of*.jsonl")):
        for clip_id, r in load_results(path).items():
            if clip_id in out:
                raise SystemExit(f"{clip_id} appears twice in the shards of {name}")
            out[clip_id] = r
    return out


def setting_names(results_dir: str, split: str, prefix: str) -> list[str]:
    """Setting names (shard suffix removed) of all result files starting with prefix."""
    names = set()
    for path in glob.glob(os.path.join(results_dir, split, prefix + "*.jsonl")):
        names.add(os.path.basename(path)[:-len(".jsonl")].split("__s")[0])
    return sorted(names)


def append_jsonl(f, record: dict):
    f.write(json.dumps(record) + "\n")
    f.flush()
