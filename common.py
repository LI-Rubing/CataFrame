"""Small shared helpers: config loading, seeding, file naming."""
import argparse
import csv
import json
import os
import random

import numpy as np
import yaml


def parse_args(parser: argparse.ArgumentParser, argv=None):
    """Parse CLI args, using values from --config (YAML) as defaults.

    Priority: command line > YAML config > argparse default.
    Only YAML keys that match an argument of this script are used.
    """
    parser.add_argument("--config", default="configs/default.yaml",
                        help="YAML file with default values (CLI overrides it)")
    pre, _ = parser.parse_known_args(argv)
    if pre.config and os.path.exists(pre.config):
        with open(pre.config) as f:
            cfg = yaml.safe_load(f) or {}
        dests = {a.dest for a in parser._actions}
        parser.set_defaults(**{k: v for k, v in cfg.items() if k in dests})
    return parser.parse_args(argv)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sniff_sep(path: str) -> str:
    """Detect the delimiter of a CSV file (Cataract-101 uses ';')."""
    with open(path, newline="") as f:
        head = f.read(4096)
    try:
        return csv.Sniffer().sniff(head, delimiters=";,\t").delimiter
    except csv.Error:
        return ","


def read_csv_auto(path: str):
    import pandas as pd
    df = pd.read_csv(path, sep=sniff_sep(path))
    df.columns = [c.strip() for c in df.columns]
    return df


def list_suffix(label_set: str = "all10", list_tag: str = "") -> str:
    """File-name part that identifies a clip list: '_rel4_n100'; empty for plain all10."""
    from label_sets import suffix
    return suffix(label_set) + (f"_{list_tag}" if list_tag else "")


WHOLE_PHASE = 0  # --clip_len 0: every sample is one whole phase segment (see make_clips.py)


def is_whole_phase(clip_len) -> bool:
    return float(clip_len) == WHOLE_PHASE


def len_tag(clip_len) -> str:
    """Clip length in file names: '10' for 10 s clips, 'phase' for whole phase segments."""
    return "phase" if is_whole_phase(clip_len) else fmt_num(clip_len)


def clips_path(meta_dir: str, split: str, clip_len, label_set: str = "all10",
               list_tag: str = "") -> str:
    return os.path.join(
        meta_dir, f"clips_{split}_len{len_tag(clip_len)}{list_suffix(label_set, list_tag)}.csv")


def fmt_num(x) -> str:
    """10.0 -> '10', 2.5 -> '2.5' (for file names)."""
    x = float(x)
    return str(int(x)) if x.is_integer() else str(x)


def model_short(model: str, quant: str = "none") -> str:
    name = model.rstrip("/").split("/")[-1]
    return name if quant in (None, "none") else f"{name}-{quant}"


def frame_dir(cache_dir: str, clip_id: str) -> str:
    return os.path.join(cache_dir, "frames", clip_id)


def is_cached(cache_dir: str, clip_id: str) -> bool:
    """A clip is cached once its meta.json exists (written last by extract_frames.py)."""
    return os.path.exists(os.path.join(frame_dir(cache_dir, clip_id), "meta.json"))


def load_results(path: str) -> dict:
    """clip_id -> record of one result file ({} if it does not exist)."""
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut by a crash: ignore, run.py redoes it
                    continue
                done[r["clip_id"]] = r
    return done
