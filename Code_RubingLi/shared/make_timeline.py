"""Per-second ground truth, meta/timeline_{split}.csv."""
import argparse
import json
import os

import numpy as np
import pandas as pd

from label_sets import phase_to_class


def timeline_for_video(segments: pd.DataFrame, fps: float, phase_class: dict) -> pd.DataFrame:
    """segments: rows of one video (start_frame, end_frame inclusive, phase_id)."""
    segments = segments.sort_values("start_frame")
    first, last = int(segments.start_frame.min()), int(segments.end_frame.max())
    starts = segments.start_frame.to_numpy()
    rows = []
    sec = int(np.ceil(first / fps - 0.5)) if first > 0 else 0
    while True:
        frame = int((sec + 0.5) * fps)
        if frame > last:
            break
        if frame >= first:
            seg = segments.iloc[int(np.searchsorted(starts, frame, side="right")) - 1]
            assert seg.start_frame <= frame <= seg.end_frame
            pid = int(seg.phase_id)
            rows.append((sec, frame, pid, phase_class.get(pid, 0)))
        sec += 1
    return pd.DataFrame(rows, columns=["sec", "frame", "phase_id", "class_id"])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--label_set", default="rel4")
    p.add_argument("--meta_dir", default="meta")
    p.add_argument("--force", action="store_true", help="overwrite an existing timeline")
    args = p.parse_args()  # no configs/default.yaml: its clip defaults (model, k) do not apply

    out = os.path.join(args.meta_dir, f"timeline_{args.split}.csv")
    if os.path.exists(out) and not args.force:
        print(f"{out} already exists; it is fixed and shared. Use --force to regenerate.")
        return
    with open(os.path.join(args.meta_dir, "splits.json")) as f:
        video_ids = json.load(f)[args.split]
    seg = pd.read_csv(os.path.join(args.meta_dir, "segments.csv"))
    fps = pd.read_csv(os.path.join(args.meta_dir, "videos.csv")).set_index("video_id").fps
    phase_class = phase_to_class(args.label_set)

    parts = []
    for v in sorted(video_ids):
        t = timeline_for_video(seg[seg.video_id == v], float(fps[v]), phase_class)
        t.insert(0, "video_id", v)
        assert (np.diff(t.sec) == 1).all(), f"video {v}: seconds not contiguous"
        parts.append(t)
    tl = pd.concat(parts, ignore_index=True)
    tl.to_csv(out, index=False)
    scored = (tl.class_id > 0).mean()
    print(f"saved {out}: {tl.video_id.nunique()} videos, {len(tl)} s "
          f"({len(tl) / 3600:.2f} h), {scored:.1%} in {args.label_set} classes")
    print(tl[tl.class_id > 0].class_id.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
