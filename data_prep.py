"""[1] Parse Cataract-101 annotations into contiguous same-phase segments.

    python data_prep.py
Formats (checked with inspect_data.py; all ';'-separated with a header):
  annotations.csv: VideoID;FrameNo;Phase   (FrameNo = zero-based START frame of a phase)
  videos.csv:      VideoID;Frames;FPS;Surgeon;Experience
  phases.csv:      Phase;Meaning
A phase lasts from its start frame to the frame before the next annotation; the last one
lasts until the end of the video. Frames before the first annotation are unlabeled and
dropped. Consecutive annotations of the same phase are merged into one segment.

Outputs: {meta_dir}/segments.csv
           video_id, phase_id, phase_name, start_frame, end_frame (inclusive), duration_sec
         {meta_dir}/videos.csv
           video_id, video_file, n_frames, fps, surgeon, experience
"""
import argparse
import os

import pandas as pd

from common import parse_args, read_csv_auto


def build_segments(ann: pd.DataFrame, videos: pd.DataFrame, phase_names: dict) -> pd.DataFrame:
    rows = []
    vinfo = videos.set_index("video_id")
    for vid, g in ann.groupby("video_id", sort=True):
        g = g.sort_values("frame")
        n_frames, fps = int(vinfo.loc[vid, "n_frames"]), float(vinfo.loc[vid, "fps"])
        starts, phases = g["frame"].tolist(), g["phase"].tolist()
        for i, (s, ph) in enumerate(zip(starts, phases)):
            e = (starts[i + 1] - 1) if i + 1 < len(starts) else n_frames - 1
            if e < s:  # duplicate start frame: zero-length, nothing to keep
                continue
            if rows and rows[-1]["video_id"] == vid and rows[-1]["phase_id"] == ph \
                    and rows[-1]["end_frame"] == s - 1:
                rows[-1]["end_frame"] = e  # same phase continues: merge
                continue
            rows.append({"video_id": vid, "phase_id": ph, "phase_name": phase_names[ph],
                         "start_frame": s, "end_frame": e, "fps": fps})
    seg = pd.DataFrame(rows)
    seg["duration_sec"] = (seg.end_frame - seg.start_frame + 1) / seg.fps
    return seg.drop(columns="fps")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations_csv", default="data/cataract-101/annotations.csv")
    p.add_argument("--videos_csv", default="data/cataract-101/videos.csv")
    p.add_argument("--phases_csv", default="data/cataract-101/phases.csv")
    p.add_argument("--videos_dir", default="data/cataract-101/videos")
    p.add_argument("--meta_dir", default="meta")
    p.add_argument("--check_videos", action="store_true",
                   help="open every video with OpenCV and compare its frame count/fps")
    args = parse_args(p)

    ann = read_csv_auto(args.annotations_csv).rename(
        columns={"VideoID": "video_id", "FrameNo": "frame", "Phase": "phase"})
    videos = read_csv_auto(args.videos_csv).rename(
        columns={"VideoID": "video_id", "Frames": "n_frames", "FPS": "fps",
                 "Surgeon": "surgeon", "Experience": "experience"})
    phases = read_csv_auto(args.phases_csv)
    phase_names = dict(zip(phases["Phase"], phases["Meaning"].str.strip()))
    videos["video_file"] = [f"case_{v}.mp4" for v in videos.video_id]

    # sanity checks
    missing = set(ann.video_id) - set(videos.video_id)
    assert not missing, f"annotated videos missing from videos.csv: {missing}"
    assert set(ann.phase) <= set(phase_names), "unknown phase ids in annotations"
    late = ann.merge(videos, on="video_id").query("frame >= n_frames")
    assert late.empty, f"annotation frames beyond video end:\n{late}"
    no_ann = set(videos.video_id) - set(ann.video_id)
    if no_ann:
        print(f"WARNING: videos without annotations: {sorted(no_ann)}")

    if args.check_videos:
        import cv2
        bad = 0
        for r in videos.itertuples():
            cap = cv2.VideoCapture(os.path.join(args.videos_dir, r.video_file))
            n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            if n != r.n_frames or abs(fps - r.fps) > 0.01:
                bad += 1
                print(f"  video {r.video_id}: csv frames={r.n_frames} fps={r.fps}, "
                      f"opencv frames={n} fps={fps:.2f}")
        print(f"checked {len(videos)} videos, {bad} mismatches")

    seg = build_segments(ann, videos, phase_names)
    unlabeled = ann.groupby("video_id").frame.min().sum()
    labeled = (seg.end_frame - seg.start_frame + 1).sum()
    os.makedirs(args.meta_dir, exist_ok=True)
    videos[["video_id", "video_file", "n_frames", "fps", "surgeon", "experience"]].to_csv(
        os.path.join(args.meta_dir, "videos.csv"), index=False)
    out = os.path.join(args.meta_dir, "segments.csv")
    seg.to_csv(out, index=False, float_format="%.2f")
    print(f"{len(ann)} annotations in {ann.video_id.nunique()} videos -> {len(seg)} segments")
    print(f"labeled frames {labeled}, unlabeled (before first annotation, dropped) {unlabeled}")
    print(f"phases: {phase_names}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
