"""[4] Extract candidate frames for every clip of a clip list and cache them.

    python extract_frames.py --split val --clip_len 10
    python extract_frames.py --split val --label_set rel4 --clip_len 0   # whole phases, 2 fps
Writes cache/frames/{clip_id}/{index:05d}.jpg and cache/frames/{clip_id}/meta.json.
meta.json is written last, so a clip counts as cached only when it is complete.
Clips that are already cached are skipped.
"""
import argparse
import json
import os
import shutil
import time
from multiprocessing import Pool

import cv2
import pandas as pd

from common import clips_path, frame_dir, is_cached, is_whole_phase, parse_args


def candidate_frame_numbers(start: int, end: int, video_fps: float, candidate_fps: float):
    """Frame numbers sampled at candidate_fps inside [start, end] (inclusive)."""
    step = video_fps / candidate_fps
    out, i = [], 0
    while True:
        f = start + int(round(i * step))
        if f > end:
            break
        out.append(f)
        i += 1
    return out


def resize_longest(img, size: int):
    h, w = img.shape[:2]
    s = size / max(h, w)
    if s >= 1:  # never upscale
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def read_frames(cap, frame_numbers):
    """Seek once to the first frame, then decode sequentially (grab() skips cheaply).

    Sequential decoding after one seek avoids the inaccuracy of seeking to every frame.
    """
    first, last = frame_numbers[0], frame_numbers[-1]
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if pos != first:
        raise RuntimeError(f"seek landed on frame {pos}, expected {first}")
    wanted = set(frame_numbers)
    frames = {}
    for f in range(first, last + 1):
        if f in wanted:
            ok, img = cap.read()
            if not ok:
                raise RuntimeError(f"could not read frame {f}")
            frames[f] = img
        elif not cap.grab():
            raise RuntimeError(f"could not grab frame {f}")
    return [frames[f] for f in frame_numbers]


def process_video(job):
    video_path, clips, cache_dir, candidate_fps, cache_size, quality = job
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [(c["clip_id"], f"cannot open {video_path}") for c in clips]
    fps = cap.get(cv2.CAP_PROP_FPS)
    errors = []
    for c in sorted(clips, key=lambda c: c["start_frame"]):
        nums = candidate_frame_numbers(c["start_frame"], c["end_frame"], fps, candidate_fps)
        out_dir = frame_dir(cache_dir, c["clip_id"])
        tmp_dir = out_dir + ".tmp"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(tmp_dir)
        try:
            imgs = read_frames(cap, nums)
            for i, img in enumerate(imgs):
                img = resize_longest(img, cache_size)
                cv2.imwrite(os.path.join(tmp_dir, f"{i:05d}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, quality])
            meta = {"clip_id": c["clip_id"], "video_id": int(c["video_id"]),
                    "start_frame": int(c["start_frame"]), "end_frame": int(c["end_frame"]),
                    "video_fps": fps, "candidate_fps": candidate_fps,
                    "cache_size": cache_size, "jpeg_quality": quality, "n_frames": len(nums),
                    "frame_numbers": nums}
            with open(os.path.join(tmp_dir, "meta.json"), "w") as f:
                json.dump(meta, f)
            shutil.rmtree(out_dir, ignore_errors=True)
            os.rename(tmp_dir, out_dir)
        except Exception as e:  # keep going with other clips; report at the end
            shutil.rmtree(tmp_dir, ignore_errors=True)
            errors.append((c["clip_id"], repr(e)))
    cap.release()
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta_dir", default="meta")
    p.add_argument("--cache_dir", default="cache")
    p.add_argument("--videos_dir", default="data/cataract-101/videos")
    p.add_argument("--split", default="val")
    p.add_argument("--clip_len", type=float, default=10,
                   help="seconds; 0 = whole phase segments")
    p.add_argument("--label_set", default="all10", help="all10 | rel4 (see label_sets.py)")
    p.add_argument("--list_tag", default="", help="which clip list, e.g. n100 (see README)")
    p.add_argument("--candidate_fps", type=float, default=5)
    p.add_argument("--phase_candidate_fps", type=float, default=2,
                   help="used instead of --candidate_fps for whole phase segments (--clip_len 0), "
                        "which last up to minutes")
    p.add_argument("--cache_size", type=int, default=448)
    p.add_argument("--jpeg_quality", type=int, default=90)
    p.add_argument("--limit", type=int, default=None, help="only the first N clips")
    p.add_argument("--workers", type=int, default=4)
    args = parse_args(p)

    clips = pd.read_csv(clips_path(args.meta_dir, args.split, args.clip_len, args.label_set,
                                   args.list_tag))
    if args.limit:
        clips = clips.head(args.limit)
    videos = pd.read_csv(os.path.join(args.meta_dir, "videos.csv")).set_index("video_id")
    fps = args.phase_candidate_fps if is_whole_phase(args.clip_len) else args.candidate_fps
    todo = clips[[not is_cached(args.cache_dir, c) for c in clips.clip_id]]
    print(f"{len(clips)} clips, {len(clips) - len(todo)} already cached, {len(todo)} to extract "
          f"at {fps:g} candidate frames/s")
    if todo.empty:
        return

    jobs = [(os.path.join(args.videos_dir, videos.loc[v, "video_file"]),
             g.to_dict("records"), args.cache_dir, fps,
             args.cache_size, args.jpeg_quality)
            for v, g in todo.groupby("video_id")]
    os.makedirs(os.path.join(args.cache_dir, "frames"), exist_ok=True)
    t0 = time.time()
    errors = []
    with Pool(args.workers) as pool:
        for i, err in enumerate(pool.imap_unordered(process_video, jobs), 1):
            errors += err
            print(f"\r  videos {i}/{len(jobs)}  ({time.time() - t0:.0f}s)", end="", flush=True)
    print()
    for cid, e in errors:
        print(f"  ERROR {cid}: {e}")
    print(f"done: {len(todo) - len(errors)} clips extracted, {len(errors)} errors, "
          f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
