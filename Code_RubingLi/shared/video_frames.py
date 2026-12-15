"""Extract 5 fps candidate frames of whole videos, one zip per video."""
import argparse
import io
import json
import os
import time
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd




def candidate_frames(secs, fps: float, candidate_fps: int, n_frames: int | None = None) -> list[int]:
    """Candidate frame numbers for the given seconds, in temporal order. Frames at or past
    n_frames (the end of the video, possible only in its last second) are left out."""
    out = []
    for t in secs:
        for j in range(candidate_fps):
            f = int(np.floor((t + (j + 0.5) / candidate_fps) * fps + 1e-6))
            if n_frames is None or f < n_frames:
                out.append(f)
    return out


def zip_path(cache_dir: str, video_id: int) -> str:
    return os.path.join(cache_dir, "video_frames", f"v{int(video_id)}.zip")


class VideoFrames:
    """Read access to one video's candidate frames (RGB uint8 arrays)."""

    def __init__(self, cache_dir: str, video_id: int):
        self.path = zip_path(cache_dir, video_id)
        self.zip = zipfile.ZipFile(self.path)
        self.meta = json.loads(self.zip.read("meta.json"))
        self.frame_numbers = self.meta["frame_numbers"]
        self.secs = self.meta["secs"]
        self.candidate_fps = self.meta["candidate_fps"]

    def get(self, frame: int) -> np.ndarray:
        from PIL import Image
        with self.zip.open(f"{int(frame):06d}.jpg") as f:
            return np.asarray(Image.open(io.BytesIO(f.read())).convert("RGB"))

    def get_many(self, frames) -> list[np.ndarray]:
        return [self.get(f) for f in frames]

    def frames_of_seconds(self, secs) -> list[int]:
        """Candidate frame numbers of the given seconds (all candidate_fps per second)."""
        return candidate_frames(secs, self.meta["video_fps"], self.candidate_fps,
                                self.meta["n_frames"])

    def middle_frame(self, sec: int) -> int:
        """The 1 fps candidate of a second: the timeline's own frame."""
        return int((sec + 0.5) * self.meta["video_fps"])

    def close(self):
        self.zip.close()


def frame_cache_id(frame_numbers, meta: dict) -> str:
    """Same identity as run.read_frame_meta: which frames, at which size and quality."""
    import hashlib
    settings = [list(map(int, frame_numbers)), meta["cache_size"], meta["jpeg_quality"]]
    return hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:8]


def extract_video(job):
    """Decode one video once, front to back, and write its candidate frames to a zip."""
    import cv2
    from extract_frames import resize_longest
    video_path, out, secs, candidate_fps, cache_size, quality, video_id = job
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return video_id, f"cannot open {video_path}"
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = candidate_frames(secs, fps, candidate_fps, n_frames)
    if wanted != sorted(set(wanted)) or int((secs[-1] + 0.5) * fps) not in wanted:
        return video_id, f"bad candidate frames (last {wanted[-1]}, video has {n_frames})"
    tmp = f"{out}.{os.getpid()}.tmp"
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            cap.set(cv2.CAP_PROP_POS_FRAMES, wanted[0])
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != wanted[0]:
                raise RuntimeError(f"seek did not land on frame {wanted[0]}")
            pos, want = wanted[0], iter(wanted)
            target = next(want)
            while target is not None:
                if pos == target:
                    ok, img = cap.read()
                    if not ok:
                        raise RuntimeError(f"could not read frame {pos}")
                    img = resize_longest(img, cache_size)
                    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
                    z.writestr(f"{pos:06d}.jpg", buf.tobytes())
                    target = next(want, None)
                elif not cap.grab():
                    raise RuntimeError(f"could not grab frame {pos}")
                pos += 1
            meta = {"video_id": int(video_id), "video_fps": fps, "n_frames": n_frames,
                    "candidate_fps": candidate_fps,
                    "cache_size": cache_size, "jpeg_quality": quality,
                    "secs": list(map(int, secs)), "frame_numbers": wanted}
            z.writestr("meta.json", json.dumps(meta))
        os.replace(tmp, out)
    except Exception as e:  # noqa: BLE001 - report and keep going with other videos
        if os.path.exists(tmp):
            os.remove(tmp)
        return video_id, repr(e)
    finally:
        cap.release()
    return video_id, None


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--meta_dir", default="meta")
    p.add_argument("--cache_dir", default="cache")
    p.add_argument("--videos_dir", default="data/cataract-101/videos")
    p.add_argument("--candidate_fps", type=int, default=5)
    p.add_argument("--cache_size", type=int, default=448)
    p.add_argument("--jpeg_quality", type=int, default=90)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit_videos", type=int, default=None)
    args = p.parse_args()  # no configs/default.yaml: its clip defaults (model, k) do not apply

    tl = pd.read_csv(os.path.join(args.meta_dir, f"timeline_{args.split}.csv"))
    videos = pd.read_csv(os.path.join(args.meta_dir, "videos.csv")).set_index("video_id")
    os.makedirs(os.path.join(args.cache_dir, "video_frames"), exist_ok=True)
    jobs = []
    for v, g in tl.groupby("video_id"):
        out = zip_path(args.cache_dir, v)
        if os.path.exists(out):
            continue
        jobs.append((os.path.join(args.videos_dir, videos.loc[v, "video_file"]), out,
                     g.sec.tolist(), args.candidate_fps, args.cache_size, args.jpeg_quality, v))
    jobs = jobs[:args.limit_videos] if args.limit_videos else jobs
    print(f"{tl.video_id.nunique()} videos in {args.split}, {len(jobs)} to extract")
    t0, errors = time.time(), []
    with Pool(args.workers) as pool:
        for i, (v, err) in enumerate(pool.imap_unordered(extract_video, jobs), 1):
            if err:
                errors.append((v, err))
            print(f"\r  videos {i}/{len(jobs)}  ({time.time() - t0:.0f}s)", end="", flush=True)
    print()
    for v, err in errors:
        print(f"  ERROR video {v}: {err}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
