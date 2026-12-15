"""Timeline tests with a fake model. --e2e runs two val videos end to end."""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_timeline import edit_score, f1_overlap, nearest_selected, segments  # noqa: E402
from frame_selectors.budget import (n_frames_for, oracle_score, place_by_density,  # noqa: E402
                                    budget_methods)
from run_window import windows_of  # noqa: E402


class FakeVLM:
    """Answers from the mean brightness of the first image; probabilities to match."""

    def option_token_ids(self, n):
        return list(range(n))

    def generate(self, batch, option_ids=None):
        outs, probs = [], []
        for images, _prompt in batch:
            m = np.asarray(images[0]).mean() / 255
            c = int(m * 4) % 4
            p = np.full(4, 0.1)
            p[c] = 0.7
            outs.append(str(c + 1))
            probs.append(p.tolist())
        return outs, probs, 0.0, len(batch)


def unit_checks():
    # windows
    assert windows_of(list(range(5, 28)), 10) == [(5, 15), (15, 25), (25, 28)]
    # nearest selected frame, ties to the earlier one
    secs = np.arange(10)
    assert nearest_selected(secs, np.array([2, 6])).tolist() == [2, 2, 2, 2, 2, 6, 6, 6, 6, 6]
    assert nearest_selected(secs, np.array([4])).tolist() == [4] * 10
    # density placement: uniform density = evenly spread; always n distinct sorted indices
    assert place_by_density(np.ones(10), 5) == [1, 3, 5, 7, 9]
    from frame_selectors.uniform import midpoint_indices
    for T, n in [(10, 5), (383, 13), (1049, 105), (500, 17), (7, 7), (9, 2)]:
        assert place_by_density(np.ones(T), n) == midpoint_indices(T, n), (T, n)
    rng = np.random.default_rng(0)
    for _ in range(200):
        T = int(rng.integers(5, 300))
        n = int(rng.integers(1, T + 1))
        p = rng.random(T) ** 8 + 1e-9
        idx = place_by_density(p, n)
        assert len(idx) == n and idx == sorted(set(idx)) and 0 <= idx[0] and idx[-1] < T
    # concentrated density puts frames near the peak
    p = np.full(100, 0.1 / 100)
    p[50] += 0.9
    idx = place_by_density(p, 10)
    assert sum(abs(i - 50) <= 5 for i in idx) >= 8, idx
    # oracle bump is highest at the boundary
    c = oracle_score([30], 60)
    assert abs(c.argmax() - 30) <= 1
    # budget arithmetic
    assert n_frames_for(6, 600) == 60 and n_frames_for(2, 10) == 1 and n_frames_for(60, 5) == 5
    # segment metrics
    assert segments([1, 1, 2, 2, 2, 1]) == [(1, 0, 2), (2, 2, 5), (1, 5, 6)]
    assert edit_score([1, 1, 2], [1, 1, 2]) == 100
    assert f1_overlap([1, 1, 2, 2], [1, 1, 2, 2], 0.5) == 100
    # one predicted segment of 1 (IoU 0.5 with the gt 1-segment): P = 1, R = 1/2 -> 66.7
    assert abs(f1_overlap([1, 1, 1, 1], [1, 1, 2, 2], 0.5) - 200 / 3) < 1e-9
    assert edit_score([1, 2, 1], [1, 1, 1]) < 100
    # budget methods: density methods on synthetic frames
    frames = [np.full((48, 64, 3), 40 if t < 30 else 200, np.uint8) for t in range(60)]
    m = budget_methods(["uniform", "motion_a0.75", "color_a0.75", "oracle_a0.75",
                        "sharpness_uniform", "hist_coverage"])
    for name, meth in m.items():
        idx = meth.allocate(frames, 6, {"query": ["a", "b", "c", "d"], "boundaries": [30]})
        assert len(idx) == 6 and idx == sorted(set(idx)), (name, idx)
    near = lambda name: sum(abs(i - 30) <= 6 for i in m[name].allocate(
        frames, 6, {"query": None, "boundaries": [30]}))
    assert near("motion_a0.75") > near("uniform"), "motion should crowd the cut at t=30"
    assert near("oracle_a0.75") > near("uniform")
    print("unit checks passed")


def e2e():
    import evaluate_timeline
    import run_budget
    import run_window
    import score_frames

    with tempfile.TemporaryDirectory() as tmp:
        common = ["--split", "val", "--limit_videos", "2", "--timeline_dir", tmp,
                  "--model", "fake/Fake-VLM", "--cache_dir", str(ROOT / "cache")]
        sel_cache = tempfile.mkdtemp(dir=tmp)
        for sel, W, k in [("uniform", 10, 2), ("uniform", 10, 1), ("uniform", 30, 1),
                          ("hist_coverage", 10, 2)]:
            a = run_window.get_args(common + ["--selector", sel, "--window_sec", str(W),
                                              "--k", str(k), "--batch_size", "4"])
            a.cache_dir = str(ROOT / "cache")
            run_window.run(a, get_vlm=lambda _a: FakeVLM())
            run_window.run(a, get_vlm=lambda _a: FakeVLM())  # resume: nothing left
        b = score_frames.get_args(common + ["--batch_size", "16"])
        score_frames.run(b, get_vlm=lambda _a: FakeVLM())
        run_budget.main(["--split", "val", "--limit_videos", "2", "--timeline_dir", tmp,
                         "--cache_dir", str(ROOT / "cache"),
                         "--methods", "uniform", "motion", "color", "oracle",
                         "sharpness_uniform", "hist_coverage"])
        sys.argv = ["evaluate_timeline.py", "--split", "val", "--timeline_dir", tmp,
                    "--model", "fake/Fake-VLM", "--plot_videos", "2"]
        evaluate_timeline.main()
        import pandas as pd
        s = pd.read_csv(Path(tmp) / "val" / "eval" / "summary.csv")
        assert (s.n_videos == 2).all(), s[["setting", "n_videos"]]
        # A uniform W=10 k=1 and B uniform N=6 both use 6 frames/min
        a6 = s[(s.scheme == "A") & (s.frames_per_min == 6)].n_images.iloc[0]
        b6 = s[(s.scheme == "B") & (s.method == "uniform") & (s.frames_per_min == 6)].n_images.iloc[0]
        assert abs(a6 - b6) / b6 < 0.1, (a6, b6)
        assert len(list((Path(tmp) / "val" / "eval" / "timelines").glob("*.png"))) == 2
        print(s[["scheme", "method", "frames_per_min", "acc_video_mean", "n_images"]].to_string())
    print("e2e passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--e2e", action="store_true")
    args = p.parse_args()
    unit_checks()
    if args.e2e:
        e2e()
