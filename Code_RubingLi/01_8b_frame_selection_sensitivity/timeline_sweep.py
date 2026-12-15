"""Run score_frames and run_window for several selectors with one model load."""
import argparse
import time
import traceback

import run_window
import score_frames
from frame_selectors import SELECTORS
from run import load_vlm

BUDGET_TO_WINDOW = {12: (10, 2), 6: (10, 1), 2: (30, 1)}


class SharedVLM:
    def __init__(self):
        self.vlm = None

    def __call__(self, args):
        if self.vlm is None:
            self.vlm = load_vlm(args)
        return self.vlm


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selectors", nargs="*", default=[])
    p.add_argument("--budgets", type=int, nargs="+", default=[2, 6, 12])
    p.add_argument("--dense", action="store_true", help="also run score_frames.py (B step 1)")
    args, rest = p.parse_known_args(argv)
    unknown = [s for s in args.selectors if s not in SELECTORS]
    bad = [b for b in args.budgets if b not in BUDGET_TO_WINDOW]
    if unknown or bad:
        raise SystemExit(f"unknown selectors {unknown} / budgets {bad}")

    jobs = []
    if args.dense:
        jobs.append(("B dense", lambda vlm: score_frames.run(score_frames.get_args(rest), vlm)))
    for s in args.selectors:
        for b in args.budgets:
            W, k = BUDGET_TO_WINDOW[b]
            a = run_window.get_args(rest + ["--selector", s, "--window_sec", str(W),
                                            "--k", str(k)])
            jobs.append((f"A {s} {b}/min (W={W}, K={k})",
                         lambda vlm, a=a: run_window.run(a, vlm)))
    shared, failed, t0 = SharedVLM(), [], time.time()
    for i, (name, job) in enumerate(jobs, 1):
        print(f"\n[{i}/{len(jobs)}] {name}", flush=True)
        try:
            job(shared)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            failed.append((name, repr(e)))
            traceback.print_exc()
    print(f"\n{len(jobs) - len(failed)} of {len(jobs)} done in {(time.time() - t0) / 60:.1f} min")
    for name, e in failed:
        print(f"FAILED {name}: {e}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
