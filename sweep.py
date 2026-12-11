"""Run several selectors and K values with the model loaded only once.

    python sweep.py --selectors uniform uniform_ends --ks 2 4 6 --text_only \\
        --split val --model Qwen/Qwen3-VL-8B-Instruct
All other arguments go to run.py. Every setting writes the same result file as run.py, finished
clips are skipped, and a setting that fails does not stop the others (only wrong arguments, such
as an unknown selector, stop the sweep before it starts). Exits with status 1 if any setting
failed. Then run evaluate.py.
"""
import argparse
import time
import traceback

from frame_selectors import SELECTORS, get_selector
from run import get_args, load_vlm, run


class SharedVLM:
    """Loads the model when the first setting needs it, then reuses it."""

    def __init__(self):
        self.vlm, self.tried = None, False

    def __call__(self, args):
        if not self.tried:
            self.tried = True
            self.vlm = load_vlm(args)
        if self.vlm is None:
            raise SystemExit("the model could not be loaded (see the first error)")
        return self.vlm


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selectors", nargs="+", default=list(SELECTORS),
                   help="default: all registered")
    p.add_argument("--ks", type=int, nargs="+", default=[2, 4, 6])
    p.add_argument("--text_only", action="store_true", help="also run the text-only control")
    args, rest = p.parse_known_args(argv)
    for a in rest:
        if a.split("=")[0] in ("--selector", "--k"):
            p.error(f"use --selectors / --ks instead of {a}")

    # check everything before loading the model
    for name in args.selectors:
        try:
            get_selector(name)
        except Exception as e:
            raise SystemExit(f"selector {name!r}: {e}")
    settings = []
    if args.text_only:
        run_args = get_args(rest)
        run_args.text_only = True
        settings.append(("text_only", run_args))
    for s in args.selectors:
        for k in args.ks:
            run_args = get_args(rest)
            run_args.text_only, run_args.selector, run_args.k = False, s, k
            settings.append((f"{s} k={k}", run_args))

    shared, failed, t0 = SharedVLM(), [], time.time()
    for i, (name, run_args) in enumerate(settings, 1):
        print(f"\n[{i}/{len(settings)}] {name}")
        try:
            run(run_args, shared)
        except SystemExit as e:
            failed.append((name, e))
            print(f"  FAILED: {e}")
        except Exception as e:
            failed.append((name, repr(e)))
            traceback.print_exc()
    print(f"\n{len(settings) - len(failed)} of {len(settings)} settings done "
          f"in {(time.time() - t0) / 60:.1f} min")
    for name, e in failed:
        print(f"FAILED {name}: {e}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
