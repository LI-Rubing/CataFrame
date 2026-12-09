"""Print the layout of the dataset folder and the format of every CSV in it.

Run this first and check the output before trusting data_prep.py's parsing.

    python inspect_data.py --data_root data/cataract-101
"""
import argparse
import os
from collections import Counter

from common import parse_args, read_csv_auto, sniff_sep


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="data/cataract-101")
    p.add_argument("--n_rows", type=int, default=5)
    args = parse_args(p)

    exts = Counter()
    csvs = []
    for root, _, files in os.walk(args.data_root):
        for fn in files:
            exts[os.path.splitext(fn)[1].lower()] += 1
            if fn.lower().endswith(".csv"):
                csvs.append(os.path.join(root, fn))
    print(f"== {args.data_root}: file types {dict(exts)}")

    for path in sorted(csvs):
        sep = sniff_sep(path)
        df = read_csv_auto(path)
        print(f"\n== {path}")
        print(f"   delimiter={sep!r}  rows={len(df)}  columns={list(df.columns)}")
        print(df.head(args.n_rows).to_string(index=False))


if __name__ == "__main__":
    main()
