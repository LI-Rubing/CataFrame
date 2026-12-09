"""[8] Evaluate every results/{split}/*.jsonl and build results/summary.csv.

    python evaluate.py
Per result file (in results/{split}/eval/): per-phase P/R/F1 + prediction counts (CSV)
and a confusion-matrix PNG. Invalid outputs count as errors.
Re-run after adding new result files: the summary table is rebuilt from all of them.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from common import parse_args
from label_sets import class_ids, class_names

INVALID = -1


def load(path):
    """Load a result file. Records written before label sets existed use phase ids (all10)."""
    with open(path) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    df = pd.DataFrame(recs)
    if "label_set" not in df:
        df["label_set"] = "all10"
    df["label_set"] = df["label_set"].fillna("all10")
    if "class_id" not in df:
        df["class_id"] = df["phase_id"]
    pred_col = "pred_class_id" if "pred_class_id" in df else "pred_phase_id"
    df["y"] = df["class_id"].astype(int)
    df["pred"] = df[pred_col].fillna(INVALID).astype(int)
    return df


def plot_confusion(y, pred, ids, names, title, out):
    labels = ids + [INVALID]
    cm = confusion_matrix(y, pred, labels=labels)[:len(ids)]  # rows: true classes only
    side = 3 + 0.55 * len(labels)
    fig, ax = plt.subplots(figsize=(side + 2, side))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"{p}" for p in ids] + ["inv."])
    ax.set_yticks(range(len(ids)))
    ax.set_yticklabels([f"{p}. {names[p]}" for p in ids], fontsize=8)
    vmax = cm.max() if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > vmax / 2 else "black")
    ax.set_xlabel("predicted phase")
    ax.set_ylabel("true phase")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def evaluate_file(path):
    df = load(path)
    label_set = df["label_set"].iloc[0]
    assert (df["label_set"] == label_set).all(), f"mixed label sets in {path}"
    ids, names = class_ids(label_set), class_names(label_set)
    y, pred = df["y"].to_numpy(), df["pred"].to_numpy()
    p, r, f, sup = precision_recall_fscore_support(y, pred, labels=ids, zero_division=0)
    per_phase = pd.DataFrame({
        "class_id": ids, "class_name": [names[i] for i in ids],
        "support": sup, "n_predicted": [(pred == i).sum() for i in ids],
        "precision": p, "recall": r, "f1": f})
    counts = pd.Series(y).value_counts()
    first = df.iloc[0]
    row = {
        "split": os.path.basename(os.path.dirname(path)), "label_set": label_set,
        "selector": first["selector"], "k": int(first["k"]),
        "clip_len": first["clip_len_sec"], "model": first["model"].split("/")[-1],
        "quant": first["quant"], "prompt_version": ",".join(sorted(df.prompt_version.unique())),
        "n_clips": len(df),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=ids, average="macro", zero_division=0),
        "invalid_rate": float((pred == INVALID).mean()),
        "mean_latency_sec": df["latency_sec"].mean(),
        "n_distinct_pred": int(len(set(pred) - {INVALID})),
        "most_pred_share": float(pd.Series(pred).value_counts(normalize=True).iloc[0]),
        # reference values on the same clips
        "random_acc": 1 / len(ids),
        "majority_acc": counts.iloc[0] / len(df),
        "file": os.path.relpath(path),
    }
    return row, per_phase, (y, pred, ids, names)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results_dir", default="results")
    args = parse_args(p)

    files = sorted(glob.glob(os.path.join(args.results_dir, "*", "*.jsonl")))
    if not files:
        raise SystemExit(f"no result files in {args.results_dir}/*/")
    rows = []
    for path in files:
        row, per_phase, (y, pred, ids, names) = evaluate_file(path)
        rows.append(row)
        stem = os.path.splitext(os.path.basename(path))[0]
        eval_dir = os.path.join(os.path.dirname(path), "eval")
        os.makedirs(eval_dir, exist_ok=True)
        per_phase.to_csv(os.path.join(eval_dir, stem + "_per_phase.csv"),
                         index=False, float_format="%.3f")
        plot_confusion(y, pred, ids, names, f"{row['split']}/{stem}  acc={row['accuracy']:.3f}",
                       os.path.join(eval_dir, stem + "_confusion.png"))
        print(f"\n== {row['file']}  (n={row['n_clips']})")
        print(f"   accuracy={row['accuracy']:.3f}  macro-F1={row['macro_f1']:.3f}  "
              f"invalid={row['invalid_rate']:.3f}  latency={row['mean_latency_sec']:.3f}s  "
              f"[random={row['random_acc']:.3f} majority={row['majority_acc']:.3f}]")
        print(per_phase.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    summary = pd.DataFrame(rows).sort_values(["split", "label_set", "clip_len", "model",
                                              "selector", "k"])
    out = os.path.join(args.results_dir, "summary.csv")
    summary.to_csv(out, index=False, float_format="%.4f")
    cols = ["split", "label_set", "selector", "k", "clip_len", "model", "quant", "n_clips", "accuracy",
            "macro_f1", "invalid_rate", "mean_latency_sec", "random_acc", "majority_acc"]
    print("\n== summary")
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if summary.groupby(["split", "label_set"]).n_clips.nunique().max() > 1:
        print("NOTE: result files cover different numbers of clips (--limit); "
              "compare rows only at equal n_clips.")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
