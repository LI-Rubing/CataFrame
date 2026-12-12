"""[8] Evaluate every results/{split}/*.jsonl and build results/summary.csv.

    python evaluate.py
Per result file (in results/{split}/eval/): per-phase P/R/F1 + prediction counts (CSV)
and a confusion-matrix PNG. Invalid outputs count as errors.
Files with class probabilities get three more predictions per clip: `prob` (most probable class)
and the same after two bias corrections, `cal_grey` and `cal_mean` (see probability_versions()).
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

from common import clips_path, parse_args
from label_sets import class_ids, class_names

INVALID = -1


def split_of(path) -> str:
    return os.path.basename(os.path.dirname(path))


def calibrate(probs, prior):
    """Divide by how likely each class is whatever the input (the model's bias) and
    renormalise (Zhao et al., ICML 2021). probs: (n_clips, n_classes)."""
    q = probs / np.maximum(prior, 1e-12)
    return q / q.sum(axis=1, keepdims=True)


def has_probs(df) -> bool:
    return "probs" in df and df["probs"].notna().all()


def to_array(column):
    return np.array(column.tolist(), dtype=float)


def setting(df):
    """Everything the model's bias may depend on; None if the file mixes settings.
    Not the selector: all selectors share one prior."""
    cols = ["label_set", "k", "clip_len_sec", "model", "quant", "prompt_version"]
    if (df[cols].nunique(dropna=False) > 1).any():
        return None
    return tuple(df.iloc[0][cols])


def is_full_val(df, meta_dir) -> bool:
    """Whether these results cover exactly the clips of the fixed val list."""
    first = df.iloc[0]
    path = clips_path(meta_dir, "val", first["clip_len_sec"], first["label_set"])
    return os.path.exists(path) and sorted(pd.read_csv(path).clip_id) == sorted(df["clip_id"])


def mean_priors(dfs, meta_dir):
    """{setting: mean probabilities of `uniform` on the full val list}, the cal_mean prior."""
    found = {}
    for path, df in dfs.items():
        if (split_of(path) == "val" and (df["selector"] == "uniform").all() and has_probs(df)
                and (df["list_tag"] == "").all()
                and setting(df) is not None and is_full_val(df, meta_dir)):
            found.setdefault(setting(df), []).append((path, df))
    for files in found.values():
        if len(files) > 1:
            print("WARNING: no cal_mean for these files, they have the same setting. Keep one:\n  "
                  + "\n  ".join(path for path, _ in files))
    return {key: to_array(files[0][1]["probs"]).mean(axis=0)
            for key, files in found.items() if len(files) == 1}


def probability_versions(df, mean_prior):
    """{kind: (n_clips, n_classes) probabilities}: prob, and calibrated cal_grey, cal_mean.

    cal_grey divides by the probabilities for grey images, cal_mean by the mean probabilities
    of `uniform` on val (mean_prior; None if not available).
    """
    probs = to_array(df["probs"])
    out = {"prob": probs}
    if "cf_probs" in df and df["cf_probs"].notna().all():
        out["cal_grey"] = calibrate(probs, to_array(df["cf_probs"]))
    if mean_prior is not None:
        out["cal_mean"] = calibrate(probs, mean_prior)
    return out


def load(path):
    """Load a result file. Records written before label sets existed use phase ids (all10)."""
    with open(path) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    df = pd.DataFrame(recs)
    if "label_set" not in df:
        df["label_set"] = "all10"
    df["label_set"] = df["label_set"].fillna("all10")
    if "list_tag" not in df:
        df["list_tag"] = ""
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


def per_class_table(y, pred, ids, names):
    p, r, f, sup = precision_recall_fscore_support(y, pred, labels=ids, zero_division=0)
    return pd.DataFrame({
        "class_id": ids, "class_name": [names[i] for i in ids],
        "support": sup, "n_predicted": [(pred == i).sum() for i in ids],
        "precision": p, "recall": r, "f1": f})


def evaluate_file(path, df, priors):
    """Returns (summary row, {kind: predictions}, (y, ids, names));
    kind: gen, and if available cal_grey, cal_mean. priors: see mean_priors()."""
    label_set = df["label_set"].iloc[0]
    assert (df["label_set"] == label_set).all(), f"mixed label sets in {path}"
    ids, names = class_ids(label_set), class_names(label_set)
    y, pred = df["y"].to_numpy(), df["pred"].to_numpy()
    counts = pd.Series(y).value_counts()
    first = df.iloc[0]
    row = {
        "split": split_of(path), "label_set": label_set,
        "list_tag": first["list_tag"],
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
    }
    preds = {"gen": pred}
    if has_probs(df):
        true = np.searchsorted(ids, y)
        for kind, p in probability_versions(df, priors.get(setting(df))).items():
            best = np.array(ids)[p.argmax(axis=1)]
            row[f"{kind}_accuracy"] = accuracy_score(y, best)
            row[f"{kind}_macro_f1"] = f1_score(y, best, labels=ids, average="macro",
                                               zero_division=0)
            # mean log-probability of the true class
            row[f"{kind}_mean_logp"] = np.log(np.maximum(p[np.arange(len(p)), true],
                                                         1e-12)).mean()
            if kind == "prob":  # should be ~1: the most probable option is the generated answer
                row["prob_agreement"] = float((best == pred).mean())
            else:
                preds[kind] = best
    row["file"] = os.path.relpath(path)
    return row, preds, (y, ids, names)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--meta_dir", default="meta")
    args = parse_args(p)

    files = sorted(glob.glob(os.path.join(args.results_dir, "*", "*.jsonl")))
    if not files:
        raise SystemExit(f"no result files in {args.results_dir}/*/")
    dfs = {path: load(path) for path in files}
    priors = mean_priors(dfs, args.meta_dir)
    rows = []
    for path, df in dfs.items():
        row, preds, (y, ids, names) = evaluate_file(path, df, priors)
        rows.append(row)
        stem = os.path.splitext(os.path.basename(path))[0]
        eval_dir = os.path.join(os.path.dirname(path), "eval")
        os.makedirs(eval_dir, exist_ok=True)
        tables = {kind: per_class_table(y, pred, ids, names) for kind, pred in preds.items()}
        for kind, pred in preds.items():
            tag = "" if kind == "gen" else f"_{kind}"
            tables[kind].to_csv(os.path.join(eval_dir, f"{stem}{tag}_per_phase.csv"),
                                index=False, float_format="%.3f")
            plot_confusion(y, pred, ids, names,
                           f"{row['split']}/{stem}{tag}  acc={accuracy_score(y, pred):.3f}",
                           os.path.join(eval_dir, f"{stem}{tag}_confusion.png"))
        print(f"\n== {row['file']}  (n={row['n_clips']})")
        print(f"   accuracy={row['accuracy']:.3f}  macro-F1={row['macro_f1']:.3f}  "
              f"invalid={row['invalid_rate']:.3f}  latency={row['mean_latency_sec']:.3f}s  "
              f"[random={row['random_acc']:.3f} majority={row['majority_acc']:.3f}]")
        print(tables["gen"].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        if "prob_agreement" in row:
            print(f"   probabilities: accuracy={row['prob_accuracy']:.3f}  "
                  f"same as generated={row['prob_agreement']:.3f}")
        for kind in [k for k in preds if k != "gen"]:
            print(f"   {kind}: accuracy={row[kind + '_accuracy']:.3f}  "
                  f"macro-F1={row[kind + '_macro_f1']:.3f}")
            print(tables[kind].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        if "cal_grey" in preds and "cal_mean" not in preds:
            print("   no cal_mean: it needs `uniform` results on the full val list for the same "
                  "K, model and prompt")

    summary = pd.DataFrame(rows).sort_values(["split", "label_set", "list_tag", "clip_len",
                                              "model", "selector", "k"])
    out = os.path.join(args.results_dir, "summary.csv")
    summary.to_csv(out, index=False, float_format="%.4f")
    cols = ["split", "label_set", "list_tag", "selector", "k", "clip_len", "model", "quant",
            "n_clips", "accuracy", "macro_f1", "invalid_rate", "mean_latency_sec", "random_acc",
            "majority_acc"]
    print("\n== summary")
    cols += [c for c in ("prob_agreement", "cal_grey_accuracy", "cal_grey_macro_f1",
                         "cal_mean_accuracy", "cal_mean_macro_f1") if c in summary]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if summary.groupby(["split", "label_set", "list_tag"]).n_clips.nunique().max() > 1:
        print("NOTE: result files cover different numbers of clips (--limit); "
              "compare rows only at equal n_clips.")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
