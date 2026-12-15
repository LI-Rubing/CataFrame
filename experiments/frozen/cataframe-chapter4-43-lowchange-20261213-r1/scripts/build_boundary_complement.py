#!/usr/bin/env python3
"""CPU-only audit of frozen global-CLS Top10% versus complementary 90%.

Input is the existing frozen private candidate/boundary manifest. No features,
videos, selectors, GT labels, or GPU state are recomputed/changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

EPS = 1e-9


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = args.out
    private = out / "private"
    outputs = out / "outputs"
    private.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)

    candidates: dict[int, list[dict]] = defaultdict(list)
    boundary_rows: dict[tuple[int, float], dict[float, dict]] = defaultdict(dict)
    seen = set()
    with args.input.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row["signal"] != "global":
                continue
            key = tuple(row.get(k, "") for k in ("kind", "video_id", "signal", "top_fraction", "radius_sec", "position", "time_sec"))
            if key in seen:
                raise RuntimeError(f"duplicate relevant manifest row: {key}")
            seen.add(key)
            vid = int(row["video_id"])
            if row["kind"] == "candidate":
                candidates[vid].append({
                    "video_id": vid,
                    "position": int(float(row["position"])),
                    "time_sec": float(row["time_sec"]),
                    "score": float(row["score"]),
                })
            elif row["kind"] == "boundary":
                # The frozen parent manifest contains both Top10 and Top20 diagnostics.
                # This audit consumes only its Top10 rows; Top20 is outside the partition.
                if row.get("top_fraction") == "0.1":
                    radius = float(row["radius_sec"])
                    bt = float(row["time_sec"])
                    boundary_rows[(vid, radius)][bt] = {
                        "video_id": vid,
                        "radius_sec": radius,
                        "boundary_time_sec": bt,
                        "opportunities": int(float(row["opportunities"])),
                    }
                elif row.get("top_fraction") == "0.2":
                    pass
                else:
                    raise RuntimeError(f"unexpected boundary fraction: {row}")
            else:
                raise RuntimeError(f"unexpected relevant manifest row: {row}")

    frozen = {"definition": {}, "videos": {}, "totals": {}}
    per_video = []
    boundary_counts = defaultdict(Counter)
    total_candidates = total_top = 0

    for vid in sorted(candidates):
        rows = sorted(candidates[vid], key=lambda r: r["position"])
        if len({r["position"] for r in rows}) != len(rows):
            raise RuntimeError(f"duplicate candidate positions in video {vid}")
        if any(not math.isfinite(r["score"]) for r in rows):
            raise RuntimeError(f"nonfinite score in video {vid}")
        n = len(rows)
        k = int(math.ceil(n * 0.10 - EPS))
        ranked = sorted(rows, key=lambda r: (-r["score"], r["position"]))
        top = ranked[:k]
        rest = ranked[k:]
        top_positions = {r["position"] for r in top}
        rest_positions = {r["position"] for r in rest}
        if len(top_positions) != k or top_positions & rest_positions:
            raise RuntimeError(f"partition failure in video {vid}")
        threshold = ranked[k - 1]["score"] if k else None
        tied = [r for r in ranked if threshold is not None and abs(r["score"] - threshold) <= 1e-15]
        tied_selected = sum(r["position"] in top_positions for r in tied)
        frozen["videos"][str(vid)] = {
            "n_candidates": n,
            "n_top": k,
            "n_rest": n - k,
            "top_fraction_exact": k / n if n else None,
            "threshold_score": threshold,
            "threshold_tie_count": len(tied),
            "threshold_tie_selected_by_position_ascending": tied_selected,
            "threshold_tie_excluded_by_position_ascending": len(tied) - tied_selected,
            "top_positions": sorted(top_positions),
            "rest_positions": sorted(rest_positions),
        }
        total_candidates += n
        total_top += k

        item = {
            "video_id": vid,
            "n_candidates": n,
            "n_top10": k,
            "n_rest90": n - k,
            "top10_exact_fraction": k / n if n else "",
            "threshold_score": threshold,
            "threshold_tie_count": len(tied),
        }
        for radius in (2.0, 5.0, 10.0):
            top_times = sorted(r["time_sec"] for r in top)
            rest_times = sorted(r["time_sec"] for r in rest)
            def touched(times: list[float], b: float) -> bool:
                return any(abs(t - b) <= radius + EPS for t in times)
            bts = sorted(boundary_rows.get((vid, radius), {}))
            if bts:
                coverage = [(
                    touched(top_times, b),
                    touched(rest_times, b),
                ) for b in bts]
                inter = sum(a and b for a, b in coverage)
                top_only = sum(a and not b for a, b in coverage)
                rest_only = sum(not a and b for a, b in coverage)
                neither = sum(not a and not b for a, b in coverage)
            else:
                inter = top_only = rest_only = neither = 0
            near = sum(any(abs(r["time_sec"] - b) <= radius + EPS for b in bts) for r in rest)
            internal = len(rest) - near
            item.update({
                f"boundaries_denominator_r{int(radius)}": len(bts),
                f"both_r{int(radius)}": inter,
                f"top10_only_r{int(radius)}": top_only,
                f"rest90_only_r{int(radius)}": rest_only,
                f"neither_r{int(radius)}": neither,
                f"rest90_boundary_opportunities_r{int(radius)}": near,
                f"rest90_internal_opportunities_r{int(radius)}": internal,
                f"rest90_boundary_share_r{int(radius)}": near / (n - k) if n > k else "",
            })
            boundary_counts[int(radius)].update({
                "both": inter,
                "top10_only": top_only,
                "rest90_only": rest_only,
                "neither": neither,
                "denominator": len(bts),
            })
        per_video.append(item)

    if total_candidates != 4549:
        raise RuntimeError(f"expected 4549 frozen strict 1-second candidates, got {total_candidates}")
    if not (0 < total_top / total_candidates <= 0.101):
        raise RuntimeError(f"unexpected global Top10 count: {total_top}/{total_candidates}")

    frozen["definition"] = {
        "source": "existing frozen private/change_candidates_and_boundaries.csv",
        "cohort_limit": "val10",
        "candidate": "strict adjacent cache frames whose timestamps differ by exactly 1 second (atol=1e-6)",
        "global_change": "1 - cosine(CLS_i, CLS_j)",
        "top10_rule": "per video: ceil(0.10*n_video); sort by score descending, then candidate position ascending; take first k",
        "rest90_rule": "exact set complement of Top10 within each video",
        "boundary": "all contiguous original-phase transitions with unequal original phase IDs; no endpoints and no rel4 merges",
        "boundary_touch": "candidate midpoint distance to boundary <= radius; inclusive",
        "input_sha256": sha256(args.input),
    }
    frozen["totals"] = {
        "n_candidates": total_candidates,
        "n_top10": total_top,
        "n_rest90": total_candidates - total_top,
        "top10_exact_fraction": total_top / total_candidates,
        "by_radius": {str(r): dict(boundary_counts[r]) for r in (2, 5, 10)},
    }
    dump_json(private / "TOP10_REST90_FREEZE.json", frozen)

    fields = list(per_video[0].keys())
    for row in per_video[1:]:
        for key in row:
            if key not in fields:
                fields.append(key)
    with (outputs / "boundary_complement_by_video.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader(); wr.writerows(per_video)

    summary = []
    for radius in (2, 5, 10):
        c = boundary_counts[radius]
        summary.append({
            "radius_sec": radius,
            "boundaries_denominator": c["denominator"],
            "both": c["both"],
            "top10_only": c["top10_only"],
            "rest90_only": c["rest90_only"],
            "neither": c["neither"],
            "rest90_boundary_opportunities": sum(r[f"rest90_boundary_opportunities_r{radius}"] for r in per_video),
            "rest90_internal_opportunities": sum(r[f"rest90_internal_opportunities_r{radius}"] for r in per_video),
            "rest90_total_opportunities": total_candidates - total_top,
        })
    with (outputs / "boundary_complement_summary.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
        wr.writeheader(); wr.writerows(summary)

    lines = [
        "# Chapter 4.3 complementary boundary coverage",
        "",
        "CPU-only, val10. The partition is frozen before any visual review.",
        f"- Strict 1-second candidates: **{total_candidates}**",
        f"- Global-CLS Top10%: **{total_top}** ({total_top / total_candidates:.4%})",
        f"- Complementary rest90: **{total_candidates-total_top}** ({(total_candidates-total_top) / total_candidates:.4%})",
        "- Selection: per video `ceil(0.10*n)`; score descending, then candidate position ascending; rest is the exact complement.",
        "",
        "| radius | boundaries | both | Top10 only | rest90 only | neither | rest90 near boundary | rest90 internal |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append("| ±{radius_sec}s | {boundaries_denominator} | {both} | {top10_only} | {rest90_only} | {neither} | {rest90_boundary_opportunities} | {rest90_internal_opportunities} |".format(**row))
    lines += [
        "",
        "`near boundary` is the union of candidate midpoints within the stated radius of any original phase transition. `internal` is the complement inside rest90.",
        "Counts are descriptive for the fixed val10 cohort; repeated 5- and 10-second reach windows overlap and are not independent tests.",
        "",
        "Artifacts: `boundary_complement_by_video.csv`, public frozen summary, and hash-recorded private partition.",
    ]
    (outputs / "BOUNDARY_COMPLEMENT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(frozen["totals"], indent=2))
    print(f"WROTE {outputs/'BOUNDARY_COMPLEMENT.md'}")


if __name__ == "__main__":
    main()
