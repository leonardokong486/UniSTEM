#!/usr/bin/env python3
"""U1 vacancy full-metric computation (post-hoc, CPU-only, stdlib-only).

Reads the U1 full-eval products (metrics.json, single dir or shard_* dirs)
emitted by u1_validate_standalone.py and recomputes the complete localization
metric set from the stored per-sample gt/pred coordinate lists. No model
re-inference, no numpy/PIL dependency.

Metrics (per "atomic-column localization" in the paper draft):
  * tolerance sweep: micro P/R/F1 at 1/2/3/5 px (paper main = 2 px; 5 px kept
    for continuity with the existing quick-eval).
  * per-image F1 mean (macro) at each tolerance.
  * predicted-vacancy count error (signed) and absolute error.
  * matched-pair distance mean / median / P90 at each tolerance.
  * recall-vs-distance curve (fine threshold grid).
  * inner-region (10 px border excluded) vs full-image: needs per-image W/H,
    read from PNG headers (24 bytes) when --manifest and --images_dir are
    given; otherwise inner-region is skipped.

Matching is a bit-exact port of u1_validate.greedy_match (greedy one-to-one:
pairs generated in row-major order then stably sorted by distance), so the
recomputed F1@5px must equal the stored per-sample tp/fp/fn aggregates.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path

TOLERANCES = [1.0, 2.0, 3.0, 5.0]
RECALL_GRID = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
               10.0, 12.0, 15.0, 20.0, 30.0, 50.0]
SHARD_RE = re.compile(r"^shard_\d+$")


def greedy_match(pred, gt, threshold):
    """Bit-exact port of u1_validate.greedy_match. Returns (tp, fp, fn, dists)."""
    if not gt and not pred:
        return 0, 0, 0, []
    if not gt:
        return 0, len(pred), 0, []
    if not pred:
        return 0, 0, len(gt), []

    pairs = []
    for i, (px, py) in enumerate(pred):
        for j, (gx, gy) in enumerate(gt):
            pairs.append((math.hypot(px - gx, py - gy), i, j))
    pairs.sort(key=lambda t: t[0])  # stable -> ties keep row-major order

    matched_pred = set()
    matched_gt = set()
    dists = []
    for d, i, j in pairs:
        if i in matched_pred or j in matched_gt:
            continue
        if d <= threshold:
            matched_pred.add(i)
            matched_gt.add(j)
            dists.append(d)

    tp = len(matched_pred)
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn, dists


def compute_prf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def percentile(sorted_vals, q):
    """q in [0,100]; linear interpolation (numpy.percentile default)."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return sorted_vals[0]
    rank = (q / 100.0) * (n - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def dist_stats(dists):
    if not dists:
        return {"mean": None, "median": None, "p90": None, "n": 0}
    s = sorted(dists)
    return {
        "mean": sum(s) / len(s),
        "median": percentile(s, 50),
        "p90": percentile(s, 90),
        "n": len(s),
    }


def score_samples(samples, tolerance):
    """Micro P/R/F1 + per-image F1 mean + match-distance stats at one tolerance."""
    tp = fp = fn = 0
    dists = []
    per_image_f1 = []
    for s in samples:
        gt = [tuple(p) for p in s.get("gt_coords_list", [])]
        pred = [tuple(p) for p in s.get("pred_coords_list", [])]
        t, f, n, d = greedy_match(pred, gt, tolerance)
        tp += t
        fp += f
        fn += n
        dists.extend(d)
        per_image_f1.append(compute_prf(t, f, n)["f1"])
    return {
        "threshold_px": tolerance,
        **compute_prf(tp, fp, fn),
        "per_image_f1_mean": (sum(per_image_f1) / len(per_image_f1)) if per_image_f1 else None,
        "match_distance": dist_stats(dists),
    }


def count_error(samples):
    errs = [int(s.get("pred_count") or 0) - int(s.get("gt_count") or 0) for s in samples]
    abs_errs = [abs(e) for e in errs]
    if not errs:
        return {"mean": None, "mean_abs": None, "n": 0}
    return {
        "mean": sum(errs) / len(errs),
        "mean_abs": sum(abs_errs) / len(abs_errs),
        "n": len(errs),
    }


def recall_curve(samples):
    rows = []
    for tau in RECALL_GRID:
        r = score_samples(samples, tau)
        rows.append({
            "threshold_px": tau,
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1"],
            "mean_match_distance": r["match_distance"]["mean"],
        })
    return rows


def png_size(path):
    with open(path, "rb") as f:
        data = f.read(24)
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = struct.unpack(">II", data[16:24])
    return w, h


def filter_inner(samples, image_lookup, images_dir, border):
    """Filter gt/pred points to the inner region (10px border excluded), per image."""
    out = []
    skipped = 0
    for s in samples:
        key = (str(s.get("batch")), str(s.get("file_source")), str(s.get("mode")))
        img = image_lookup.get(key)
        if not img:
            skipped += 1
            continue
        p = images_dir / img if images_dir else Path(img)
        if not p.is_file():
            skipped += 1
            continue
        wh = png_size(p)
        if wh is None:
            skipped += 1
            continue
        w, h = wh
        if w <= 2 * border or h <= 2 * border:
            gt, pred = [], []
        else:
            gt = [pt for pt in s.get("gt_coords_list", [])
                  if border <= pt[0] <= w - border and border <= pt[1] <= h - border]
            pred = [pt for pt in s.get("pred_coords_list", [])
                    if border <= pt[0] <= w - border and border <= pt[1] <= h - border]
        out.append({**s, "gt_coords_list": gt, "pred_coords_list": pred})
    return out, skipped


def discover(root):
    root = Path(root)
    if not root.is_dir():
        return []
    if (root / "metrics.json").is_file():
        return [root]
    shards = [d for d in root.iterdir() if d.is_dir() and SHARD_RE.match(d.name)]
    shards = [d for d in shards if (d / "metrics.json").is_file()]
    shards.sort(key=lambda d: int(d.name.split("_")[-1]))
    return shards


def load_samples(dirs):
    samples = []
    for d in dirs:
        mj = json.loads((d / "metrics.json").read_text())
        samples.extend(mj.get("per_sample", []))
    return samples


def validate_matching(samples):
    """Recompute per-sample tp/fp/fn at 5px and compare to stored values."""
    stored_tp = sum(int(s.get("tp") or 0) for s in samples)
    stored_fp = sum(int(s.get("fp") or 0) for s in samples)
    stored_fn = sum(int(s.get("fn") or 0) for s in samples)
    stored_f1 = compute_prf(stored_tp, stored_fp, stored_fn)["f1"]
    mismatch = 0
    for s in samples:
        gt = [tuple(p) for p in s.get("gt_coords_list", [])]
        pred = [tuple(p) for p in s.get("pred_coords_list", [])]
        t, f, n, _ = greedy_match(pred, gt, 5.0)
        exp = (int(s.get("tp") or 0), int(s.get("fp") or 0), int(s.get("fn") or 0))
        if (t, f, n) != exp:
            mismatch += 1
    return stored_f1, mismatch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="eval root: single metrics.json dir or shard_* dirs")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--model", default="", help="model label")
    ap.add_argument("--manifest", default=None, help="val_manifest.json (image->W/H; enables inner-region)")
    ap.add_argument("--images_dir", default=None, help="images dir (for inner-region)")
    ap.add_argument("--border", type=float, default=10.0, help="border px to exclude (inner region)")
    ap.add_argument("--max_samples", type=int, default=0, help="debug: process first N samples")
    args = ap.parse_args()

    dirs = discover(args.root)
    if not dirs:
        print(f"[u1_full_metrics] no metrics.json under {args.root}", file=sys.stderr)
        return 2

    samples = load_samples(dirs)
    if args.max_samples:
        samples = samples[: args.max_samples]
    if not samples:
        print("[u1_full_metrics] no per_sample entries", file=sys.stderr)
        return 2

    stored_f1, mismatch = validate_matching(samples)
    print(f"[u1_full_metrics] VALIDATION stored F1@5px={stored_f1:.6f} | "
          f"recomputed mismatch samples={mismatch}/{len(samples)} "
          f"{'-> OK (bit-exact)' if mismatch == 0 else '-> MISMATCH'}")

    tol_rows = [score_samples(samples, t) for t in TOLERANCES]
    ce = count_error(samples)
    rc = recall_curve(samples)

    inner = None
    if args.manifest and args.images_dir:
        man = json.loads(Path(args.manifest).read_text())
        lookup = {}
        for item in man:
            key = (str(item.get("batch")), str(item.get("file_source")), str(item.get("mode")))
            lookup[key] = item.get("image")
        inner_samples, skipped = filter_inner(samples, lookup, Path(args.images_dir), args.border)
        inner = {
            "border_px": args.border,
            "num_samples": len(inner_samples),
            "skipped_samples": skipped,
            "tolerance_sweep": [score_samples(inner_samples, t) for t in TOLERANCES],
        }
        print(f"[u1_full_metrics] inner-region: samples={len(inner_samples)} skipped={skipped}")
    else:
        print("[u1_full_metrics] WARN --manifest/--images_dir missing: inner-region skipped")

    by_mode = {}
    for mode in ("BF", "ABF", "ADF", "HAADF"):
        sub = [s for s in samples if s.get("mode") == mode]
        if sub:
            by_mode[mode] = {
                "num_samples": len(sub),
                "f1": {f"@{t:g}px": score_samples(sub, t)["f1"] for t in TOLERANCES},
            }

    per_sample_out = []
    for s in samples:
        gt = [tuple(p) for p in s.get("gt_coords_list", [])]
        pred = [tuple(p) for p in s.get("pred_coords_list", [])]
        row = {
            "file_source": s.get("file_source"),
            "mode": s.get("mode"),
            "batch": s.get("batch"),
            "gt_count": int(s.get("gt_count") or 0),
            "pred_count": int(s.get("pred_count") or 0),
            "count_error": int(s.get("pred_count") or 0) - int(s.get("gt_count") or 0),
        }
        for t in TOLERANCES:
            tp, fp, fn, _ = greedy_match(pred, gt, t)
            row[f"f1@{t:g}px"] = compute_prf(tp, fp, fn)["f1"]
        per_sample_out.append(row)

    result = {
        "model": args.model,
        "num_samples": len(samples),
        "num_shards": len(dirs),
        "matching_note": "greedy one-to-one (u1_validate.greedy_match bit-exact); micro P/R/F1 pooled across samples",
        "tolerance_sweep": tol_rows,
        "count_error": ce,
        "recall_vs_distance": rc,
        "inner_10px": inner,
        "by_mode": by_mode,
        "per_sample": per_sample_out,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"[u1_full_metrics] model={args.model} samples={len(samples)} shards={len(dirs)}")
    def _f4(v):
        return "  n/a" if v is None else f"{v:.4f}"

    def _f3(v):
        return " n/a" if v is None else f"{v:.3f}"

    for r in tol_rows:
        md = r["match_distance"]
        print(f"  tau={r['threshold_px']:g}px  P={_f4(r['precision'])} R={_f4(r['recall'])} "
              f"F1={_f4(r['f1'])}  per-img-F1={_f4(r['per_image_f1_mean'])}  "
              f"dist(mean/median/p90)={_f3(md['mean'])}/{_f3(md['median'])}/{_f3(md['p90'])}")
    print(f"  count_error mean={ce['mean']:.4f} mean_abs={ce['mean_abs']:.4f}")
    print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

