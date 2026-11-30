#!/usr/bin/env python3
"""U3 dislocation bbox full-metric computation (post-hoc, CPU-only, stdlib-only).

Reads the U3 full-eval products (metrics.json, single dir) emitted by
u3_coord_validate_standalone.py and recomputes the complete bbox-detection
metric set from the stored per-sample gt/pred box lists. No model re-inference,
no numpy/PIL dependency.

Metrics (per the "atomic-column localization" detection framework and its
counting conventions in the paper draft, adapted from u1_full_metrics.py to
axis-aligned bboxes):

  * center-L2 tolerance sweep: micro P/R/F1 at 5/10/15/20/25/30/40/50 px
    (paper main = 20 px, matching the existing quick-eval).
  * per-image F1 mean (macro) at each center-L2 tolerance.
  * matched center-L2 distance mean / median / P90 at each tolerance.
  * recall-vs-center-distance curve (fine threshold grid).
  * IoU threshold sweep: micro P/R/F1 at 0.3/0.5/0.7 (0.5 = legacy metric).
  * per-image IoU-F1 mean + matched-IoU mean / median / P90 per threshold.
  * predicted-box count error (signed) and absolute error.
  * inner-region (10 px border excluded, box kept iff its center is inside) vs
    full-image: needs per-image W/H, read from PNG headers (24 bytes) when
    --manifest and --images_dir are given; otherwise inner-region is skipped.
  * by_mode (BF/ABF/ADF/HAADF) breakdown.

Matching is a bit-exact port of u3_extract_boxes.greedy_match_centers /
greedy_match_boxes: center-L2 pairs sorted ascending (nearest first), IoU pairs
sorted descending (highest first), both greedy one-to-one. The recomputed
tp/fp/fn at center-L2@20px and IoU@0.5 are compared against the stored values.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path

CENTER_TOLERANCES = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0]
CENTER_RECALL_GRID = [2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0,
                      40.0, 50.0, 75.0, 100.0, 150.0]
IOU_THRESHOLDS = [0.3, 0.5, 0.7]
MAIN_CENTER_PX = 20.0
MAIN_IOU = 0.5
SHARD_RE = re.compile(r"^shard_\d+$")


# ---------------------------------------------------------------------------
# bbox helpers (bit-exact port of u3_extract_boxes)
# ---------------------------------------------------------------------------

def dict_to_box(d):
    """Stored box dict {x1,y1,x2,y2} -> (x1, y1, x2, y2) tuple of ints."""
    return (int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"]))


def boxes_from_dicts(items):
    return [dict_to_box(d) for d in items]


def box_center(b):
    x1, y1, x2, y2 = b
    return (x1 + 0.5 * (x2 - x1), y1 + 0.5 * (y2 - y1))


def center_l2(a, b):
    ax, ay = box_center(a)
    bx, by = box_center(b)
    return float(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)


def box_iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def greedy_match_centers(pred, gt, dist_thresh):
    """Bit-exact port of u3_extract_boxes.greedy_match_centers."""
    if not gt and not pred:
        return 0, 0, 0, []
    if not gt:
        return 0, len(pred), 0, []
    if not pred:
        return 0, 0, len(gt), []

    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            d = center_l2(p, g)
            if d <= dist_thresh:
                pairs.append((d, i, j))
    pairs.sort()  # nearest first (ascending tuple)

    matched_pred = set()
    matched_gt = set()
    dists = []
    for d, i, j in pairs:
        if i in matched_pred or j in matched_gt:
            continue
        matched_pred.add(i)
        matched_gt.add(j)
        dists.append(d)

    tp = len(matched_pred)
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn, dists


def greedy_match_boxes(pred, gt, iou_thresh):
    """Bit-exact port of u3_extract_boxes.greedy_match_boxes."""
    if not gt and not pred:
        return 0, 0, 0, []
    if not gt:
        return 0, len(pred), 0, []
    if not pred:
        return 0, 0, len(gt), []

    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            iou = box_iou(p, g)
            if iou >= iou_thresh:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)  # highest IoU first

    matched_pred = set()
    matched_gt = set()
    ious = []
    for iou, i, j in pairs:
        if i in matched_pred or j in matched_gt:
            continue
        matched_pred.add(i)
        matched_gt.add(j)
        ious.append(iou)

    tp = len(matched_pred)
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn, ious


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


def dist_stats(vals):
    if not vals:
        return {"mean": None, "median": None, "p90": None, "n": 0}
    s = sorted(vals)
    return {
        "mean": sum(s) / len(s),
        "median": percentile(s, 50),
        "p90": percentile(s, 90),
        "n": len(s),
    }


# ---------------------------------------------------------------------------
# aggregate scorers
# ---------------------------------------------------------------------------

def _sample_boxes(s):
    gt = boxes_from_dicts(s.get("gt_boxes_list", []))
    pred = boxes_from_dicts(s.get("pred_boxes_list", []))
    return gt, pred


def score_center(samples, tolerance):
    tp = fp = fn = 0
    dists = []
    per_image_f1 = []
    for s in samples:
        gt, pred = _sample_boxes(s)
        t, f, n, d = greedy_match_centers(pred, gt, tolerance)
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


def score_iou(samples, threshold):
    tp = fp = fn = 0
    ious = []
    per_image_f1 = []
    for s in samples:
        gt, pred = _sample_boxes(s)
        t, f, n, m = greedy_match_boxes(pred, gt, threshold)
        tp += t
        fp += f
        fn += n
        ious.extend(m)
        per_image_f1.append(compute_prf(t, f, n)["f1"])
    return {
        "iou_threshold": threshold,
        **compute_prf(tp, fp, fn),
        "per_image_f1_mean": (sum(per_image_f1) / len(per_image_f1)) if per_image_f1 else None,
        "matched_iou": dist_stats(ious),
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


def center_recall_curve(samples):
    rows = []
    for tau in CENTER_RECALL_GRID:
        r = score_center(samples, tau)
        rows.append({
            "threshold_px": tau,
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1"],
            "mean_match_distance": r["match_distance"]["mean"],
        })
    return rows


# ---------------------------------------------------------------------------
# inner region (10 px border excluded; box kept iff center inside)
# ---------------------------------------------------------------------------

def png_size(path):
    with open(path, "rb") as f:
        data = f.read(24)
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = struct.unpack(">II", data[16:24])
    return w, h


def box_center_inner(b, w, h, border):
    cx, cy = box_center(b)
    return border <= cx <= w - border and border <= cy <= h - border


def filter_inner(samples, image_lookup, border):
    out = []
    skipped = 0
    for s in samples:
        key = (str(s.get("task_id")), str(s.get("mode")))
        img = image_lookup.get(key)
        if not img:
            skipped += 1
            continue
        p = Path(img)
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
            gt = [b for b in s.get("gt_boxes_list", []) if box_center_inner(dict_to_box(b), w, h, border)]
            pred = [b for b in s.get("pred_boxes_list", []) if box_center_inner(dict_to_box(b), w, h, border)]
        out.append({**s, "gt_boxes_list": gt, "pred_boxes_list": pred})
    return out, skipped


# ---------------------------------------------------------------------------
# discovery / load / validate
# ---------------------------------------------------------------------------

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
    """Recompute center-L2@20px tp/fp/fn and IoU@0.5 iou_tp/fp/fn vs stored."""
    stored_ctp = sum(int(s.get("tp") or 0) for s in samples)
    stored_cfp = sum(int(s.get("fp") or 0) for s in samples)
    stored_cfn = sum(int(s.get("fn") or 0) for s in samples)
    stored_cf1 = compute_prf(stored_ctp, stored_cfp, stored_cfn)["f1"]

    stored_itp = sum(int(s.get("iou_tp") or 0) for s in samples)
    stored_ifp = sum(int(s.get("iou_fp") or 0) for s in samples)
    stored_ifn = sum(int(s.get("iou_fn") or 0) for s in samples)
    stored_if1 = compute_prf(stored_itp, stored_ifp, stored_ifn)["f1"]

    cmismatch = imismatch = 0
    for s in samples:
        gt, pred = _sample_boxes(s)
        ct, cf, cn, _ = greedy_match_centers(pred, gt, MAIN_CENTER_PX)
        if (ct, cf, cn) != (int(s.get("tp") or 0), int(s.get("fp") or 0), int(s.get("fn") or 0)):
            cmismatch += 1
        it, iif, iin, _ = greedy_match_boxes(pred, gt, MAIN_IOU)
        if (it, iif, iin) != (int(s.get("iou_tp") or 0), int(s.get("iou_fp") or 0), int(s.get("iou_fn") or 0)):
            imismatch += 1
    return {
        "stored_center_f1@20px": stored_cf1,
        "center_mismatch_samples": cmismatch,
        "stored_iou_f1@0.5": stored_if1,
        "iou_mismatch_samples": imismatch,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="eval root: metrics.json dir (or shard_* dirs)")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--model", default="", help="model label")
    ap.add_argument("--manifest", default=None, help="val_manifest.json (image->W/H; enables inner-region)")
    ap.add_argument("--images_dir", default=None, help="images dir (fallback for inner-region)")
    ap.add_argument("--border", type=float, default=10.0, help="border px to exclude (inner region)")
    ap.add_argument("--max_samples", type=int, default=0, help="debug: process first N samples")
    args = ap.parse_args()

    dirs = discover(args.root)
    if not dirs:
        print(f"[u3_full_metrics] no metrics.json under {args.root}", file=sys.stderr)
        return 2

    samples = load_samples(dirs)
    if args.max_samples:
        samples = samples[: args.max_samples]
    if not samples:
        print("[u3_full_metrics] no per_sample entries", file=sys.stderr)
        return 2

    val = validate_matching(samples)
    ok = val["center_mismatch_samples"] == 0 and val["iou_mismatch_samples"] == 0
    print(f"[u3_full_metrics] VALIDATION center-L2@20px F1={val['stored_center_f1@20px']:.6f} "
          f"mismatch={val['center_mismatch_samples']}/{len(samples)} | "
          f"IoU@0.5 F1={val['stored_iou_f1@0.5']:.6f} "
          f"mismatch={val['iou_mismatch_samples']}/{len(samples)} "
          f"{'-> OK (bit-exact)' if ok else '-> MISMATCH'}")

    center_sweep = [score_center(samples, t) for t in CENTER_TOLERANCES]
    iou_sweep = [score_iou(samples, t) for t in IOU_THRESHOLDS]
    ce = count_error(samples)
    rcurve = center_recall_curve(samples)

    inner = None
    if args.manifest:
        man = json.loads(Path(args.manifest).read_text())
        lookup = {}
        images_dir = Path(args.images_dir) if args.images_dir else None
        for item in man:
            key = (str(item.get("task_id")), str(item.get("mode")))
            src = item.get("image_src")
            img = item.get("image")
            if src and Path(src).is_file():
                lookup[key] = src
            elif img and images_dir:
                lookup[key] = str(images_dir / img)
        inner_samples, skipped = filter_inner(samples, lookup, args.border)
        inner = {
            "border_px": args.border,
            "note": "box kept iff its center lies strictly inside the inner region",
            "num_samples": len(inner_samples),
            "skipped_samples": skipped,
            "center_l2_sweep": [score_center(inner_samples, t) for t in CENTER_TOLERANCES],
            "iou_sweep": [score_iou(inner_samples, t) for t in IOU_THRESHOLDS],
        }
        print(f"[u3_full_metrics] inner-region: samples={len(inner_samples)} skipped={skipped}")
    else:
        print("[u3_full_metrics] WARN --manifest missing: inner-region skipped")

    by_mode = {}
    for mode in ("BF", "ABF", "ADF", "HAADF"):
        sub = [s for s in samples if s.get("mode") == mode]
        if not sub:
            continue
        by_mode[mode] = {
            "num_samples": len(sub),
            "count_error": count_error(sub),
            "center_l2": {
                f"f1@{t:g}px": score_center(sub, t)["f1"] for t in CENTER_TOLERANCES
            },
            "center_per_image_f1": {
                f"@{t:g}px": score_center(sub, t)["per_image_f1_mean"] for t in CENTER_TOLERANCES
            },
            "iou": {
                f"f1@{t:g}": score_iou(sub, t)["f1"] for t in IOU_THRESHOLDS
            },
            "iou_per_image_f1": {
                f"@{t:g}": score_iou(sub, t)["per_image_f1_mean"] for t in IOU_THRESHOLDS
            },
        }

    per_sample_out = []
    for s in samples:
        gt, pred = _sample_boxes(s)
        row = {
            "task_id": s.get("task_id"),
            "mode": s.get("mode"),
            "gt_count": int(s.get("gt_count") or 0),
            "pred_count": int(s.get("pred_count") or 0),
            "count_error": int(s.get("pred_count") or 0) - int(s.get("gt_count") or 0),
        }
        ct, cf, cn, cd = greedy_match_centers(pred, gt, MAIN_CENTER_PX)
        row["center_f1@20px"] = compute_prf(ct, cf, cn)["f1"]
        if cd:
            row["mean_center_l2"] = sum(cd) / len(cd)
        it, iif, iin, mi = greedy_match_boxes(pred, gt, MAIN_IOU)
        row["iou_f1@0.5"] = compute_prf(it, iif, iin)["f1"]
        if mi:
            row["mean_matched_iou"] = sum(mi) / len(mi)
        per_sample_out.append(row)

    result = {
        "model": args.model,
        "num_samples": len(samples),
        "num_shards": len(dirs),
        "matching_note": (
            "greedy one-to-one; center-L2 pairs.sort ascending (nearest first), "
            "IoU pairs.sort(reverse) (highest first); bit-exact port of "
            "u3_extract_boxes.greedy_match_centers / greedy_match_boxes; "
            "micro P/R/F1 pooled across samples."
        ),
        "validation": val,
        "center_l2": {
            "thresholds_px": CENTER_TOLERANCES,
            "sweep": center_sweep,
            "recall_vs_distance": rcurve,
        },
        "iou": {
            "thresholds": IOU_THRESHOLDS,
            "sweep": iou_sweep,
        },
        "count_error": ce,
        "inner_10px": inner,
        "by_mode": by_mode,
        "per_sample": per_sample_out,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"[u3_full_metrics] model={args.model} samples={len(samples)} shards={len(dirs)}")
    try:
        for r in center_sweep:
            md = r["match_distance"]
            print(f"  center {r['threshold_px']:g}px  P={r['precision']:.4f} R={r['recall']:.4f} "
                  f"F1={r['f1']:.4f}  per-img-F1={r['per_image_f1_mean']:.4f}  "
                  f"dist(mean/median/p90)={md['mean']:.3f}/{md['median']:.3f}/{md['p90']:.3f}")
        for r in iou_sweep:
            mi = r["matched_iou"]
            print(f"  IoU {r['iou_threshold']:g}  P={r['precision']:.4f} R={r['recall']:.4f} "
                  f"F1={r['f1']:.4f}  per-img-F1={r['per_image_f1_mean']:.4f}  "
                  f"iou(mean/median/p90)={mi['mean']:.3f}/{mi['median']:.3f}/{mi['p90']:.3f}")
        print(f"  count_error mean={ce['mean']:.4f} mean_abs={ce['mean_abs']:.4f}")
    except (TypeError, ValueError):
        print("(metrics contain None values: zero predictions; JSON already saved)")
    print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
