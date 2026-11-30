#!/usr/bin/env python3
"""U1 adaptive-neighborhood metrics (FFT lattice spacing -> per-image tolerance).

Replaces the fixed 5px criterion with an image-adaptive one:
  * per sample, estimate the lattice spacing d (px) from the dominant non-DC
    peak of the 2D FFT of the original STEM image;
  * the "neighborhood radius" R = k * d (k=0.5 = half-spacing / Voronoi cell,
    i.e. a predicted point closer to the vacancy than to any neighbour column);
  * a predicted point is a TP if within R of a GT vacancy (greedy one-to-one).

Reports column-level F1/P/R + per-image F1 mean + matched-distance stats at
k in {0.25, 0.35, 0.5}, plus the fixed 5px criterion for continuity, and a
recall-vs-k curve.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

K_VALUES = [0.25, 0.35, 0.5]
K_GRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]
SHARD_RE = __import__("re").compile(r"^shard_\d+$")


def sample_key(s):
    return (str(s.get("file_source")), str(s.get("mode")), str(s.get("batch")))


def load_all(root, sharded):
    samples = {}
    root = Path(root)
    if sharded:
        dirs = sorted([d for d in root.iterdir() if d.is_dir() and SHARD_RE.match(d.name)],
                      key=lambda d: int(d.name.split("_")[-1]))
        for d in dirs:
            mj = json.loads((d / "metrics.json").read_text())
            for s in mj["per_sample"]:
                samples[sample_key(s)] = s
    else:
        mj = json.loads((root / "metrics.json").read_text())
        for s in mj["per_sample"]:
            samples[sample_key(s)] = s
    return samples


def build_image_lookup(manifest_path):
    man = json.load(open(manifest_path))
    return {sample_key(item): item.get("image") for item in man}


def estimate_spacing(gray):
    """Lattice spacing d (px) from the dominant non-DC FFT peak."""
    f = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.abs(f)
    H, W = mag.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mask = r > 2.0
    magm = np.where(mask, mag, 0.0)
    if magm.max() <= 0:
        return None
    idx = int(np.argmax(magm))
    py, px = np.unravel_index(idx, mag.shape)
    ky = py - cy
    kx = px - cx
    fy = ky / H
    fx = kx / W
    f_mag = math.hypot(fy, fx)
    if f_mag < 1e-9:
        return None
    d = 1.0 / f_mag
    if d < 2.0 or d > 0.5 * min(H, W):
        return None
    return float(d)


def greedy_match(pred, gt, threshold):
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
    pairs.sort(key=lambda t: t[0])
    matched_pred, matched_gt, dists = set(), set(), []
    for dd, i, j in pairs:
        if i in matched_pred or j in matched_gt:
            continue
        if dd <= threshold:
            matched_pred.add(i)
            matched_gt.add(j)
            dists.append(dd)
    tp = len(matched_pred)
    return tp, len(pred) - tp, len(gt) - tp, dists


def compute_prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def percentile(vals, q):
    n = len(vals)
    if n == 0:
        return None
    if n == 1:
        return vals[0]
    rank = (q / 100.0) * (n - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return vals[lo]
    return vals[lo] * (1 - (rank - lo)) + vals[hi] * (rank - lo)


def dist_stats(dists):
    if not dists:
        return {"mean": None, "median": None, "p90": None, "n": 0}
    s = sorted(dists)
    return {"mean": sum(s) / len(s), "median": percentile(s, 50), "p90": percentile(s, 90), "n": len(s)}


def score_at(samples_d, k):
    """Micro P/R/F1 + per-image F1 + dist stats with per-sample tolerance R = k*d."""
    tp = fp = fn = 0
    dists = []
    per_image_f1 = []
    for s, d in samples_d:
        gt = [tuple(p) for p in s.get("gt_coords_list", [])]
        pred = [tuple(p) for p in s.get("pred_coords_list", [])]
        t, f, n, dd = greedy_match(pred, gt, k * d)
        tp += t
        fp += f
        fn += n
        dists.extend(dd)
        per_image_f1.append(compute_prf(t, f, n)["f1"])
    return {
        "k": k,
        **compute_prf(tp, fp, fn),
        "per_image_f1_mean": (sum(per_image_f1) / len(per_image_f1)) if per_image_f1 else None,
        "match_distance": dist_stats(dists),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sharded", action="store_true", help="teacher root has shard_* dirs")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="")
    args = ap.parse_args()

    samples = load_all(args.root, args.sharded)
    lookup = build_image_lookup(args.manifest)
    images_dir = Path(args.images_dir)

    samples_d = []
    skipped = 0
    d_list = []
    for k, s in samples.items():
        img = lookup.get(k)
        if not img:
            skipped += 1
            continue
        p = images_dir / img
        if not p.is_file():
            skipped += 1
            continue
        gray = np.array(Image.open(p).convert("L"), dtype=np.float64)
        d = estimate_spacing(gray)
        if d is None:
            skipped += 1
            continue
        d_list.append(d)
        samples_d.append((s, d))

    print(f"[b1_adaptive] model={args.model} samples={len(samples_d)} skipped={skipped}")
    if d_list:
        ds = sorted(d_list)
        print(f"  spacing d: mean={sum(ds)/len(ds):.2f} median={percentile(ds,50):.2f} "
              f"min={ds[0]:.2f} max={ds[-1]:.2f}")

    result = {
        "model": args.model,
        "num_samples": len(samples_d),
        "num_skipped": skipped,
        "note": "adaptive radius R = k * lattice_spacing_d (d via FFT dominant peak); k=0.5 = Voronoi half-spacing",
        "spacing_px": {
            "mean": (sum(d_list) / len(d_list)) if d_list else None,
            "median": percentile(sorted(d_list), 50) if d_list else None,
            "min": min(d_list) if d_list else None,
            "max": max(d_list) if d_list else None,
        },
        "adaptive": {f"k={k}": score_at(samples_d, k) for k in K_VALUES},
        "recall_vs_k": [score_at(samples_d, k) for k in K_GRID],
        "per_sample": [
            {
                "file_source": s.get("file_source"), "mode": s.get("mode"), "batch": s.get("batch"),
                "d_px": round(d, 3), "R_half_px": round(0.5 * d, 3),
            }
            for s, d in samples_d
        ],
    }
    # fix fixed_5px properly (threshold exactly 5px)
    tp = fp = fn = 0
    dists = []
    per_img = []
    for s, _ in samples_d:
        gt = [tuple(p) for p in s.get("gt_coords_list", [])]
        pred = [tuple(p) for p in s.get("pred_coords_list", [])]
        t, f, n, dd = greedy_match(pred, gt, 5.0)
        tp += t; fp += f; fn += n
        dists.extend(dd)
        per_img.append(compute_prf(t, f, n)["f1"])
    result["fixed_5px"] = {
        **compute_prf(tp, fp, fn),
        "per_image_f1_mean": (sum(per_img) / len(per_img)) if per_img else None,
        "match_distance": dist_stats(dists),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"  fixed_5px: P={result['fixed_5px']['precision']:.4f} R={result['fixed_5px']['recall']:.4f} F1={result['fixed_5px']['f1']:.4f}")
    for k in K_VALUES:
        r = result["adaptive"][f"k={k}"]
        print(f"  adaptive k={k} (R~{k:.2f}d): P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f} "
              f"perImgF1={r['per_image_f1_mean']:.4f}")
    print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

