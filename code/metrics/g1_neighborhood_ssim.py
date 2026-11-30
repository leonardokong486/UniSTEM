#!/usr/bin/env python3
"""G1/U4 atomic-column-neighborhood SSIM (radius 3/5/7 px) + complement (background).

Atomic column centers are detected from the HAADF STEM image (bright peaks),
which is already aligned with the DPCDir field. For each (sample, mode) we
compute the pixel-wise SSIM map (11x11 Gaussian window, sigma=1.5, L=255)
between pred and GT DPCDir (grayscale), then average it over:
  * the union of radius-r disks around atomic columns  -> SSIM_center
  * the same disks eroded by 5 px (full window inside) -> SSIM_strict
  * the complement (background) region                  -> SSIM_comp

This implements the paper-draft "atomic-column neighborhood + complement" region
evaluation, where "complement" is the background region outside the columns.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.signal import convolve2d

RADII = (3, 5, 7)
MODES = ("BF", "ABF", "ADF", "HAADF")


def load_gray(p):
    return np.array(Image.open(p).convert("L")).astype(np.float64)


def find_atom_centers(haadf, thr=0.45, min_d=5):
    sm = ndimage.gaussian_filter(haadf, 1.0)
    mx = ndimage.maximum_filter(sm, size=2 * min_d + 1)
    lm = (sm == mx) & (sm > sm.max() * thr)
    return np.argwhere(lm)


def ssim_map(a, b, win=11, sigma=1.5, L=255.0):
    x = np.arange(win) - win // 2
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    W = np.outer(g, g)
    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2
    mu1 = convolve2d(a, W, mode="same", boundary="symm")
    mu2 = convolve2d(b, W, mode="same", boundary="symm")
    s1 = convolve2d(a * a, W, mode="same", boundary="symm") - mu1 ** 2
    s2 = convolve2d(b * b, W, mode="same", boundary="symm") - mu2 ** 2
    s12 = convolve2d(a * b, W, mode="same", boundary="symm") - mu1 * mu2
    return ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / (
        (mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))


def union_disk_mask(shape, centers, r):
    H, W = shape
    mask = np.zeros((H, W), dtype=bool)
    if len(centers) == 0:
        return mask
    yy, xx = np.mgrid[0:H, 0:W]
    for cy, cx in centers:
        mask |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
    return mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images-dir", required=True,
                    help="dir containing {sample_id}_HAADF.png STEM images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--shard-pattern", default=r"shard_\d+")
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    manifest = json.loads(Path(args.manifest).read_text())
    # sample_id -> GT DPCDir path (from manifest)
    dpc_by_sid = {m["sample_id"]: m["dpc_dir"] for m in manifest}
    images_dir = Path(args.images_dir)

    rex = re.compile(args.shard_pattern)
    shards = sorted([d for d in root.iterdir()
                     if d.is_dir() and rex.fullmatch(d.name)], key=lambda d: d.name)
    if not shards:
        print(f"[a1_nb_ssim] no shards under {root} matching {args.shard_pattern}",
              file=sys.stderr)
        return 2

    # cache: sample_id -> (centers, haadf_shape)
    center_cache: dict = {}

    per_sample = []
    processed = 0
    for sd in shards:
        mj = json.loads((sd / "metrics.json").read_text())
        for s in mj["samples"]:
            if args.max_samples and processed >= args.max_samples:
                break
            sid = s.get("sample_id")
            mode = s.get("mode")
            label = s.get("label")
            pred_path = sd / f"{label}_pred_dpc.png"
            gt_path = dpc_by_sid.get(sid)
            haadf_path = images_dir / f"{sid}_HAADF.png"
            if gt_path is None or not pred_path.exists() or not haadf_path.exists():
                continue

            if sid not in center_cache:
                haadf = load_gray(haadf_path)
                centers = find_atom_centers(haadf)
                center_cache[sid] = (centers, haadf.shape)
            centers, shape = center_cache[sid]

            pred = load_gray(pred_path)
            gt = load_gray(gt_path)
            if pred.shape != gt.shape:
                pred = np.array(Image.fromarray(pred.astype(np.uint8)).resize(
                    (gt.shape[1], gt.shape[0]), Image.BICUBIC)).astype(np.float64)
            smap = ssim_map(pred, gt)

            row = {"sample_id": sid, "mode": mode, "label": label,
                   "n_centers": int(len(centers)),
                   "full_ssim": float(smap.mean())}
            for r in RADII:
                mask = union_disk_mask(shape, centers, r)
                row[f"nb_ssim_center_r{r}"] = float(smap[mask].mean()) if mask.sum() else None
                strict = ndimage.binary_erosion(mask, iterations=5)
                row[f"nb_ssim_strict_r{r}"] = float(smap[strict].mean()) if strict.sum() else None
                comp = ~mask
                row[f"comp_ssim_r{r}"] = float(smap[comp].mean()) if comp.sum() else None
            per_sample.append(row)
            processed += 1
        if args.max_samples and processed >= args.max_samples:
            break

    def summ(vals):
        xs = np.array([v for v in vals if v is not None], dtype=np.float64)
        if xs.size == 0:
            return {"mean": None, "median": None, "p90": None, "n": 0}
        return {"mean": float(xs.mean()), "median": float(np.median(xs)),
                "p90": float(np.percentile(xs, 90)), "n": int(xs.size)}

    keys = ["n_centers", "full_ssim"]
    for r in RADII:
        keys += [f"nb_ssim_center_r{r}", f"nb_ssim_strict_r{r}", f"comp_ssim_r{r}"]

    overall = {k: summ([p.get(k) for p in per_sample]) for k in keys}

    by_mode = {}
    for mode in MODES:
        rows = [p for p in per_sample if p["mode"] == mode]
        if rows:
            by_mode[mode] = {k: summ([p.get(k) for p in rows]) for k in keys}

    result = {
        "model": args.model,
        "num_samples": processed,
        "num_shards": len(shards),
        "note": ("atomic column centers from HAADF peak detection (gaussian 1.0, "
                 "thr=0.45*max, min_d=5); SSIM 11x11 gaussian sigma=1.5 L=255 on "
                 "grayscale DPCDir; nb=neighborhood union, strict=eroded 5px, "
                 "comp=complement(background)."),
        "overall": overall,
        "by_mode": by_mode,
        "per_sample": per_sample,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[a1_nb_ssim] model={args.model} samples={processed}")
    def f(v):
        return "n/a" if v is None else f"{v:.4f}"
    for r in RADII:
        c = overall[f"nb_ssim_center_r{r}"]["mean"]
        s = overall[f"nb_ssim_strict_r{r}"]["mean"]
        co = overall[f"comp_ssim_r{r}"]["mean"]
        print(f"  r={r}px: center_ssim={f(c)} strict_ssim={f(s)} comp_ssim={f(co)}")
    print(f"  full_ssim={f(overall['full_ssim']['mean'])}  mean_n_centers={f(overall['n_centers']['mean'])}")
    print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

