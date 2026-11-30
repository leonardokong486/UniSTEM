#!/usr/bin/env python3
"""A2 denoise full-product metric computation: PSNR / SSIM / MAE / RMSE / R2 / Pearson.

Reads each shard's metrics.json (sample metadata + pre-computed psnr/ssim), loads the
saved float prediction (``<label>_pred_float.npy``) and the GT clean PNG, computes the
4 continuous-intensity metrics, and writes an aggregated full_metrics.json containing
ALL six metrics (existing psnr/ssim + new mae/rmse/r2/pearson).

Metric domain for the 4 continuous metrics: grayscale intensity in [0,255] (mean over
RGB channels, matching the existing `_ssim_gray` convention). The float prediction is
resized to the GT clean size with bicubic interpolation (float, preserve range),
mirroring the existing PSNR path (``pred_rgb.resize(clean_rgb.size, Image.BICUBIC)``).
PSNR is the existing per-sample value (RGB uint8 [0,255]); SSIM the existing per-sample
value (grayscale, data_range=255).

Aggregations:
  * per_image  : mean / median / p90 of the per-sample metric values
  * pixel_merged: metric recomputed over all pixels pooled across samples
                  (mae/rmse/r2/pearson; psnr derived as 20*log10(255/rmse))
  * by_mode / by_snr / by_mode_snr: same two aggregations per subgroup
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SHARD_RE = re.compile(r"^(?:shard_\d+|g2_s\d+)$")

# per-image metrics carried through (4 pixel-derived + 2 pre-computed + noisy baseline)
PER_IMAGE_KEYS = ("mae", "rmse", "r2", "pearson", "psnr", "ssim", "psnr_noisy_baseline")


def to_gray(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return arr.mean(axis=-1)
    return arr


def resize_float_bicubic(arr: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Resize a (H,W) or (H,W,C) float array to (h,w[,C]) with bicubic, preserve range."""
    h, w = hw
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr.astype(np.float64)
    if arr.ndim == 2:
        im = Image.fromarray(arr.astype(np.float32))  # float32 -> Pillow "F" mode
        return np.array(im.resize((w, h), Image.BICUBIC), dtype=np.float64)
    chans = [resize_float_bicubic(arr[:, :, c], (h, w)) for c in range(arr.shape[-1])]
    return np.stack(chans, axis=-1)


def per_sample_metrics(pred_g: np.ndarray, gt_g: np.ndarray) -> dict[str, float | None]:
    p = pred_g.ravel()
    g = gt_g.ravel()
    diff = p - g
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((g - g.mean()) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None
    pstd, gstd = float(p.std()), float(g.std())
    if pstd > 1e-12 and gstd > 1e-12:
        pearson = float(np.corrcoef(p, g)[0, 1])
    else:
        pearson = None
    return {"mae": mae, "rmse": rmse, "r2": r2, "pearson": pearson}


class RunningStats:
    """Accumulate pixel-merged sums for MAE/RMSE/R2/Pearson."""
    __slots__ = ("n", "sum_pred", "sum_pred_sq", "sum_gt", "sum_gt_sq",
                 "sum_pred_gt", "sum_abs_diff", "sum_sq_diff")

    def __init__(self):
        self.n = 0.0
        self.sum_pred = 0.0
        self.sum_pred_sq = 0.0
        self.sum_gt = 0.0
        self.sum_gt_sq = 0.0
        self.sum_pred_gt = 0.0
        self.sum_abs_diff = 0.0
        self.sum_sq_diff = 0.0

    def add(self, pred_g: np.ndarray, gt_g: np.ndarray) -> None:
        p = pred_g.ravel()
        g = gt_g.ravel()
        self.n += p.size
        self.sum_pred += float(p.sum())
        self.sum_pred_sq += float((p * p).sum())
        self.sum_gt += float(g.sum())
        self.sum_gt_sq += float((g * g).sum())
        self.sum_pred_gt += float((p * g).sum())
        d = np.abs(p - g)
        self.sum_abs_diff += float(d.sum())
        self.sum_sq_diff += float((d * d).sum())

    def finalize(self) -> dict[str, float | None]:
        if self.n == 0:
            return {"mae": None, "rmse": None, "r2": None, "pearson": None, "psnr": None}
        n = self.n
        mae = self.sum_abs_diff / n
        rmse = np.sqrt(self.sum_sq_diff / n)
        ss_tot = self.sum_gt_sq - self.sum_gt * self.sum_gt / n
        r2 = (1.0 - self.sum_sq_diff / ss_tot) if ss_tot > 1e-12 else None
        var_p = self.sum_pred_sq - self.sum_pred * self.sum_pred / n
        var_g = self.sum_gt_sq - self.sum_gt * self.sum_gt / n
        if var_p > 1e-12 and var_g > 1e-12:
            cov = self.sum_pred_gt - self.sum_pred * self.sum_gt / n
            pearson = cov / np.sqrt(var_p * var_g)
        else:
            pearson = None
        return {
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2) if r2 is not None else None,
            "pearson": float(pearson) if pearson is not None else None,
            # global PSNR derived from the pooled RMSE (grayscale [0,255])
            "psnr": float(20.0 * np.log10(255.0 / rmse)) if rmse > 1e-12 else None,
        }


def _summarize_per_image(vals: list[dict[str, float | None]]) -> dict:
    out: dict = {}
    for key in PER_IMAGE_KEYS:
        xs = np.array([v.get(key) for v in vals if v.get(key) is not None], dtype=np.float64)
        if xs.size == 0:
            out[key] = {"mean": None, "median": None, "p90": None, "n_valid": 0}
        else:
            out[key] = {
                "mean": float(xs.mean()),
                "median": float(np.median(xs)),
                "p90": float(np.percentile(xs, 90)),
                "n_valid": int(xs.size),
            }
    return out


def discover_shards(root: Path) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        [d for d in root.iterdir() if d.is_dir() and SHARD_RE.fullmatch(d.name)],
        key=lambda d: d.name,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="full-eval root dir (contains shard_* / g2_s*)")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--model", default="", help="model label for the output JSON")
    ap.add_argument("--max_samples", type=int, default=0, help="if >0, process only first N samples (debug)")
    args = ap.parse_args()

    root = Path(args.root)
    shards = discover_shards(root)
    if not shards:
        print(f"[g2_full_metrics] no shard dirs found under {root}", file=sys.stderr)
        return 2

    per_sample_out: list[dict] = []
    group_vals: dict[tuple, list[dict[str, float | None]]] = {}
    group_stats: dict[tuple, RunningStats] = {}
    overall_vals: list[dict[str, float | None]] = []
    overall_stats = RunningStats()

    processed = 0
    for sd in shards:
        mj = json.loads((sd / "metrics.json").read_text())
        for s in mj["samples"]:
            if args.max_samples and processed >= args.max_samples:
                break
            label = s["label"]
            pf_path = sd / f"{label}_pred_float.npy"
            if not pf_path.exists():
                print(f"[g2_full_metrics] WARN missing {pf_path}", file=sys.stderr)
                continue
            pred_float = np.load(pf_path)
            clean = np.array(Image.open(s["clean"]).convert("RGB"))
            pred_g = to_gray(resize_float_bicubic(pred_float, clean.shape[:2]))
            gt_g = to_gray(clean)
            m = per_sample_metrics(pred_g, gt_g)
            # carry the pre-computed per-sample PSNR / SSIM from the shard metrics.json
            m["psnr"] = s.get("psnr")
            m["ssim"] = s.get("ssim")
            m["psnr_noisy_baseline"] = s.get("psnr_noisy_baseline")

            mode = str(s.get("mode", "?"))
            snr = str(s.get("snr", "?"))
            per_sample_out.append({
                "label": label, "mode": mode, "snr": snr,
                "mae": m["mae"], "rmse": m["rmse"], "r2": m["r2"], "pearson": m["pearson"],
                "psnr": m["psnr"], "ssim": m["ssim"], "psnr_noisy_baseline": m["psnr_noisy_baseline"],
            })
            overall_vals.append(m)
            overall_stats.add(pred_g, gt_g)
            for key in ((mode,), (snr,), (mode, snr)):
                group_vals.setdefault(key, []).append(m)
                group_stats.setdefault(key, RunningStats()).add(pred_g, gt_g)
            processed += 1
        if args.max_samples and processed >= args.max_samples:
            break

    def build_group(gkey: tuple, vals: list, stats: RunningStats) -> dict:
        return {
            "per_image": _summarize_per_image(vals),
            "pixel_merged": stats.finalize(),
        }

    result: dict = {
        "model": args.model,
        "num_samples": processed,
        "num_shards": len(shards),
        "metric_domain": ("mae/rmse/r2/pearson on grayscale [0,255] (pred_float bicubic-resized to clean); "
                          "psnr/ssim are the existing per-sample values from metrics.json"),
        "overall": build_group(("overall",), overall_vals, overall_stats),
        "by_mode": {k[0]: build_group(k, v, group_stats[k]) for k, v in sorted(group_vals.items()) if len(k) == 1 and k[0] in ("BF", "ABF", "ADF", "HAADF")},
        "by_snr": {k[0]: build_group(k, v, group_stats[k]) for k, v in sorted(group_vals.items()) if len(k) == 1 and k[0] in ("2", "5", "10", "20")},
        "by_mode_snr": {f"{k[0]}_snr{k[1]}": build_group(k, v, group_stats[k]) for k, v in sorted(group_vals.items()) if len(k) == 2},
        "per_sample": per_sample_out,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    ov = result["overall"]
    pi, pm = ov["per_image"], ov["pixel_merged"]
    print(f"[g2_full_metrics] model={args.model} samples={processed} shards={len(shards)}")
    print(f"  per_image   : PSNR={pi['psnr']['mean']:.3f} SSIM={pi['ssim']['mean']:.4f} "
          f"MAE={pi['mae']['mean']:.4f} RMSE={pi['rmse']['mean']:.4f} "
          f"R2={pi['r2']['mean']:.5f} Pearson={pi['pearson']['mean']:.5f}")
    print(f"  pixel_merged: PSNR={pm['psnr']:.3f} MAE={pm['mae']:.4f} RMSE={pm['rmse']:.4f} "
          f"R2={pm['r2']:.5f} Pearson={pm['pearson']:.5f}")
    print(f"  noisy baseline PSNR (mean)={pi['psnr_noisy_baseline']['mean']:.3f}")
    print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
