#!/usr/bin/env python3
"""G1/U4 DPC field + scalar full-metric supplement.

Reads each shard's metrics.json (per-sample pred/gt scalars + pre-computed
SSIM/PSNR), loads the predicted DPCDir PNG and the GT DPCDir PNG, recovers the
DPC direction (HSV hue) and normalized magnitude (HSV value), and computes the
paper-draft "evaluation metrics" that the quick-eval does NOT cover.

DPCDir encoding (confirmed empirically on H cluster): the PNG is an HSV
"direction-magnitude" color wheel -- hue = direction angle (0-255 -> 0-360deg),
value/brightness = normalized magnitude (0-255 -> [0,1]), saturation = 255 for
signal pixels and 0 for black background. With scale coefficient a = DPC_Mmax,
raw DPCx/DPCy = a * (cos,sin)(hue) * value/255.

Field metrics (over GT-signal pixels):
  normalized DPCx/DPCy component MAE/RMSE/R2/Pearson; normalized magnitude;
  Vector MAE/RMSE; direction angle error (circular) mean/RMSE/median/P90 at
  5%/10%/20% GT-magnitude thresholds + <=10deg fraction; magnitude-weighted
  angle MAE/RMSE; Direction MSE/R2; raw (denormalized) counterparts.

Scalar metrics (from metrics.json pred_scalars/gt_scalars, both linear):
  sigma_p/sigma_n MAE/RMSE/R2/Pearson/Spearman in log10 and raw S/m; Delta;
  multiplicative factor F distribution; structure-level sigma + bootstrap CI;
  scale coefficient (DPC_Mmax) and derived scalars MAE/RMSE/R2.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

# Manifest paths are stored relative to the released data root; resolve them
# through the shared helper that ships next to the evaluation code.
try:
    from release_paths import resolve as _release_resolve
except ImportError:  # pragma: no cover - flat layout fallback
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
    from release_paths import resolve as _release_resolve

SIGMA_KEYS = ("sigma_p", "sigma_n")
SCALE_DERIVED = ("DPC_Mmax", "iDPC_Max", "dDPC_Cmax")
MODES = ("BF", "ABF", "ADF", "HAADF")
HUE_MAX = 255.0
DEG_PER_HUE = 360.0 / HUE_MAX


def reg_metrics(p, g):
    p = np.asarray(p, dtype=np.float64).ravel()
    g = np.asarray(g, dtype=np.float64).ravel()
    d = p - g
    mae = float(np.mean(np.abs(d)))
    rmse = float(np.sqrt(np.mean(d ** 2)))
    ss_res = float(np.sum(d ** 2))
    ss_tot = float(np.sum((g - g.mean()) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None
    pearson = None
    if p.std() > 1e-12 and g.std() > 1e-12:
        pearson = float(np.corrcoef(p, g)[0, 1])
    return {"mae": mae, "rmse": rmse, "r2": r2, "pearson": pearson}


def spearman(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or a.std() <= 1e-12 or b.std() <= 1e-12:
        return None
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def log10_safe(v):
    return float(math.log10(max(abs(float(v)), 1e-12)))


def circular_hue_diff(h1, h2):
    d = np.abs(np.asarray(h1, dtype=np.float64) - np.asarray(h2, dtype=np.float64))
    return np.minimum(d, HUE_MAX - d)


def summarize_values(vals):
    """mean/median/p90 over a list of numeric values (None-safe)."""
    xs = np.array([v for v in vals if v is not None], dtype=np.float64)
    if xs.size == 0:
        return {"mean": None, "median": None, "p90": None, "n_valid": 0}
    return {"mean": float(xs.mean()), "median": float(np.median(xs)),
            "p90": float(np.percentile(xs, 90)), "n_valid": int(xs.size)}


def mean_ci_bootstrap(values, n_boot=2000, seed=0, alpha=0.05):
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {"mean": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = rng.choice(a, size=a.size, replace=True).mean()
    return {"mean": float(a.mean()),
            "lo": float(np.percentile(means, 100 * alpha / 2)),
            "hi": float(np.percentile(means, 100 * (1 - alpha / 2)))}


class RunningStats:
    __slots__ = ("n", "sum_p", "sum_p2", "sum_g", "sum_g2", "sum_pg",
                 "sum_abs", "sum_sq")

    def __init__(self):
        self.n = 0.0
        self.sum_p = 0.0
        self.sum_p2 = 0.0
        self.sum_g = 0.0
        self.sum_g2 = 0.0
        self.sum_pg = 0.0
        self.sum_abs = 0.0
        self.sum_sq = 0.0

    def add(self, p, g):
        p = np.asarray(p, dtype=np.float64).ravel()
        g = np.asarray(g, dtype=np.float64).ravel()
        self.n += p.size
        self.sum_p += float(p.sum())
        self.sum_p2 += float((p * p).sum())
        self.sum_g += float(g.sum())
        self.sum_g2 += float((g * g).sum())
        self.sum_pg += float((p * g).sum())
        self.sum_abs += float(np.abs(p - g).sum())
        self.sum_sq += float(((p - g) ** 2).sum())

    def finalize(self):
        if self.n == 0:
            return {"mae": None, "rmse": None, "r2": None, "pearson": None}
        n = self.n
        mae = self.sum_abs / n
        rmse = math.sqrt(self.sum_sq / n)
        ss_tot = self.sum_g2 - self.sum_g * self.sum_g / n
        r2 = (1.0 - self.sum_sq / ss_tot) if ss_tot > 1e-12 else None
        var_p = self.sum_p2 - self.sum_p * self.sum_p / n
        var_g = self.sum_g2 - self.sum_g * self.sum_g / n
        pearson = None
        if var_p > 1e-12 and var_g > 1e-12:
            cov = self.sum_pg - self.sum_p * self.sum_g / n
            pearson = cov / math.sqrt(var_p * var_g)
        return {"mae": float(mae), "rmse": float(rmse),
                "r2": float(r2) if r2 is not None else None,
                "pearson": float(pearson) if pearson is not None else None}


def load_hsv(path):
    im = Image.open(path).convert("RGB")
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32)
    return hsv[..., 0], hsv[..., 1], hsv[..., 2]


def field_metrics(pred_path, gt_path, a_pred=None, a_gt=None):
    """Per-sample field metrics (flat dict) + pooled arrays."""
    pH, pS, pV = load_hsv(pred_path)
    gH, gS, gV = load_hsv(gt_path)
    if pH.shape != gH.shape:
        prgb = np.asarray(Image.open(pred_path).convert("RGB").resize(
            (gH.shape[1], gH.shape[0]), Image.BICUBIC))
        ph = np.asarray(Image.fromarray(prgb).convert("HSV"), dtype=np.float32)
        pH, pS, pV = ph[..., 0], ph[..., 1], ph[..., 2]

    eps = 1.0
    valid = gV > eps
    n = int(valid.sum())
    if n == 0:
        return None, None

    gm = gV[valid] / 255.0
    pm = pV[valid] / 255.0
    gt_ang = gH[valid] / HUE_MAX * 2.0 * np.pi
    pt_ang = pH[valid] / HUE_MAX * 2.0 * np.pi
    gx = gm * np.cos(gt_ang)
    gy = gm * np.sin(gt_ang)
    px = pm * np.cos(pt_ang)
    py = pm * np.sin(pt_ang)

    dh = circular_hue_diff(pH[valid], gH[valid])
    zero_pred = pV[valid] <= eps
    dh = dh.copy()
    dh[zero_pred] = HUE_MAX / 2.0
    angle = dh * DEG_PER_HUE

    m = {
        "n_valid_px": n,
        "dpcx_mae": reg_metrics(px, gx)["mae"],
        "dpcx_rmse": reg_metrics(px, gx)["rmse"],
        "dpcx_r2": reg_metrics(px, gx)["r2"],
        "dpcx_pearson": reg_metrics(px, gx)["pearson"],
        "dpcy_mae": reg_metrics(py, gy)["mae"],
        "dpcy_rmse": reg_metrics(py, gy)["rmse"],
        "dpcy_r2": reg_metrics(py, gy)["r2"],
        "dpcy_pearson": reg_metrics(py, gy)["pearson"],
        "mag_mae": reg_metrics(pm, gm)["mae"],
        "mag_rmse": reg_metrics(pm, gm)["rmse"],
        "mag_r2": reg_metrics(pm, gm)["r2"],
        "mag_pearson": reg_metrics(pm, gm)["pearson"],
        "vec_mae": float(np.mean(np.sqrt((px - gx) ** 2 + (py - gy) ** 2))),
        "vec_rmse": float(np.sqrt(np.mean((px - gx) ** 2 + (py - gy) ** 2))),
        "angle_mean": float(np.mean(angle)),
        "angle_rmse": float(np.sqrt(np.mean(angle ** 2))),
        "angle_median": float(np.median(angle)),
        "angle_p90": float(np.percentile(angle, 90)),
        "angle_leq10": float(np.mean(angle <= 10.0)),
        "wangle_mae": float(np.sum(gm * angle) / np.sum(gm)),
        "wangle_rmse": float(np.sqrt(np.sum(gm * angle ** 2) / np.sum(gm))),
    }

    gmax = float(gm.max())
    if gmax > 0:
        for t in ("5", "10", "20"):
            frac = float(t) / 100.0
            mask = gm >= frac * gmax
            if int(mask.sum()) > 0:
                a = angle[mask]
                m[f"angle_{t}pct_mean"] = float(np.mean(a))
                m[f"angle_{t}pct_rmse"] = float(np.sqrt(np.mean(a ** 2)))
                m[f"angle_{t}pct_median"] = float(np.median(a))
                m[f"angle_{t}pct_p90"] = float(np.percentile(a, 90))

    both = valid & (pV > eps)
    if int(both.sum()) > 1:
        ux = np.cos(gH[both] / HUE_MAX * 2 * np.pi)
        uy = np.sin(gH[both] / HUE_MAX * 2 * np.pi)
        upx = np.cos(pH[both] / HUE_MAX * 2 * np.pi)
        upy = np.sin(pH[both] / HUE_MAX * 2 * np.pi)
        du = (upx - ux) ** 2 + (upy - uy) ** 2
        m["dir_mse"] = float(np.mean(du))
        ss_res = float(np.sum(du))
        ss_tot = float(np.sum((ux - ux.mean()) ** 2 + (uy - uy.mean()) ** 2))
        m["dir_r2"] = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None
    else:
        m["dir_mse"] = None
        m["dir_r2"] = None

    # raw (denormalized) components
    if a_pred is not None and a_gt is not None:
        rx_p = a_pred * px
        rx_g = a_gt * gx
        ry_p = a_pred * py
        ry_g = a_gt * gy
        m["dpcx_raw_mae"] = reg_metrics(rx_p, rx_g)["mae"]
        m["dpcx_raw_rmse"] = reg_metrics(rx_p, rx_g)["rmse"]
        m["dpcx_raw_r2"] = reg_metrics(rx_p, rx_g)["r2"]
        m["dpcy_raw_mae"] = reg_metrics(ry_p, ry_g)["mae"]
        m["dpcy_raw_rmse"] = reg_metrics(ry_p, ry_g)["rmse"]
        m["dpcy_raw_r2"] = reg_metrics(ry_p, ry_g)["r2"]
        m["mag_raw_mae"] = reg_metrics(a_pred * pm, a_gt * gm)["mae"]
        m["mag_raw_rmse"] = reg_metrics(a_pred * pm, a_gt * gm)["rmse"]
        m["mag_raw_r2"] = reg_metrics(a_pred * pm, a_gt * gm)["r2"]
        m["vec_raw_mae"] = float(np.mean(np.sqrt((rx_p - rx_g) ** 2 + (ry_p - ry_g) ** 2)))
        m["vec_raw_rmse"] = float(np.sqrt(np.mean((rx_p - rx_g) ** 2 + (ry_p - ry_g) ** 2)))

    pool = {
        "px": px, "gx": gx, "py": py, "gy": gy, "pm": pm, "gm": gm,
        "vec": np.sqrt((px - gx) ** 2 + (py - gy) ** 2),
        "angle": angle,
    }
    if int(both.sum()) > 1:
        ux = np.cos(gH[both] / HUE_MAX * 2 * np.pi)
        uy = np.sin(gH[both] / HUE_MAX * 2 * np.pi)
        upx = np.cos(pH[both] / HUE_MAX * 2 * np.pi)
        upy = np.sin(pH[both] / HUE_MAX * 2 * np.pi)
        pool["dir_du"] = (upx - ux) ** 2 + (upy - uy) ** 2
        pool["ux"] = ux
        pool["uy"] = uy
    return m, pool


class FieldPool:
    def __init__(self):
        self.dpcx = RunningStats()
        self.dpcy = RunningStats()
        self.mag = RunningStats()
        self.vec = RunningStats()
        self.angle_hist = np.zeros(720, dtype=np.float64)
        self.angle_sum = 0.0
        self.angle_sum2 = 0.0
        self.angle_n = 0.0
        self.w_sum = 0.0
        self.wa_sum = 0.0
        self.wa_sum2 = 0.0
        self.dir_sum = 0.0
        self.dir_ux = 0.0
        self.dir_uy = 0.0
        self.dir_n = 0.0

    def add(self, pool):
        zero = np.zeros_like(pool["gm"])
        self.dpcx.add(pool["px"], pool["gx"])
        self.dpcy.add(pool["py"], pool["gy"])
        self.mag.add(pool["pm"], pool["gm"])
        self.vec.add(pool["vec"], zero)
        ang = pool["angle"]
        self.angle_sum += float(ang.sum())
        self.angle_sum2 += float((ang ** 2).sum())
        self.angle_n += ang.size
        w = pool["gm"]
        self.w_sum += float(w.sum())
        self.wa_sum += float((w * ang).sum())
        self.wa_sum2 += float((w * ang ** 2).sum())
        if "dir_du" in pool:
            self.dir_sum += float(pool["dir_du"].sum())
            self.dir_ux += float(pool["ux"].sum())
            self.dir_uy += float(pool["uy"].sum())
            self.dir_n += pool["dir_du"].size
        bins = np.clip(np.floor(ang / 0.25).astype(np.int64), 0, 719)
        np.add.at(self.angle_hist, bins, 1.0)

    def results(self):
        centers = (np.arange(720) + 0.5) * 0.25
        tot = float(self.angle_hist.sum())
        angle = {"mean": None, "rmse": None, "median": None, "p90": None,
                 "leq10deg": None, "n": 0}
        if self.angle_n > 0:
            angle = {
                "mean": self.angle_sum / self.angle_n,
                "rmse": math.sqrt(self.angle_sum2 / self.angle_n),
                "median": float(centers[np.searchsorted(np.cumsum(self.angle_hist), 0.5 * tot)]),
                "p90": float(centers[np.searchsorted(np.cumsum(self.angle_hist), 0.90 * tot)]),
                "leq10deg": float(self.angle_hist[:40].sum() / tot),
                "n": int(tot),
            }
        wangle = {"mae": None, "rmse": None}
        if self.w_sum > 0:
            wangle = {"mae": self.wa_sum / self.w_sum,
                      "rmse": math.sqrt(self.wa_sum2 / self.w_sum)}
        direction = {"mse": None, "r2": None}
        if self.dir_n > 0:
            ss_res = self.dir_sum
            ss_tot = self.dir_n - (self.dir_ux ** 2 + self.dir_uy ** 2) / self.dir_n
            direction = {"mse": self.dir_sum / self.dir_n,
                         "r2": (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None}
        return {
            "dpcx_norm": self.dpcx.finalize(),
            "dpcy_norm": self.dpcy.finalize(),
            "magnitude_norm": self.mag.finalize(),
            "vector": self.vec.finalize(),
            "angle": angle,
            "weighted_angle": wangle,
            "direction": direction,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--shard-pattern", default=r"shard_\d+")
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    manifest = json.loads(Path(args.manifest).read_text())
    dpc_dir_by_sid = {m["sample_id"]: _release_resolve(m["dpc_dir"]) for m in manifest}

    rex = re.compile(args.shard_pattern)
    shards = sorted([d for d in root.iterdir()
                     if d.is_dir() and rex.fullmatch(d.name)], key=lambda d: d.name)
    if not shards:
        print(f"[g1_u4_full_metrics] no shards under {root} matching {args.shard_pattern}",
              file=sys.stderr)
        return 2

    field_per = []
    scalar_per = []
    pool = FieldPool()
    processed = 0

    for sd in shards:
        mj = json.loads((sd / "metrics.json").read_text())
        for s in mj["samples"]:
            if args.max_samples and processed >= args.max_samples:
                break
            sid = s.get("sample_id")
            mode = s.get("mode")
            label = s.get("label")
            pred_scalars = s.get("pred_scalars")
            gt_scalars = s.get("gt_scalars")
            pred_path = sd / f"{label}_pred_dpc.png"
            gt_path = dpc_dir_by_sid.get(sid)
            if gt_path is None or not Path(gt_path).is_file() or not pred_path.exists():
                continue

            a_pred = a_gt = None
            if isinstance(pred_scalars, dict) and isinstance(gt_scalars, dict):
                a_pred = pred_scalars.get("DPC_Mmax")
                a_gt = gt_scalars.get("DPC_Mmax")

            fm, pk = field_metrics(pred_path, Path(gt_path), a_pred, a_gt)
            if fm is not None:
                fm = dict(fm)
                fm["mode"] = mode
                fm["sample_id"] = sid
                fm["dpc_ssim"] = s.get("dpc_ssim")
                fm["dpc_psnr"] = s.get("dpc_psnr")
                field_per.append(fm)
                pool.add(pk)

            if isinstance(pred_scalars, dict) and isinstance(gt_scalars, dict):
                sm = {"sample_id": sid, "mode": mode}
                for k in SIGMA_KEYS:
                    lp = log10_safe(pred_scalars[k])
                    lg = log10_safe(gt_scalars[k])
                    le = lp - lg
                    sm[f"{k}_log10_err"] = abs(le)
                    sm[f"{k}_raw_err"] = abs(float(pred_scalars[k]) - float(gt_scalars[k]))
                    sm[f"{k}_log10_pred"] = lp
                    sm[f"{k}_log10_gt"] = lg
                    sm[f"{k}_raw_pred"] = float(pred_scalars[k])
                    sm[f"{k}_raw_gt"] = float(gt_scalars[k])
                    sm[f"{k}_factor"] = 10.0 ** abs(le)
                sm["delta_pred"] = sm["sigma_p_log10_pred"] - sm["sigma_n_log10_pred"]
                sm["delta_gt"] = sm["sigma_p_log10_gt"] - sm["sigma_n_log10_gt"]
                sm["delta_err"] = abs(sm["delta_pred"] - sm["delta_gt"])
                for k in SCALE_DERIVED:
                    sm[f"{k}_err"] = abs(float(pred_scalars[k]) - float(gt_scalars[k]))
                    sm[f"{k}_pred"] = float(pred_scalars[k])
                    sm[f"{k}_gt"] = float(gt_scalars[k])
                scalar_per.append(sm)

            processed += 1
        if args.max_samples and processed >= args.max_samples:
            break

    # ---- field aggregation ----
    field_pooled = pool.results()
    field_agg_keys = ["dpc_ssim", "dpc_psnr",
                      "dpcx_mae", "dpcx_rmse", "dpcx_r2", "dpcx_pearson",
                      "dpcy_mae", "dpcy_rmse", "dpcy_r2", "dpcy_pearson",
                      "mag_mae", "mag_rmse", "mag_r2", "mag_pearson",
                      "vec_mae", "vec_rmse",
                      "angle_mean", "angle_rmse", "angle_median", "angle_p90",
                      "angle_leq10", "wangle_mae", "wangle_rmse",
                      "angle_5pct_mean", "angle_5pct_rmse",
                      "angle_10pct_mean", "angle_10pct_rmse",
                      "angle_10pct_median", "angle_10pct_p90",
                      "angle_20pct_mean", "angle_20pct_rmse",
                      "dir_mse", "dir_r2",
                      "dpcx_raw_mae", "dpcx_raw_rmse", "dpcx_raw_r2",
                      "dpcy_raw_mae", "dpcy_raw_rmse", "dpcy_raw_r2",
                      "mag_raw_mae", "mag_raw_rmse", "mag_raw_r2",
                      "vec_raw_mae", "vec_raw_rmse"]
    field_per_image = {k: summarize_values([f.get(k) for f in field_per])
                       for k in field_agg_keys}

    # ---- scalar aggregation ----
    def _sigma_agg():
        agg = {}
        for k in SIGMA_KEYS:
            le = [v[f"{k}_log10_err"] for v in scalar_per]
            lpred = [v[f"{k}_log10_pred"] for v in scalar_per]
            lgt = [v[f"{k}_log10_gt"] for v in scalar_per]
            rpred = [v[f"{k}_raw_pred"] for v in scalar_per]
            rgt = [v[f"{k}_raw_gt"] for v in scalar_per]
            fac = np.array([v[f"{k}_factor"] for v in scalar_per])
            agg[k] = {
                "log10": {
                    "mae": float(np.mean(le)),
                    "rmse": float(np.sqrt(np.mean(np.array(le) ** 2))),
                    "r2": reg_metrics(np.array(lpred), np.array(lgt))["r2"],
                    "pearson": reg_metrics(np.array(lpred), np.array(lgt))["pearson"],
                    "spearman": spearman(lpred, lgt),
                },
                "raw": reg_metrics(np.array(rpred), np.array(rgt)),
                "factor": {
                    "mean": float(fac.mean()),
                    "median": float(np.median(fac)),
                    "p90": float(np.percentile(fac, 90)),
                    "p95": float(np.percentile(fac, 95)),
                    "p99": float(np.percentile(fac, 99)),
                    "geometric_mean": 10.0 ** float(np.mean(le)),
                    "leq1_25": float(np.mean(fac <= 1.25)),
                    "leq1_5": float(np.mean(fac <= 1.5)),
                    "leq2": float(np.mean(fac <= 2.0)),
                    "leq5": float(np.mean(fac <= 5.0)),
                    "leq10": float(np.mean(fac <= 10.0)),
                },
            }
        de = [v["delta_err"] for v in scalar_per]
        dpred = [v["delta_pred"] for v in scalar_per]
        dgt = [v["delta_gt"] for v in scalar_per]
        agg["delta"] = {
            "mae": float(np.mean(de)),
            "rmse": float(np.sqrt(np.mean(np.array(de) ** 2))),
            "r2": reg_metrics(np.array(dpred), np.array(dgt))["r2"],
            "pearson": reg_metrics(np.array(dpred), np.array(dgt))["pearson"],
        }
        for k in SCALE_DERIVED:
            err = [v[f"{k}_err"] for v in scalar_per]
            p = [v[f"{k}_pred"] for v in scalar_per]
            g = [v[f"{k}_gt"] for v in scalar_per]
            agg[k] = reg_metrics(np.array(p), np.array(g))
        return agg

    def _structure_level():
        by_sid = defaultdict(list)
        for v in scalar_per:
            by_sid[v["sample_id"]].append(v)
        sp = []
        for sid, vs in by_sid.items():
            sp.append({
                "sigma_p_log10_pred": float(np.mean([v["sigma_p_log10_pred"] for v in vs])),
                "sigma_p_log10_gt": float(np.mean([v["sigma_p_log10_gt"] for v in vs])),
                "sigma_n_log10_pred": float(np.mean([v["sigma_n_log10_pred"] for v in vs])),
                "sigma_n_log10_gt": float(np.mean([v["sigma_n_log10_gt"] for v in vs])),
            })
        res = {}
        for k in SIGMA_KEYS:
            le = [abs(v[f"{k}_log10_pred"] - v[f"{k}_log10_gt"]) for v in sp]
            res[k] = {
                "n_struct": len(sp),
                "log10_mae": float(np.mean(le)),
                "log10_rmse": float(np.sqrt(np.mean(np.array(le) ** 2))),
                "log10_mae_boot_ci95": mean_ci_bootstrap(le),
            }
        return res

    def _by_mode():
        out = {}
        for mode in MODES:
            rows = [f for f in field_per if f["mode"] == mode]
            if not rows:
                continue
            out[mode] = {
                "n": len(rows),
                "angle_mean": summarize_values([f["angle_mean"] for f in rows]),
                "angle_10pct_mean": summarize_values([f.get("angle_10pct_mean") for f in rows]),
                "vec_mae": summarize_values([f["vec_mae"] for f in rows]),
                "mag_mae": summarize_values([f["mag_mae"] for f in rows]),
                "dpcx_mae": summarize_values([f["dpcx_mae"] for f in rows]),
                "dpcy_mae": summarize_values([f["dpcy_mae"] for f in rows]),
            }
        return out

    result = {
        "model": args.model,
        "num_samples": processed,
        "num_shards": len(shards),
        "num_field": len(field_per),
        "num_scalar": len(scalar_per),
        "encoding_note": (
            "DPCDir is HSV direction-magnitude: hue=direction (0-255->0-360deg), "
            "value=normalized magnitude (0-255->[0,1]); angle error is circular; "
            "zero-pred at GT-signal pixel counted as 180deg; raw = DPC_Mmax * normalized."
        ),
        "overall": {
            "field_pixel_merged": field_pooled,
            "field_per_image": field_per_image,
            "scalar": _sigma_agg(),
            "structure_level_sigma": _structure_level(),
            "by_mode_field": _by_mode(),
        },
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[g1_u4_full_metrics] model={args.model} samples={processed} "
          f"field={len(field_per)} scalar={len(scalar_per)} shards={len(shards)}")
    ap_ = field_pooled["angle"]
    print(f"  angle_mean={ap_['mean']:.2f} deg  median={ap_['median']:.2f}  "
          f"p90={ap_['p90']:.2f}  leq10deg={ap_['leq10deg']:.4f}  n={ap_['n']}")
    sc = result["overall"]["scalar"]
    for k in SIGMA_KEYS:
        print(f"  {k} log10 MAE={sc[k]['log10']['mae']:.4f} "
              f"RMSE={sc[k]['log10']['rmse']:.4f} R2={sc[k]['log10']['r2']} "
              f"Pearson={sc[k]['log10']['pearson']} Spearman={sc[k]['log10']['spearman']}")
    print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

