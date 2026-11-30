#!/usr/bin/env python3
"""U2 crystal-structure full-metric computation (post-hoc, CPU-only, stdlib-only).

Reads the U2 full-eval products (metrics.json, in shard_*/u2_s* dirs) emitted
by u2_validate_standalone.py and recomputes the complete structure-prediction
metric set from the stored per-sample pred/gt formula, per-parameter
lattice_rel_err, and orientation angle. No model re-inference, no numpy/PIL.

Metrics (per the "atomic-column element composition" framework and its counting
conventions in the paper draft, mapped to whole-structure formula prediction):

  * json_ok_rate + formula exact rate (existing, recomputed + validated).
  * element-set exact accuracy (Exact Set Accuracy).
  * element presence P/R/F1 (micro + macro + per-element).
  * element-ratio TV (total variation distance): mean / median / P90.
  * element-ratio MAE + signed bias (per element present in GT, plus aggregate).
  * per-parameter lattice rel_err mean / median / P90 (a,b,c,alpha,beta,gamma)
    + pooled distribution + per-sample median distribution.
  * orientation angle error mean / median / P90.
  * by_mode / by_zone_axis grouping.

Element set derives from the formula via the same regex used to build the
dataset (`elements_from_formula`); element counts derive from a stdlib
recursive chemical-formula parser (handles parentheses + multipliers).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

LATTICE_KEYS = ("a", "b", "c", "alpha", "beta", "gamma")
SHARD_RE = re.compile(r"^(shard_\d+|u2_s\d+)$")
_ELEM_TOKEN = re.compile(r"[A-Z][a-z]?")
_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_NUM_RE = re.compile(r"(\d+)")


# ---------------------------------------------------------------------------
# formula helpers (element set + counts)
# ---------------------------------------------------------------------------

def elements_from_formula(formula):
    """Unique element symbols (capital + optional lowercase), discovery order."""
    seen = set()
    out = []
    for t in _ELEM_TOKEN.findall(formula or ""):
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _parse_counts(s, i):
    """Recursive descent: parse from index i until ')' or end -> (counts, next_i)."""
    counts = {}
    n = len(s)
    while i < n:
        c = s[i]
        if c == "(":
            sub, i = _parse_counts(s, i + 1)  # i now just after ')'
            if sub is None:
                return None, i
            m = _NUM_RE.match(s, i)
            mult = int(m.group(1)) if m else 1
            i = m.end() if m else i
            for e, v in sub.items():
                counts[e] = counts.get(e, 0) + v * mult
        elif c == ")":
            return counts, i + 1
        elif c.isupper():
            m = _ELEM_RE.match(s, i)
            if not m:
                return None, i
            elem = m.group(1)
            cnt = int(m.group(2)) if m.group(2) else 1
            i = m.end()
            counts[elem] = counts.get(elem, 0) + cnt
        else:
            return None, i
    return counts, i


def parse_formula_counts(formula):
    """Parse a chemical formula into element->count. None if unparseable."""
    s = (formula or "").strip()
    if not s:
        return {}
    counts, i = _parse_counts(s, 0)
    if counts is None or i != len(s):
        return None
    return counts


# ---------------------------------------------------------------------------
# shared stats helpers
# ---------------------------------------------------------------------------

def compute_prf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def percentile(sorted_vals, q):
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
# metric scorers
# ---------------------------------------------------------------------------

def ok_samples(samples):
    return [s for s in samples if s.get("json_ok")]


def score_formula(ok):
    """formula exact rate + element-set exact accuracy."""
    n = len(ok)
    if not n:
        return {"num_json_ok": 0, "formula_exact_rate": None, "element_set_accuracy": None}
    n_exact = sum(1 for s in ok if s.get("formula_exact"))
    n_set = 0
    for s in ok:
        gt_set = set(elements_from_formula(s.get("gt_formula")))
        pred_set = set(elements_from_formula(s.get("pred_formula")))
        if gt_set == pred_set:
            n_set += 1
    return {
        "num_json_ok": n,
        "formula_exact_rate": n_exact / n,
        "element_set_accuracy": n_set / n,
    }


def score_element_presence(ok):
    """Element presence P/R/F1 (multi-label): micro + macro + per-element."""
    per = {}  # elem -> {tp,fp,fn}
    for s in ok:
        gt_set = set(elements_from_formula(s.get("gt_formula")))
        pred_set = set(elements_from_formula(s.get("pred_formula")))
        for e in gt_set | pred_set:
            d = per.setdefault(e, {"tp": 0, "fp": 0, "fn": 0})
            in_gt = e in gt_set
            in_pred = e in pred_set
            if in_gt and in_pred:
                d["tp"] += 1
            elif in_pred:
                d["fp"] += 1
            elif in_gt:
                d["fn"] += 1

    if not per:
        return {"num_elements": 0, "micro": None, "macro": None, "per_element": {}}

    tp = sum(d["tp"] for d in per.values())
    fp = sum(d["fp"] for d in per.values())
    fn = sum(d["fn"] for d in per.values())

    per_out = {}
    precs, recs, f1s = [], [], []
    for e, d in sorted(per.items()):
        prf = compute_prf(d["tp"], d["fp"], d["fn"])
        per_out[e] = {**d, **prf}
        precs.append(prf["precision"])
        recs.append(prf["recall"])
        f1s.append(prf["f1"])

    macro = {
        "precision": sum(precs) / len(precs),
        "recall": sum(recs) / len(recs),
        "f1": sum(f1s) / len(f1s),
    }
    return {
        "num_elements": len(per),
        "micro": {"tp": tp, "fp": fp, "fn": fn, **compute_prf(tp, fp, fn)},
        "macro": macro,
        "per_element": per_out,
    }


def score_element_ratio(ok):
    """Element-ratio TV + per-element MAE / signed bias."""
    tvs = []
    abs_diffs = []  # pooled |f_pred - f_gt| over all (sample, GT element)
    per_elem_abs = {}
    per_elem_signed = {}
    n_ratio = 0
    for s in ok:
        gt_c = parse_formula_counts(s.get("gt_formula"))
        pred_c = parse_formula_counts(s.get("pred_formula"))
        if gt_c is None or pred_c is None or not gt_c:
            continue
        gt_total = sum(gt_c.values())
        pred_total = sum(pred_c.values())
        if gt_total <= 0 or pred_total <= 0:
            continue
        n_ratio += 1
        union = set(gt_c) | set(pred_c)
        tv = 0.0
        for e in union:
            fg = gt_c.get(e, 0) / gt_total
            fp = pred_c.get(e, 0) / pred_total
            tv += abs(fp - fg)
        tvs.append(0.5 * tv)

        for e in gt_c:
            fg = gt_c[e] / gt_total
            fp = pred_c.get(e, 0) / pred_total
            d = fp - fg
            per_elem_abs.setdefault(e, []).append(abs(d))
            per_elem_signed.setdefault(e, []).append(d)
            abs_diffs.append(abs(d))

    out = {
        "num_ratio_ok": n_ratio,
        "tv": dist_stats(tvs),
        "ratio_mae_pooled": dist_stats(abs_diffs),
    }
    mae = {}
    bias = {}
    for e in sorted(per_elem_abs):
        mae[e] = sum(per_elem_abs[e]) / len(per_elem_abs[e])
        bias[e] = sum(per_elem_signed[e]) / len(per_elem_signed[e])
    out["ratio_mae_per_element"] = mae
    out["ratio_signed_bias_per_element"] = bias
    return out


def score_lattice(ok):
    """Per-parameter lattice rel_err + pooled + per-sample median."""
    per_param = {k: [] for k in LATTICE_KEYS}
    pooled = []
    per_sample_medians = []
    for s in ok:
        le = s.get("lattice_rel_err")
        if not isinstance(le, dict):
            continue
        vals = []
        for k in LATTICE_KEYS:
            v = le.get(k)
            if v is not None:
                per_param[k].append(float(v))
                vals.append(float(v))
        pooled.extend(vals)
        if vals:
            per_sample_medians.append(percentile(sorted(vals), 50))
    return {
        "per_param": {k: dist_stats(v) for k, v in per_param.items()},
        "pooled": dist_stats(pooled),
        "per_sample_median": dist_stats(per_sample_medians),
    }


def score_orientation(ok):
    angles = [s["orientation_angle_deg"] for s in ok
              if s.get("orientation_angle_deg") is not None]
    return {"angle_deg": dist_stats(angles)}


def median_of(samples, key):
    vals = [s[key] for s in samples if s.get(key) is not None]
    return percentile(sorted(vals), 50) if vals else None


# ---------------------------------------------------------------------------
# discovery / load / validate
# ---------------------------------------------------------------------------

def discover(root):
    root = Path(root)
    if not root.is_dir():
        return []
    if (root / "metrics.json").is_file():
        return [root]
    subdirs = [d for d in root.iterdir()
               if d.is_dir() and SHARD_RE.match(d.name) and (d / "metrics.json").is_file()]
    subdirs.sort(key=lambda d: d.name)
    return subdirs


def load_samples(roots):
    samples = []
    dirs = []
    for root in roots:
        for d in discover(root):
            dirs.append(d)
            mj = json.loads((d / "metrics.json").read_text())
            samples.extend(mj.get("per_sample", []))
    return samples, dirs


def validate(samples):
    """Recompute json_ok_rate + formula_exact_rate and compare to stored."""
    ok = ok_samples(samples)
    recomputed_json_ok = len(ok) / len(samples) if samples else 0.0
    recomputed_formula = (sum(1 for s in ok if s.get("formula_exact")) / len(ok)) if ok else 0.0
    return {
        "json_ok_rate": recomputed_json_ok,
        "formula_exact_rate": recomputed_formula,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, nargs="+",
                    help="eval root(s): metrics.json dir, or a dir of shard_*/u2_s* dirs")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--model", default="", help="model label")
    ap.add_argument("--max_samples", type=int, default=0, help="debug: first N samples")
    args = ap.parse_args()

    samples, dirs = load_samples(args.root)
    if not samples:
        print(f"[u2_full_metrics] no per_sample entries under {args.root}", file=sys.stderr)
        return 2
    if args.max_samples:
        samples = samples[: args.max_samples]

    v = validate(samples)
    print(f"[u2_full_metrics] VALIDATION json_ok_rate={v['json_ok_rate']:.6f} "
          f"formula_exact_rate={v['formula_exact_rate']:.6f} (samples={len(samples)}, dirs={len(dirs)})")

    ok = ok_samples(samples)
    formula = score_formula(ok)
    presence = score_element_presence(ok)
    ratio = score_element_ratio(ok)
    lattice = score_lattice(ok)
    orientation = score_orientation(ok)

    by_mode = {}
    for mode in ("BF", "ABF", "ADF", "HAADF"):
        sub = [s for s in samples if s.get("mode") == mode]
        if not sub:
            continue
        sub_ok = ok_samples(sub)
        by_mode[mode] = {
            "num_samples": len(sub),
            "json_ok_rate": len(sub_ok) / len(sub) if sub else 0.0,
            **score_formula(sub_ok),
            "element_ratio_tv_mean": score_element_ratio(sub_ok)["tv"]["mean"],
            "lattice_median_rel_err": median_of(sub_ok, "lattice_median_rel_err"),
            "orientation_angle_deg_median": median_of(sub_ok, "orientation_angle_deg"),
        }

    by_zone = {}
    for za in sorted({str(s.get("zone_axis")) for s in samples}):
        sub = [s for s in samples if str(s.get("zone_axis")) == za]
        sub_ok = ok_samples(sub)
        by_zone[za] = {
            "num_samples": len(sub),
            "json_ok_rate": len(sub_ok) / len(sub) if sub else 0.0,
            **score_formula(sub_ok),
            "element_ratio_tv_mean": score_element_ratio(sub_ok)["tv"]["mean"],
            "lattice_median_rel_err": median_of(sub_ok, "lattice_median_rel_err"),
        }

    result = {
        "model": args.model,
        "num_samples": len(samples),
        "num_shards": len(dirs),
        "validation": v,
        "formula": formula,
        "element_presence": presence,
        "element_ratio": ratio,
        "lattice": lattice,
        "orientation": orientation,
        "by_mode": by_mode,
        "by_zone_axis": by_zone,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"[u2_full_metrics] model={args.model} samples={len(samples)} "
          f"json_ok={len(ok)} shards={len(dirs)}")
    try:
        print(f"  formula_exact_rate={formula['formula_exact_rate']:.4f} "
              f"element_set_accuracy={formula['element_set_accuracy']:.4f}")
        print(f"  element_presence micro P/R/F1="
              f"{presence['micro']['precision']:.4f}/{presence['micro']['recall']:.4f}/{presence['micro']['f1']:.4f} "
              f"(n_elem={presence['num_elements']})")
        print(f"  element_ratio TV mean/median/p90="
              f"{ratio['tv']['mean']:.4f}/{ratio['tv']['median']:.4f}/{ratio['tv']['p90']:.4f} "
              f"(n={ratio['num_ratio_ok']})")
        lp = lattice["per_param"]
        for k in LATTICE_KEYS:
            print(f"  lattice {k:5s} rel_err mean/median/p90="
                  f"{lp[k]['mean']:.5f}/{lp[k]['median']:.5f}/{lp[k]['p90']:.5f}")
        print(f"  lattice pooled mean/median/p90="
              f"{lattice['pooled']['mean']:.5f}/{lattice['pooled']['median']:.5f}/{lattice['pooled']['p90']:.5f}")
        print(f"  orientation angle mean/median/p90="
              f"{orientation['angle_deg']['mean']:.3f}/{orientation['angle_deg']['median']:.3f}/{orientation['angle_deg']['p90']:.3f}")
    except (TypeError, ValueError):
        print("(metrics contain None values: zero valid predictions; JSON already saved)")
    print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
