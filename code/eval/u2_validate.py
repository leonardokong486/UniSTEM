# Copyright 2025 — SEM MLLM U2 crystal structure validation.
"""Parse model structure JSON and compute formula / lattice / orientation metrics."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from u1_validate import VLMInferencer
from u2_parse_orientation import orientation_angle_deg, parse_z_orientation

LATTICE_KEYS = ("a", "b", "c", "alpha", "beta", "gamma")
_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _parse_float_field(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            m = _FLOAT_RE.search(text)
            if m:
                try:
                    return float(m.group(0))
                except ValueError:
                    return None
    return None


def _parse_z_field(z: Any) -> list[int] | None:
    if isinstance(z, list):
        try:
            return [int(v) for v in z]
        except (TypeError, ValueError):
            return None
    if isinstance(z, str):
        try:
            return parse_z_orientation(z)
        except ValueError:
            parts = z.split()
            if len(parts) in (3, 4):
                try:
                    return [int(p) for p in parts]
                except ValueError:
                    pass
    return None


def parse_structure_json(text: str) -> dict[str, Any] | None:
    """Extract structure dict from model output (tolerates extra prose)."""
    text = text.strip()
    candidates: list[str] = []
    for m in re.finditer(r"\{[\s\S]*?\}", text):
        candidates.append(m.group(0))
    # Also try the outermost brace span (model may emit one large JSON object).
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    if not candidates:
        candidates = [text]

    for chunk in reversed(candidates):
        try:
            data = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or "formula" not in data:
            continue

        out: dict[str, Any] = {"formula": str(data["formula"]).strip()}
        for k in LATTICE_KEYS:
            if k not in data:
                break
            val = _parse_float_field(data[k])
            if val is None:
                break
            out[k] = val
        else:
            z_parsed = _parse_z_field(data.get("z_orientation"))
            if z_parsed is not None:
                out["z_orientation"] = z_parsed
                return out
    return None


def lattice_rel_errors(pred: dict, gt: dict) -> dict[str, float]:
    errs = {}
    for k in LATTICE_KEYS:
        g = float(gt[k])
        p = float(pred[k])
        denom = abs(g) if abs(g) > 1e-12 else 1.0
        errs[k] = abs(p - g) / denom
    return errs


def structure_score(parsed_pred: dict, gt: dict) -> dict[str, Any]:
    lattice_errs = lattice_rel_errors(parsed_pred, gt)
    gt_z = gt["z_orientation"]
    pred_z = parsed_pred["z_orientation"]
    angle = orientation_angle_deg(pred_z, gt_z)
    if angle is None and len(pred_z) != len(gt_z):
        angle = None
    return {
        "formula_exact": parsed_pred["formula"] == gt["formula"],
        "lattice_rel_err": lattice_errs,
        "lattice_median_rel_err": float(np.median(list(lattice_errs.values()))),
        "orientation_angle_deg": angle,
        "json_ok": True,
    }


def aggregate_stratified(
    samples: list[dict[str, Any]],
    *,
    group_key: str,
) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        key = str(s.get(group_key, "unknown"))
        groups.setdefault(key, []).append(s)

    out: dict[str, dict[str, float]] = {}
    for key, rows in sorted(groups.items()):
        ok_rows = [r for r in rows if r.get("json_ok")]
        out[key] = {
            "num_samples": len(rows),
            "json_ok_rate": len(ok_rows) / len(rows) if rows else 0.0,
            "formula_exact_rate": (
                sum(r["formula_exact"] for r in ok_rows) / len(ok_rows) if ok_rows else 0.0
            ),
            "lattice_median_rel_err": (
                float(np.median([r["lattice_median_rel_err"] for r in ok_rows]))
                if ok_rows
                else None
            ),
            "orientation_angle_deg_median": _median_angle(ok_rows),
        }
    return out


def _median_angle(rows: list[dict[str, Any]]) -> float | None:
    angles = [r["orientation_angle_deg"] for r in rows if r.get("orientation_angle_deg") is not None]
    return float(np.median(angles)) if angles else None


def validate_manifest(
    inferencer: VLMInferencer,
    manifest: list[dict[str, Any]],
    output_dir: Path,
    *,
    max_samples: int | None = None,
    images_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    entries = manifest[:max_samples] if max_samples else manifest
    per_sample = []

    for item in entries:
        image_src = item.get("image_src")
        image_name = item["image"]
        if image_src and Path(image_src).is_file():
            img_path = image_src
        elif images_dir:
            img_path = str(images_dir / image_name)
        else:
            img_path = image_name

        prompt = item["prompt"]
        gt = json.loads(item["gt_structure"])
        raw_out = inferencer.predict_coords(Image.open(img_path), prompt)
        parsed = parse_structure_json(raw_out)

        if parsed is None:
            rec = {
                "sample_id": item.get("sample_id"),
                "zone_axis": item.get("zone_axis"),
                "mode": item.get("mode"),
                "json_ok": False,
                "formula_exact": False,
                "lattice_median_rel_err": None,
                "orientation_angle_deg": None,
                "raw_output": raw_out[:2000],
            }
        else:
            scores = structure_score(parsed, gt)
            rec = {
                "sample_id": item.get("sample_id"),
                "zone_axis": item.get("zone_axis"),
                "mode": item.get("mode"),
                "pred_structure": parsed,
                "gt_formula": gt["formula"],
                "pred_formula": parsed["formula"],
                "raw_output": raw_out[:2000],
                **scores,
            }
        per_sample.append(rec)

    ok_rows = [r for r in per_sample if r.get("json_ok")]
    lattice_medians = [r["lattice_median_rel_err"] for r in ok_rows]
    angles = [r["orientation_angle_deg"] for r in ok_rows if r.get("orientation_angle_deg") is not None]

    metrics = {
        "num_samples": len(entries),
        "json_ok_rate": len(ok_rows) / len(entries) if entries else 0.0,
        "formula_exact_rate": (
            sum(r["formula_exact"] for r in ok_rows) / len(ok_rows) if ok_rows else 0.0
        ),
        "lattice_median_rel_err": float(np.median(lattice_medians)) if lattice_medians else None,
        "lattice_p90_rel_err": float(np.percentile(lattice_medians, 90)) if lattice_medians else None,
        "orientation_angle_deg_median": float(np.median(angles)) if angles else None,
        "orientation_angle_deg_p90": float(np.percentile(angles, 90)) if angles else None,
        "by_mode": aggregate_stratified(per_sample, group_key="mode"),
        "by_zone_axis": aggregate_stratified(per_sample, group_key="zone_axis"),
        "per_sample": per_sample,
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics
