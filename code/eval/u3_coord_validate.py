# Copyright 2025 — SEM MLLM U3 dislocation bbox coordinate validation.
"""Parse model bbox JSON (LT/RB) and score by box-center distance + IoU.

Generation format stays [{"x1","y1","x2","y2"}, ...].
Primary metric: greedy center-L2 matching (mean_center_l2_px, center F1 @ thresh).
Secondary: legacy IoU P/R/F1 for continuity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from u1_validate import VLMInferencer
from u3_extract_boxes import (
    Box,
    compute_prf,
    dicts_to_boxes,
    draw_boxes_overlay,
    greedy_match_boxes,
    greedy_match_centers,
    parse_boxes_json,
)


DEFAULT_CENTER_THRESH_PX = 20.0


def aggregate_stratified(
    samples: list[dict[str, Any]],
    *,
    group_key: str,
    center_threshold_px: float,
) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        groups.setdefault(str(s.get(group_key, "unknown")), []).append(s)

    out: dict[str, dict[str, float]] = {}
    for key, rows in sorted(groups.items()):
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        dists = [d for r in rows for d in r.get("matched_center_dists", [])]
        out[key] = {
            "num_samples": len(rows),
            "center_threshold_px": center_threshold_px,
            **compute_prf(tp, fp, fn),
            "mean_center_l2_px": float(np.mean(dists)) if dists else None,
        }
    return out


def sweep_center_thresholds(
    samples: list[dict[str, Any]],
    thresholds: list[float],
) -> list[dict[str, float]]:
    rows = []
    for tau in thresholds:
        tp = fp = fn = 0
        dists: list[float] = []
        for s in samples:
            gt = dicts_to_boxes(s.get("gt_boxes_list", []))
            pred = dicts_to_boxes(s.get("pred_boxes_list", []))
            t, f, n, matched = greedy_match_centers(pred, gt, tau)
            tp += t
            fp += f
            fn += n
            dists.extend(matched)
        rows.append(
            {
                "center_threshold_px": tau,
                **compute_prf(tp, fp, fn),
                "mean_center_l2_px": float(np.mean(dists)) if dists else None,
            }
        )
    return rows


def sweep_iou_thresholds(
    samples: list[dict[str, Any]],
    thresholds: list[float],
) -> list[dict[str, float]]:
    rows = []
    for tau in thresholds:
        tp = fp = fn = 0
        ious: list[float] = []
        for s in samples:
            gt = dicts_to_boxes(s.get("gt_boxes_list", []))
            pred = dicts_to_boxes(s.get("pred_boxes_list", []))
            t, f, n, matched = greedy_match_boxes(pred, gt, tau)
            tp += t
            fp += f
            fn += n
            ious.extend(matched)
        rows.append(
            {
                "iou_threshold": tau,
                **compute_prf(tp, fp, fn),
                "mean_matched_iou": float(np.mean(ious)) if ious else None,
            }
        )
    return rows


def parse_gt_boxes_json(text: str) -> list[Box]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return parse_boxes_json(text)
    if isinstance(data, list):
        return dicts_to_boxes([d for d in data if isinstance(d, dict)])
    return []


def draw_overlay(
    image_path: str,
    gt: list[Box],
    pred: list[Box],
    out_path: Path,
    title: str,
) -> None:
    img = Image.open(image_path).convert("RGB")
    overlay = draw_boxes_overlay(img, pred, gt)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(overlay)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def validate_manifest(
    inferencer: VLMInferencer,
    manifest: list[dict[str, Any]],
    output_dir: Path,
    *,
    center_threshold_px: float = DEFAULT_CENTER_THRESH_PX,
    iou_threshold: float = 0.5,
    max_samples: int | None = None,
    save_vis_max: int = 10,
    images_dir: Path | None = None,
    max_gen_length: int = 1024,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    entries = manifest[:max_samples] if max_samples else manifest
    per_sample = []
    total_tp = total_fp = total_fn = 0
    all_center_dists: list[float] = []
    iou_tp = iou_fp = iou_fn = 0
    all_ious: list[float] = []

    for idx, item in enumerate(entries):
        image_src = item.get("image_src")
        image_name = item["image"]
        if image_src and Path(image_src).is_file():
            img_path = image_src
        elif images_dir:
            img_path = str(images_dir / image_name)
        else:
            img_path = image_name

        prompt = item["prompt"]
        gt_boxes = parse_gt_boxes_json(item["gt_boxes"])
        raw_out = inferencer.predict_coords(
            Image.open(img_path),
            prompt,
            max_length=max_gen_length,
        )
        pred_boxes = parse_boxes_json(raw_out)

        # Primary: center distance matching
        tp, fp, fn, matched_dists = greedy_match_centers(
            pred_boxes, gt_boxes, center_threshold_px
        )
        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_center_dists.extend(matched_dists)

        # Secondary: IoU (legacy)
        i_tp, i_fp, i_fn, matched_ious = greedy_match_boxes(
            pred_boxes, gt_boxes, iou_threshold
        )
        iou_tp += i_tp
        iou_fp += i_fp
        iou_fn += i_fn
        all_ious.extend(matched_ious)

        prf = compute_prf(tp, fp, fn)
        iou_prf = compute_prf(i_tp, i_fp, i_fn)
        rec = {
            "task_id": item.get("task_id"),
            "mode": item.get("mode"),
            "gt_count": len(gt_boxes),
            "pred_count": len(pred_boxes),
            "gt_boxes_list": [
                {"x1": b.x, "y1": b.y, "x2": b.x + b.w, "y2": b.y + b.h} for b in gt_boxes
            ],
            "pred_boxes_list": [
                {"x1": b.x, "y1": b.y, "x2": b.x + b.w, "y2": b.y + b.h} for b in pred_boxes
            ],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "matched_center_dists": matched_dists,
            "mean_center_l2_px": float(np.mean(matched_dists)) if matched_dists else None,
            **prf,
            "iou_tp": i_tp,
            "iou_fp": i_fp,
            "iou_fn": i_fn,
            "iou_precision": iou_prf["precision"],
            "iou_recall": iou_prf["recall"],
            "iou_f1": iou_prf["f1"],
            "raw_output": raw_out[:3000],
        }
        per_sample.append(rec)

        if idx < save_vis_max:
            tid = item.get("task_id", "?")
            mode = item.get("mode", "?")
            mean_d = rec["mean_center_l2_px"]
            d_str = f"{mean_d:.1f}px" if mean_d is not None else "n/a"
            title = f"Task {tid} {mode} centerF1={prf['f1']:.2f} meanL2={d_str}"
            draw_overlay(
                img_path,
                gt_boxes,
                pred_boxes,
                vis_dir / f"{idx:03d}_Task_{int(tid):05d}_{mode}.png"
                if str(tid).isdigit()
                else vis_dir / f"{idx:03d}_{tid}_{mode}.png",
                title,
            )

    overall = compute_prf(total_tp, total_fp, total_fn)
    iou_overall = compute_prf(iou_tp, iou_fp, iou_fn)
    metrics = {
        "primary_metric": "center_l2",
        "center_threshold_px": center_threshold_px,
        "num_samples": len(entries),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        **overall,
        "mean_center_l2_px": float(np.mean(all_center_dists)) if all_center_dists else None,
        "median_center_l2_px": float(np.median(all_center_dists)) if all_center_dists else None,
        "by_mode": aggregate_stratified(
            per_sample, group_key="mode", center_threshold_px=center_threshold_px
        ),
        "center_thresh_sweep": sweep_center_thresholds(
            per_sample, [10.0, 20.0, 30.0, 50.0]
        ),
        # Legacy IoU (secondary)
        "iou_threshold": iou_threshold,
        "iou_precision": iou_overall["precision"],
        "iou_recall": iou_overall["recall"],
        "iou_f1": iou_overall["f1"],
        "mean_matched_iou": float(np.mean(all_ious)) if all_ious else None,
        "iou_sweep": sweep_iou_thresholds(per_sample, [0.3, 0.5, 0.7]),
        "per_sample": per_sample,
        "note": "Model still emits LT/RB corners; primary score is center-L2 matching.",
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics
