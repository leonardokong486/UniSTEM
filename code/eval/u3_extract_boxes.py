#!/usr/bin/env python3
"""Extract dislocation detection bounding boxes from U3 annotation images.

U3 ``pure`` images overlay red (255,0,0) box outlines on the raw STEM micrograph.
This module detects those strokes and returns axis-aligned boxes for IoU-based eval.

When ``raw`` is available (eval manifest), a raw-vs-pure diff mask is combined with
red-channel detection for robustness on thin horizontal box strips (ADF/BF).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Box:
    """Axis-aligned bounding box: top-left (x, y) plus width and height."""

    x: int
    y: int
    w: int
    h: int

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.w, self.y + self.h


def load_rgb(path: Path | str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def box_iou(a: Box, b: Box) -> float:
    ax0, ay0, ax1, ay1 = a.as_xyxy()
    bx0, by0, bx1, by1 = b.as_xyxy()
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = a.w * a.h
    area_b = b.w * b.h
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _red_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r >= 200) & (g <= 80) & (b <= 80)


def _diff_mask(raw: np.ndarray, pure: np.ndarray, diff_thresh: int = 15) -> np.ndarray:
    if raw.shape != pure.shape:
        return np.zeros(pure.shape[:2], dtype=bool)
    diff = np.abs(pure.astype(np.int16) - raw.astype(np.int16)).sum(axis=-1)
    return diff > diff_thresh


def _components_to_boxes(
    mask: np.ndarray,
    *,
    min_red_pixels: int = 80,
    min_box_area: int = 200,
    max_box_area_frac: float = 0.45,
    max_outline_fill: float = 0.12,
) -> list[Box]:
    from scipy.ndimage import label  # type: ignore[import]

    labeled, num = label(mask.astype(np.uint8))
    h, w = mask.shape[:2]
    max_area = h * w * max_box_area_frac
    boxes: list[Box] = []
    for comp_id in range(1, num + 1):
        comp = labeled == comp_id
        pixel_count = int(comp.sum())
        if pixel_count < min_red_pixels:
            continue
        ys, xs = np.where(comp)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        area = bw * bh
        if area < min_box_area:
            continue
        fill = pixel_count / area
        if area > max_area and fill > max_outline_fill:
            continue
        boxes.append(Box(x0, y0, bw, bh))
    return boxes


def _merge_overlapping_boxes(
    boxes: list[Box],
    *,
    iou_thresh: float = 0.5,
) -> list[Box]:
    if len(boxes) <= 1:
        return boxes
    merged = True
    current = boxes[:]
    while merged:
        merged = False
        used = [False] * len(current)
        out: list[Box] = []
        for i, a in enumerate(current):
            if used[i]:
                continue
            group = [a]
            used[i] = True
            for j in range(i + 1, len(current)):
                if used[j]:
                    continue
                if box_iou(a, current[j]) >= iou_thresh:
                    group.append(current[j])
                    used[j] = True
                    merged = True
            xs = [b.x for b in group]
            ys = [b.y for b in group]
            x1s = [b.x + b.w for b in group]
            y1s = [b.y + b.h for b in group]
            out.append(Box(min(xs), min(ys), max(x1s) - min(xs), max(y1s) - min(ys)))
        current = out
    return current


def extract_boxes(
    pure_img: np.ndarray,
    raw_img: np.ndarray | None = None,
    *,
    close_kernel: int = 7,
    min_red_pixels: int = 80,
    min_box_area: int = 200,
    max_box_area_frac: float = 0.45,
    diff_thresh: int = 15,
) -> list[Box]:
    """Extract bounding boxes from a U3 annotated (pure) image."""
    from scipy.ndimage import binary_closing  # type: ignore[import]

    mask = _red_mask(pure_img)
    if raw_img is not None:
        mask = mask | _diff_mask(raw_img, pure_img, diff_thresh=diff_thresh)

    if close_kernel > 1:
        structure = np.ones((close_kernel, close_kernel), dtype=bool)
        mask = binary_closing(mask, structure=structure)

    boxes = _components_to_boxes(
        mask,
        min_red_pixels=min_red_pixels,
        min_box_area=min_box_area,
        max_box_area_frac=max_box_area_frac,
    )
    return _merge_overlapping_boxes(boxes)


def extract_boxes_from_path(
    pure_path: Path | str,
    raw_path: Path | str | None = None,
    **kwargs,
) -> list[Box]:
    pure = load_rgb(pure_path)
    raw = load_rgb(raw_path) if raw_path is not None else None
    return extract_boxes(pure, raw, **kwargs)


def boxes_to_dicts(boxes: Iterable[Box]) -> list[dict]:
    return [asdict(b) for b in boxes]


def boxes_to_xyxy_dicts(boxes: Iterable[Box]) -> list[dict]:
    """Top-left / bottom-right corners for VLM JSON supervision."""
    out = []
    for b in boxes:
        x1, y1, x2, y2 = b.as_xyxy()
        out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return out


def sort_boxes(boxes: list[Box]) -> list[Box]:
    """Top-to-bottom, then left-to-right."""
    return sorted(boxes, key=lambda b: (b.y, b.x))


def format_boxes_json(boxes: Iterable[Box]) -> str:
    return json.dumps(boxes_to_xyxy_dicts(sort_boxes(list(boxes))), ensure_ascii=False)


def dicts_to_boxes(items: Sequence[dict]) -> list[Box]:
    boxes: list[Box] = []
    for d in items:
        if all(k in d for k in ("x1", "y1", "x2", "y2")):
            x1, y1, x2, y2 = int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"])
            boxes.append(Box(x1, y1, max(1, x2 - x1), max(1, y2 - y1)))
            continue
        if all(k in d for k in ("x", "y", "w", "h")):
            boxes.append(Box(int(d["x"]), int(d["y"]), int(d["w"]), int(d["h"])))
            continue
        tl = (
            d.get("top_left_x", d.get("pixel_x1")),
            d.get("top_left_y", d.get("pixel_y1")),
        )
        br = (
            d.get("bottom_right_x", d.get("pixel_x2")),
            d.get("bottom_right_y", d.get("pixel_y2")),
        )
        if None not in tl and None not in br:
            x1, y1, x2, y2 = int(tl[0]), int(tl[1]), int(br[0]), int(br[1])
            boxes.append(Box(x1, y1, max(1, x2 - x1), max(1, y2 - y1)))
    return boxes


def parse_boxes_json(text: str) -> list[Box]:
    """Parse model JSON output into boxes (tolerates extra prose)."""
    import re

    text = text.strip()
    candidates = [m.group(0) for m in re.finditer(r"\[[\s\S]*?\]", text)]
    if not candidates:
        candidates = [text]
    for chunk in reversed(candidates):
        try:
            data = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, list):
            continue
        boxes = dicts_to_boxes([item for item in data if isinstance(item, dict)])
        if boxes or data == []:
            return boxes
    return []


def draw_boxes_overlay(
    img: Image.Image,
    pred_boxes: Iterable[Box],
    gt_boxes: Iterable[Box] | None = None,
) -> Image.Image:
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    if gt_boxes:
        for b in gt_boxes:
            draw.rectangle(b.as_xyxy(), outline="red", width=2)
    for b in pred_boxes:
        draw.rectangle(b.as_xyxy(), outline="lime", width=2)
    return out


def box_center(b: Box) -> tuple[float, float]:
    """Center of LT/RB box stored as xywh."""
    return (b.x + 0.5 * b.w, b.y + 0.5 * b.h)


def center_l2(a: Box, b: Box) -> float:
    ax, ay = box_center(a)
    bx, by = box_center(b)
    return float(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)


def greedy_match_centers(
    pred: list[Box],
    gt: list[Box],
    dist_thresh: float,
) -> tuple[int, int, int, list[float]]:
    """Greedy one-to-one matching by box-center L2; returns tp, fp, fn, matched distances."""
    if not gt and not pred:
        return 0, 0, 0, []
    if not gt:
        return 0, len(pred), 0, []
    if not pred:
        return 0, 0, len(gt), []

    pairs: list[tuple[float, int, int]] = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            d = center_l2(p, g)
            if d <= dist_thresh:
                pairs.append((d, i, j))
    pairs.sort()  # nearest first

    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    matched_dists: list[float] = []
    for d, i, j in pairs:
        if i in matched_pred or j in matched_gt:
            continue
        matched_pred.add(i)
        matched_gt.add(j)
        matched_dists.append(d)

    tp = len(matched_pred)
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn, matched_dists


def greedy_match_boxes(
    pred: list[Box],
    gt: list[Box],
    iou_thresh: float,
) -> tuple[int, int, int, list[float]]:
    """Greedy one-to-one IoU matching; returns tp, fp, fn, matched IoUs."""
    if not gt and not pred:
        return 0, 0, 0, []
    if not gt:
        return 0, len(pred), 0, []
    if not pred:
        return 0, 0, len(gt), []

    pairs: list[tuple[float, int, int]] = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            iou = box_iou(p, g)
            if iou >= iou_thresh:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)

    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    matched_ious: list[float] = []
    for iou, i, j in pairs:
        if i in matched_pred or j in matched_gt:
            continue
        matched_pred.add(i)
        matched_gt.add(j)
        matched_ious.append(iou)

    tp = len(matched_pred)
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn, matched_ious


def center_dists_for_iou_matches(
    pred: list[Box],
    gt: list[Box],
    iou_thresh: float,
) -> list[float]:
    """Center L2 for pairs matched by IoU (diagnostic only)."""
    if not pred or not gt:
        return []
    pairs: list[tuple[float, int, int]] = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            iou = box_iou(p, g)
            if iou >= iou_thresh:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    dists: list[float] = []
    for _, i, j in pairs:
        if i in matched_pred or j in matched_gt:
            continue
        matched_pred.add(i)
        matched_gt.add(j)
        dists.append(center_l2(pred[i], gt[j]))
    return dists


def compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def self_consistency_f1(
    pure_path: Path | str,
    raw_path: Path | str | None = None,
    iou_thresh: float = 0.5,
    **extract_kwargs,
) -> dict:
    boxes = extract_boxes_from_path(pure_path, raw_path, **extract_kwargs)
    if not boxes:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "mean_matched_iou": None,
        }
    tp, fp, fn, ious = greedy_match_boxes(boxes, boxes, iou_thresh)
    return {
        **compute_prf(tp, fp, fn),
        "mean_matched_iou": float(np.mean(ious)) if ious else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Extract U3 dislocation boxes from pure images.")
    p.add_argument("--pure", nargs="*", help="Pure annotation image path(s).")
    p.add_argument("--raw", nargs="*", help="Optional matching raw image path(s).")
    p.add_argument(
        "--glob",
        help="Glob for pure images, e.g. '/data/U3-dislocaitonresults/ABF/Task_*_pure.png'.",
    )
    p.add_argument("--output", required=True, help="Output JSON path.")
    p.add_argument("--overlay-dir", help="Save overlay visualizations here.")
    p.add_argument("--iou-thresh", type=float, default=0.5, help="Self-consistency IoU threshold.")
    p.add_argument("--close-kernel", type=int, default=7)
    p.add_argument("--min-red-pixels", type=int, default=80)
    p.add_argument("--min-box-area", type=int, default=200)
    args = p.parse_args()

    pure_paths: list[Path] = [Path(x) for x in (args.pure or [])]
    if args.glob:
        import glob as glob_mod

        pure_paths.extend(Path(p) for p in sorted(glob_mod.glob(args.glob)))

    raw_paths: list[Path | None]
    if args.raw:
        if len(args.raw) not in (1, len(pure_paths)):
            raise SystemExit("--raw count must be 1 or match --pure count")
        raw_paths = [Path(args.raw[0])] * len(pure_paths) if len(args.raw) == 1 else [Path(x) for x in args.raw]
    else:
        raw_paths = [None] * len(pure_paths)

    if not pure_paths:
        raise SystemExit("Provide --pure and/or --glob.")

    extract_kwargs = {
        "close_kernel": args.close_kernel,
        "min_red_pixels": args.min_red_pixels,
        "min_box_area": args.min_box_area,
    }
    overlay_dir = Path(args.overlay_dir) if args.overlay_dir else None
    records = []
    for pure_path, raw_path in zip(pure_paths, raw_paths):
        boxes = extract_boxes_from_path(pure_path, raw_path, **extract_kwargs)
        rec = {
            "image": str(pure_path.resolve()),
            "raw": str(raw_path.resolve()) if raw_path else None,
            "boxes": boxes_to_dicts(boxes),
            "num_boxes": len(boxes),
            **self_consistency_f1(
                pure_path, raw_path, iou_thresh=args.iou_thresh, **extract_kwargs
            ),
        }
        records.append(rec)
        if overlay_dir is not None:
            overlay_dir.mkdir(parents=True, exist_ok=True)
            overlay = draw_boxes_overlay(Image.open(pure_path), boxes)
            overlay.save(overlay_dir / pure_path.name)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    f1_vals = [r["f1"] for r in records]
    print(
        f"Wrote {len(records)} records -> {out_path} "
        f"(self-consistency F1 mean={np.mean(f1_vals):.4f})"
    )


if __name__ == "__main__":
    main()
