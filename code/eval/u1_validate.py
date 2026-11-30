# Copyright 2025 — SEM MLLM U1 vacancy coordinate validation.
"""Parse model JSON output and compute precision/recall/F1 vs GT coordinates."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from data.data_utils import pil_img2rgb
from data.transforms import ImageTransform
from inferencer import InterleaveInferencer


def _tensor_dict_to_device(data: dict, device: torch.device) -> dict:
    out = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


class VLMInferencer(InterleaveInferencer):
    """VLM-only inferencer: ViT image context + text generation (no VAE)."""

    def __init__(self, *args, device=None, **kwargs):
        super().__init__(*args, **kwargs)
        if device is None:
            device = next(self.model.parameters()).device
        self.infer_device = device

    @torch.no_grad()
    def update_context_text(self, text, gen_context):
        past_key_values = gen_context["past_key_values"]
        kv_lens = gen_context["kv_lens"]
        ropes = gen_context["ropes"]
        generation_input, kv_lens, ropes = self.model.prepare_prompts(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            prompts=[text],
            tokenizer=self.tokenizer,
            new_token_ids=self.new_token_ids,
        )
        generation_input = _tensor_dict_to_device(generation_input, self.infer_device)
        past_key_values = self.model.forward_cache_update_text(
            past_key_values, **generation_input
        )
        gen_context["kv_lens"] = kv_lens
        gen_context["ropes"] = ropes
        gen_context["past_key_values"] = past_key_values
        return gen_context

    @torch.no_grad()
    def gen_text(self, gen_context, max_length: int = 500, do_sample: bool = True, temperature: float = 1.0):
        gen_context = deepcopy(gen_context)
        past_key_values = gen_context["past_key_values"]
        kv_lens = gen_context["kv_lens"]
        ropes = gen_context["ropes"]
        generation_input = self.model.prepare_start_tokens(kv_lens, ropes, self.new_token_ids)
        generation_input = _tensor_dict_to_device(generation_input, self.infer_device)
        unpacked_latent = self.model.generate_text(
            past_key_values=past_key_values,
            max_length=max_length,
            do_sample=do_sample,
            temperature=temperature,
            end_token_id=self.new_token_ids["eos_token_id"],
            **generation_input,
        )
        output = self.tokenizer.decode(unpacked_latent[:, 0])
        output = output.split("<|im_end|>")[0].split("<|im_start|>")[1]
        return output

    @torch.no_grad()
    def update_context_image_vit(self, image: Image.Image, gen_context):
        image = pil_img2rgb(image)
        past_key_values = gen_context["past_key_values"]
        kv_lens = gen_context["kv_lens"]
        ropes = gen_context["ropes"]
        generation_input, kv_lens, ropes = self.model.prepare_vit_images(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            images=[image],
            transforms=self.vit_transform,
            new_token_ids=self.new_token_ids,
        )
        generation_input = _tensor_dict_to_device(generation_input, self.infer_device)
        past_key_values = self.model.forward_cache_update_vit(
            past_key_values, **generation_input
        )
        gen_context["kv_lens"] = kv_lens
        gen_context["ropes"] = ropes
        gen_context["past_key_values"] = past_key_values
        return gen_context

    @torch.no_grad()
    def predict_coords(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_length: int = 512,
        do_sample: bool = False,
        temperature: float = 0.1,
    ) -> str:
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            gen_context = self.init_gen_context()
            if "<image>" in prompt:
                text_before, text_after = prompt.split("<image>", 1)
                text_before = text_before.strip()
                text_after = text_after.strip()
                if text_before:
                    gen_context = self.update_context_text(text_before, gen_context)
                gen_context = self.update_context_image_vit(image, gen_context)
                if text_after:
                    gen_context = self.update_context_text(text_after, gen_context)
            else:
                gen_context = self.update_context_image_vit(image, gen_context)
                gen_context = self.update_context_text(prompt, gen_context)
            return self.gen_text(
                gen_context,
                max_length=max_length,
                do_sample=do_sample,
                temperature=temperature,
            )


def parse_coords_json(text: str) -> list[tuple[float, float]]:
    """Extract coordinate list from model output (tolerates extra prose)."""
    text = text.strip()
    candidates = []
    for m in re.finditer(r"\[[\s\S]*?\]", text):
        candidates.append(m.group(0))
    if not candidates:
        candidates = [text]
    for chunk in reversed(candidates):
        try:
            data = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, list):
            continue
        coords = []
        for item in data:
            if not isinstance(item, dict):
                continue
            x = item.get("pixel_x", item.get("x"))
            y = item.get("pixel_y", item.get("y"))
            if x is None or y is None:
                continue
            coords.append((float(x), float(y)))
        return coords
    return []


def greedy_match(
    pred: list[tuple[float, float]],
    gt: list[tuple[float, float]],
    threshold: float,
) -> tuple[int, int, int, list[float]]:
    """Greedy one-to-one matching; returns tp, fp, fn, matched distances."""
    if not gt and not pred:
        return 0, 0, 0, []
    if not gt:
        return 0, len(pred), 0, []
    if not pred:
        return 0, 0, len(gt), []

    dist = np.zeros((len(pred), len(gt)), dtype=np.float64)
    for i, (px, py) in enumerate(pred):
        for j, (gx, gy) in enumerate(gt):
            dist[i, j] = np.hypot(px - gx, py - gy)

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    pairs = []
    for i, j in sorted(
        [(i, j) for i in range(len(pred)) for j in range(len(gt))],
        key=lambda ij: dist[ij[0], ij[1]],
    ):
        if i in matched_pred or j in matched_gt:
            continue
        if dist[i, j] <= threshold:
            matched_pred.add(i)
            matched_gt.add(j)
            pairs.append(float(dist[i, j]))

    tp = len(matched_pred)
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn, pairs


def aggregate_stratified(
    samples: list[dict[str, Any]],
    *,
    group_key: str,
    threshold: float,
) -> dict[str, dict[str, float]]:
    """Aggregate P/R/F1 by a manifest field (e.g. mode, batch)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        key = str(s.get(group_key, "unknown"))
        groups.setdefault(key, []).append(s)

    out: dict[str, dict[str, float]] = {}
    for key, rows in sorted(groups.items()):
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        out[key] = {
            "num_samples": len(rows),
            "threshold_px": threshold,
            **compute_prf(tp, fp, fn),
        }
    return out


def sweep_thresholds(
    samples: list[dict[str, Any]],
    thresholds: list[float],
) -> list[dict[str, float]]:
    """Re-score saved gt/pred coordinate lists at multiple distance thresholds."""
    rows = []
    for tau in thresholds:
        tp = fp = fn = 0
        dists: list[float] = []
        for s in samples:
            gt = [tuple(p) for p in s.get("gt_coords_list", [])]
            pred = [tuple(p) for p in s.get("pred_coords_list", [])]
            t, f, p, d = greedy_match(pred, gt, tau)
            tp += t
            fp += f
            fn += p
            dists.extend(d)
        rows.append(
            {
                "threshold_px": tau,
                **compute_prf(tp, fp, fn),
                "mean_match_distance_px": float(np.mean(dists)) if dists else None,
            }
        )
    return rows


def compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def draw_overlay(
    image_path: str,
    gt: list[tuple[float, float]],
    pred: list[tuple[float, float]],
    out_path: Path,
    title: str,
) -> None:
    img = Image.open(image_path).convert("RGB")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img)
    if gt:
        gx, gy = zip(*gt)
        ax.scatter(gx, gy, c="lime", s=40, marker="o", label="GT", linewidths=0.8)
    if pred:
        px, py = zip(*pred)
        ax.scatter(px, py, c="red", s=40, marker="x", label="Pred", linewidths=1.2)
    ax.set_title(title, fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
    ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def validate_manifest(
    inferencer: VLMInferencer,
    manifest: list[dict[str, Any]],
    output_dir: Path,
    *,
    threshold: float = 5.0,
    max_samples: int | None = None,
    save_vis_max: int = 10,
    images_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    entries = manifest[:max_samples] if max_samples else manifest
    per_sample = []
    total_tp = total_fp = total_fn = 0
    all_dists: list[float] = []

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
        gt_coords = parse_coords_json(item["gt_coords"])
        raw_out = inferencer.predict_coords(Image.open(img_path), prompt)
        pred_coords = parse_coords_json(raw_out)
        tp, fp, fn, dists = greedy_match(pred_coords, gt_coords, threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_dists.extend(dists)

        prf = compute_prf(tp, fp, fn)
        rec = {
            "file_source": item.get("file_source"),
            "mode": item.get("mode"),
            "batch": item.get("batch"),
            "vacancy_count": item.get("vacancy_count", len(gt_coords)),
            "gt_count": len(gt_coords),
            "pred_count": len(pred_coords),
            "gt_coords_list": [list(p) for p in gt_coords],
            "pred_coords_list": [list(p) for p in pred_coords],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            **prf,
            "raw_output": raw_out[:2000],
        }
        per_sample.append(rec)

        if idx < save_vis_max:
            title = (
                f"{item.get('file_source','?')} {item.get('mode','?')} "
                f"P={prf['precision']:.2f} R={prf['recall']:.2f}"
            )
            draw_overlay(
                img_path,
                gt_coords,
                pred_coords,
                vis_dir / f"{idx:03d}_{item.get('file_source','x')}_{item.get('mode','x')}.png",
                title,
            )

    overall = compute_prf(total_tp, total_fp, total_fn)
    tau_grid = [3.0, 5.0, 7.0, 10.0]
    metrics = {
        "threshold_px": threshold,
        "num_samples": len(entries),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        **overall,
        "mean_match_distance_px": float(np.mean(all_dists)) if all_dists else None,
        "by_mode": aggregate_stratified(per_sample, group_key="mode", threshold=threshold),
        "by_batch": aggregate_stratified(per_sample, group_key="batch", threshold=threshold),
        "tau_sweep": sweep_thresholds(per_sample, tau_grid),
        "per_sample": per_sample,
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics
