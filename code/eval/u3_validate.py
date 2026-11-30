# Copyright 2025 — SEM MLLM U3 dislocation detection validation.
"""Generate annotated images and compute IoU box metrics + SSIM/PSNR."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from g2_validate import (
    INFERENCE_PROFILES,
    DeviceAwareInferencer,
    _psnr,
    _set_seed,
    _ssim_gray,
)
from u3_extract_boxes import (
    boxes_to_dicts,
    compute_prf,
    dicts_to_boxes,
    draw_boxes_overlay,
    extract_boxes,
    greedy_match_boxes,
    load_rgb,
)
from data.data_utils import pil_img2rgb
from data.transforms import ImageTransform

B5_DEFAULT_PROMPT = (
    "Detect dislocations in this defective crystal STEM micrograph "
    "and draw bounding boxes on the image."
)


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
            t, f, p, matched = greedy_match_boxes(pred, gt, tau)
            tp += t
            fp += f
            fn += p
            ious.extend(matched)
        rows.append(
            {
                "iou_threshold": tau,
                **compute_prf(tp, fp, fn),
                "mean_matched_iou": float(np.mean(ious)) if ious else None,
            }
        )
    return rows


def aggregate_stratified(
    samples: list[dict[str, Any]],
    *,
    group_key: str,
    iou_threshold: float,
) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        groups.setdefault(str(s.get(group_key, "unknown")), []).append(s)

    out: dict[str, dict[str, float]] = {}
    for key, rows in sorted(groups.items()):
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        out[key] = {
            "num_samples": len(rows),
            "iou_threshold": iou_threshold,
            **compute_prf(tp, fp, fn),
        }
    return out


def load_manifest(manifest_path: str) -> list[dict[str, Any]]:
    with open(manifest_path, encoding="utf-8") as f:
        items = json.load(f)
    valid = []
    for item in items:
        if Path(item["raw"]).is_file() and Path(item["pure"]).is_file():
            valid.append(item)
        else:
            print(f"[u3_validate] skip missing files: task={item.get('task_id')} mode={item.get('mode')}")
    return valid


def _sample_label(item: dict[str, Any], idx: int = 0) -> str:
    tid = str(item.get("task_id", f"{idx:02d}"))
    mode = str(item.get("mode", "UNK")).upper()
    return f"Task_{int(tid):05d}_{mode}" if tid.isdigit() else f"{tid}_{mode}"


def _make_grid(
    raw: Image.Image,
    pred: Image.Image,
    gt: Image.Image,
    overlay: Image.Image | None = None,
) -> Image.Image:
    panels = [raw, pred, gt]
    if overlay is not None:
        panels.append(overlay)
    h = max(p.height for p in panels)
    resized = []
    for im in panels:
        canvas = Image.new("RGB", (im.width, h), (32, 32, 32))
        canvas.paste(im, (0, (h - im.height) // 2))
        resized.append(canvas)
    total_w = sum(p.width for p in resized)
    grid = Image.new("RGB", (total_w, h + 28), (32, 32, 32))
    x = 0
    for p in resized:
        grid.paste(p, (x, 28))
        x += p.width
    return grid


@torch.no_grad()
def run_b5_validation(
    *,
    step: int,
    ema_model: torch.nn.Module,
    vae_model: torch.nn.Module,
    tokenizer,
    new_token_ids: dict,
    manifest_path: str,
    output_dir: str,
    inference_profile: str = "sft",
    iou_threshold: float = 0.5,
    logger=None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if dist.is_initialized():
        dist.barrier()

    ema_model.eval()
    vae_model.eval()

    with FSDP.summon_full_params(ema_model, writeback=False, rank0_only=True):
        if dist.is_initialized() and dist.get_rank() != 0:
            pass
        else:
            metrics = _validate_rank0(
                step=step,
                ema_model=ema_model,
                vae_model=vae_model,
                tokenizer=tokenizer,
                new_token_ids=new_token_ids,
                manifest_path=manifest_path,
                output_dir=output_dir,
                inference_profile=inference_profile,
                iou_threshold=iou_threshold,
                logger=logger,
            )

    if dist.is_initialized():
        dist.barrier()
    return metrics


@torch.no_grad()
def _validate_rank0(
    *,
    step: int,
    ema_model: torch.nn.Module,
    vae_model: torch.nn.Module,
    tokenizer,
    new_token_ids: dict,
    manifest_path: str,
    output_dir: str,
    inference_profile: str = "sft",
    iou_threshold: float = 0.5,
    save_vis_max: int = 10,
    logger=None,
) -> dict[str, Any]:
    samples = load_manifest(manifest_path)
    if not samples:
        if logger:
            logger.warning("[u3_validate] no valid validation samples")
        return {}

    profile = INFERENCE_PROFILES.get(inference_profile)
    if profile is None:
        raise ValueError(f"Unknown inference_profile={inference_profile!r}")

    step_dir = Path(output_dir)
    step_dir.mkdir(parents=True, exist_ok=True)

    vae_transform = ImageTransform(profile["vae_max_size"], profile["vae_min_size"], 16)
    vit_transform = ImageTransform(profile["vit_max_size"], profile["vit_min_size"], 14)
    use_vit = profile["use_vit"] and getattr(ema_model.config, "visual_und", False)

    device = next(ema_model.parameters()).device
    inferencer = DeviceAwareInferencer(
        model=ema_model,
        vae_model=vae_model,
        tokenizer=tokenizer,
        vae_transform=vae_transform,
        vit_transform=vit_transform,
        new_token_ids=new_token_ids,
        device=device,
    )

    per_sample: list[dict[str, Any]] = []
    total_tp = total_fp = total_fn = 0
    all_ious: list[float] = []
    psnrs: list[float] = []
    ssims: list[float] = []

    for idx, item in enumerate(samples):
        raw_img = pil_img2rgb(Image.open(item["raw"]))
        gt_img = pil_img2rgb(Image.open(item["pure"]))
        prompt = item.get("prompt") or B5_DEFAULT_PROMPT
        imaging = item.get("imaging_text", "")
        full_prompt = f"{prompt} {imaging}".strip()

        _set_seed(profile["seed"])
        gen_context = inferencer.init_gen_context()
        cfg_img_context = deepcopy(gen_context)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            resized = vae_transform.resize_transform(raw_img)
            image_shape = resized.size[::-1]
            gen_context = inferencer.update_context_image(
                resized, gen_context, vae=True, vit=use_vit
            )
            cfg_text_context = deepcopy(gen_context)
            gen_context = inferencer.update_context_text(full_prompt, gen_context)
            cfg_img_context = inferencer.update_context_text(full_prompt, cfg_img_context)

            pred = inferencer.gen_image(
                image_shape,
                gen_context,
                cfg_text_precontext=cfg_text_context,
                cfg_img_precontext=cfg_img_context,
                cfg_text_scale=profile["cfg_text_scale"],
                cfg_img_scale=profile["cfg_img_scale"],
                cfg_interval=profile["cfg_interval"],
                cfg_renorm_type=profile["cfg_renorm_type"],
                num_timesteps=profile["num_timesteps"],
                timestep_shift=profile["timestep_shift"],
            )

        pred_rgb = pred.convert("RGB")
        gt_rgb = gt_img.convert("RGB")
        raw_rgb = raw_img.convert("RGB")

        pred_np = np.array(pred_rgb.resize(gt_rgb.size, Image.BICUBIC))
        gt_np = np.array(gt_rgb)
        raw_np = load_rgb(item["raw"])

        gt_boxes = (
            dicts_to_boxes(item["gt_boxes"])
            if item.get("gt_boxes")
            else extract_boxes(gt_np, raw_np)
        )
        pred_boxes = extract_boxes(pred_np, raw_np)

        tp, fp, fn, matched_ious = greedy_match_boxes(pred_boxes, gt_boxes, iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_ious.extend(matched_ious)
        prf = compute_prf(tp, fp, fn)

        p = _psnr(pred_np, gt_np)
        s = _ssim_gray(pred_np, gt_np)
        psnrs.append(p)
        if s is not None:
            ssims.append(s)

        label = _sample_label(item, idx)
        rec = {
            "task_id": item.get("task_id"),
            "mode": item.get("mode"),
            "label": label,
            "raw": item["raw"],
            "pure": item["pure"],
            "gt_count": len(gt_boxes),
            "pred_count": len(pred_boxes),
            "gt_boxes_list": boxes_to_dicts(gt_boxes),
            "pred_boxes_list": boxes_to_dicts(pred_boxes),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            **prf,
            "psnr": p,
            "ssim": s,
        }
        per_sample.append(rec)

        pred_rgb.save(step_dir / f"{label}_pred.png")
        if idx < save_vis_max:
            overlay = draw_boxes_overlay(gt_rgb, pred_boxes, gt_boxes)
            grid = _make_grid(raw_rgb, pred_rgb, gt_rgb, overlay)
            grid.save(step_dir / f"{label}_raw_pred_gt_boxes.png")

    overall = compute_prf(total_tp, total_fp, total_fn)
    iou_grid = [0.3, 0.5, 0.7]
    metrics: dict[str, Any] = {
        "step": step,
        "inference_profile": inference_profile,
        "iou_threshold": iou_threshold,
        "num_samples": len(samples),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        **overall,
        "mean_matched_iou": float(np.mean(all_ious)) if all_ious else None,
        "mean_psnr": float(np.mean(psnrs)) if psnrs else None,
        "mean_ssim": float(np.mean(ssims)) if ssims else None,
        "by_mode": aggregate_stratified(per_sample, group_key="mode", iou_threshold=iou_threshold),
        "iou_sweep": sweep_iou_thresholds(per_sample, iou_grid),
        "per_sample": per_sample,
    }

    with open(step_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    ssim_s = f"{metrics['mean_ssim']:.4f}" if metrics["mean_ssim"] is not None else "n/a"
    msg = (
        f"[u3_validate] step={step} P={metrics['precision']:.4f} "
        f"R={metrics['recall']:.4f} F1={metrics['f1']:.4f} "
        f"SSIM={ssim_s} -> {step_dir}"
    )
    print(msg, flush=True)
    if logger:
        logger.info(msg)
    return metrics
