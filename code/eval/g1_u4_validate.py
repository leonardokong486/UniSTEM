# Copyright 2025 — SEM MLLM G1+U4 dual-output validation (DPCDir + scalars).
"""Offline eval: image SSIM/PSNR + scalar MAE + reconstruction SSIM."""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from data.data_utils import pil_img2rgb
from data.transforms import ImageTransform

from g1_reconstruct_fields import load_grayscale, reconstruct_fields
from release_paths import resolve_item
from g2_validate import (
    DeviceAwareInferencer,
    _psnr,
    _set_seed,
    _ssim_gray,
    _tensor_dict_to_device,
)

SCALAR_KEYS = ("sigma_p", "sigma_n", "DPC_Mmax", "iDPC_Max", "dDPC_Cmax")


def elements_from_formula(formula: str) -> list[str]:
    import re

    toks = re.findall(r"[A-Z][a-z]?", formula or "")
    seen: set[str] = set()
    out: list[str] = []
    for t in toks:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def format_elements_line(
    formula: str | None = None,
    *,
    elements: list[str] | None = None,
) -> str:
    if elements is None and formula is not None:
        elements = elements_from_formula(formula)
    if elements:
        return "Elements present: " + ", ".join(elements) + "."
    return "Elements present: unknown."


def build_scalar_dpc_human_prompt(
    imaging_text: str,
    *,
    sigma_log_space: bool = False,
    formula: str | None = None,
    elements: list[str] | None = None,
) -> str:
    keys = ", ".join(SCALAR_KEYS)
    elem_line = format_elements_line(formula, elements=elements)
    if sigma_log_space:
        return (
            "<image>\n<image>\n"
            "You are analyzing a simulated STEM micrograph and its reconstructed DPC direction field map. "
            f"{imaging_text} "
            f"{elem_line} "
            f"Predict the material scalars as JSON with keys {keys}. "
            "IMPORTANT: sigma_p and sigma_n must be log10(conductivity) "
            "(typical range about 0 to 7); other keys are linear."
        )
    return (
        "<image>\n<image>\n"
        "You are analyzing a simulated STEM micrograph and its reconstructed DPC direction field map. "
        f"{imaging_text} "
        f"{elem_line} "
        f"Predict the material scalars as JSON with keys {keys}."
    )

IMAGE_PROFILE = {
    "vae_max_size": 512,
    "vae_min_size": 256,
    "vit_max_size": 518,
    "vit_min_size": 224,
    "use_vit": False,
    "cfg_text_scale": 4.0,
    "cfg_img_scale": 1.5,
    "cfg_interval": (0.4, 1.0),
    "cfg_renorm_type": "global",
    "num_timesteps": 25,
    "timestep_shift": 1.0,
    "seed": 42,
}


class G1U4DualInferencer(DeviceAwareInferencer):
    """Image generation (VAE) + scalar VLM (ViT) on one dual-branch checkpoint."""

    @torch.no_grad()
    def gen_text(
        self,
        gen_context,
        max_length: int = 256,
        do_sample: bool = False,
        temperature: float = 0.1,
    ) -> str:
        gen_context = deepcopy(gen_context)
        past_key_values = gen_context["past_key_values"]
        kv_lens = gen_context["kv_lens"]
        ropes = gen_context["ropes"]
        generation_input = self.model.prepare_start_tokens(
            kv_lens, ropes, self.new_token_ids
        )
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
    def predict_scalars(
        self,
        image: Image.Image,
        prompt: str,
        *,
        extra_images: list[Image.Image] | None = None,
        max_length: int = 256,
    ) -> str:
        images = [image] + list(extra_images or [])
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            gen_context = self.init_gen_context()
            if "<image>" in prompt:
                parts = prompt.split("<image>")
                for idx, text in enumerate(parts):
                    text = text.strip()
                    if text:
                        gen_context = self.update_context_text(text, gen_context)
                    if idx < len(parts) - 1 and idx < len(images):
                        gen_context = self.update_context_image(
                            images[idx], gen_context, vae=False, vit=True
                        )
            else:
                for img in images:
                    gen_context = self.update_context_image(
                        img, gen_context, vae=False, vit=True
                    )
                gen_context = self.update_context_text(prompt, gen_context)
            return self.gen_text(gen_context, max_length=max_length, do_sample=False)


def parse_scalar_json(text: str) -> dict[str, float] | None:
    text = text.strip()
    candidates = [text]
    for m in re.finditer(r"\{[^{}]*\}", text):
        candidates.append(m.group(0))
    for chunk in reversed(candidates):
        try:
            data = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        out: dict[str, float] = {}
        ok = True
        for key in SCALAR_KEYS:
            if key not in data:
                ok = False
                break
            try:
                out[key] = float(data[key])
            except (TypeError, ValueError):
                ok = False
                break
        if ok:
            return out
    return None


# Log10(conductivity) for G1/U4 is typically ~0–7. Values far outside this
# almost always mean the model leaked linear conductivity into the JSON.
LOG_SIGMA_ABS_MAX = 8.0
LOG_SIGMA_CLAMP = (-2.0, 8.0)


def decode_log_sigma(raw: float) -> tuple[float, float, bool]:
    """Decode a sigma_* field that should be log10(conductivity).

    Returns (log_value, linear_value, clamped_from_linear_leak).
    If |raw| > LOG_SIGMA_ABS_MAX, treat raw as linear and take log10.
    """
    v = float(raw)
    leaked = abs(v) > LOG_SIGMA_ABS_MAX
    if leaked:
        log_v = math.log10(max(abs(v), 1e-12))
    else:
        log_v = v
    lo, hi = LOG_SIGMA_CLAMP
    if log_v < lo:
        log_v = lo
    elif log_v > hi:
        log_v = hi
    return log_v, float(10.0 ** log_v), leaked


def apply_sigma_log_decode(raw: dict[str, float]) -> tuple[dict[str, float], dict[str, float], dict[str, bool]]:
    """From raw JSON (log-space σ), return (raw_log_decoded, linear_scalars, leak_flags)."""
    log_decoded = dict(raw)
    linear = dict(raw)
    leaks: dict[str, bool] = {}
    for key in ("sigma_p", "sigma_n"):
        log_v, lin_v, leaked = decode_log_sigma(raw[key])
        log_decoded[key] = log_v
        linear[key] = lin_v
        leaks[key] = leaked
    return log_decoded, linear, leaks


def _log10_mae(pred: float, gt: float) -> float:
    pred_v = max(abs(pred), 1e-12)
    gt_v = max(abs(gt), 1e-12)
    return abs(math.log10(pred_v) - math.log10(gt_v))


def _field_ssim(pred_arr: np.ndarray, gt_path: str) -> float | None:
    gt = load_grayscale(gt_path)
    if pred_arr.shape != gt.shape:
        from PIL import Image as PILImage

        pred_img = PILImage.fromarray((pred_arr * 255).astype(np.uint8))
        gt_img = PILImage.open(gt_path).convert("L")
        pred_img = pred_img.resize(gt_img.size, PILImage.BICUBIC)
        pred_arr = np.asarray(pred_img, dtype=np.float32) / 255.0
        gt = np.asarray(gt_img, dtype=np.float32) / 255.0
    pred_u8 = (np.clip(pred_arr, 0, 1) * 255).astype(np.uint8)
    gt_u8 = (np.clip(gt, 0, 1) * 255).astype(np.uint8)
    return _ssim_gray(pred_u8, gt_u8)


def _make_grid(stem: Image.Image, pred: Image.Image, gt: Image.Image) -> Image.Image:
    h = max(stem.height, pred.height, gt.height)
    panels = []
    for im in (stem, pred, gt):
        canvas = Image.new("RGB", (im.width, h), (32, 32, 32))
        canvas.paste(im, (0, (h - im.height) // 2))
        panels.append(canvas)
    total_w = sum(p.width for p in panels)
    grid = Image.new("RGB", (total_w, h + 28), (32, 32, 32))
    x = 0
    for p in panels:
        grid.paste(p, (x, 28))
        x += p.width
    return grid


A1_PATH_KEYS = ("stem", "dpc_dir", "ddpc", "idpc")


def load_manifest(manifest_path: str) -> list[dict[str, Any]]:
    with open(manifest_path, encoding="utf-8") as f:
        items = json.load(f)
    valid = []
    for item in items:
        item = resolve_item(item, A1_PATH_KEYS)
        if (
            Path(item["stem"]).is_file()
            and Path(item["dpc_dir"]).is_file()
        ):
            valid.append(item)
        else:
            print(f"[g1_u4_validate] skip missing: {item.get('sample_id', '?')}")
    return valid


def _sample_label(item: dict[str, Any], idx: int = 0) -> str:
    return f"{item.get('sample_id', idx)}_{item.get('mode', 'UNK')}"


@torch.no_grad()
def validate_manifest(
    inferencer: G1U4DualInferencer,
    vae_model: torch.nn.Module,
    manifest: list[dict[str, Any]],
    output_dir: Path,
    *,
    max_samples: int | None = None,
    save_vis_max: int = 10,
    scalar_inferencer: G1U4DualInferencer | None = None,
    sigma_log_space: bool = False,
) -> dict[str, Any]:
    """Predict the DPC field and the scalar parameters for every manifest item.

    If scalar_inferencer is set, DPC is generated by ``inferencer`` and scalar
    JSON by ``scalar_inferencer`` (two-module / routed product).

    If sigma_log_space is True, model outputs log10(sigma_*); metrics convert
    back to linear for MAE / reconstruction and compute logMAE in log-space.

    The scalar head is conditioned on the reference DPC field, so the reported
    scalar metrics isolate the scalar regressor instead of compounding it with
    field-prediction error.  An end-to-end variant (scalars read from the
    predicted field) is intentionally not part of this release.
    """
    profile = IMAGE_PROFILE
    vae_transform = ImageTransform(
        profile["vae_max_size"], profile["vae_min_size"], 16
    )
    vit_transform = ImageTransform(
        profile["vit_max_size"], profile["vit_min_size"], 14
    )
    inferencer.vae_transform = vae_transform
    inferencer.vit_transform = vit_transform
    scalar_inf = scalar_inferencer or inferencer
    if scalar_inferencer is not None:
        scalar_inferencer.vae_transform = vae_transform
        scalar_inferencer.vit_transform = vit_transform
    use_vit = profile["use_vit"] and getattr(inferencer.model.config, "visual_und", False)

    output_dir.mkdir(parents=True, exist_ok=True)
    items = manifest[:max_samples] if max_samples else manifest

    samples_out: list[dict[str, Any]] = []
    dpc_ssims, dpc_psnrs = [], []
    ddpc_ssims, idpc_ssims = [], []
    scalar_mae: dict[str, list[float]] = {k: [] for k in SCALAR_KEYS}
    scalar_log_mae: dict[str, list[float]] = {k: [] for k in ("sigma_p", "sigma_n")}
    json_ok = 0

    for idx, item in enumerate(items):
        stem_img = pil_img2rgb(Image.open(item["stem"]))
        gt_dpc = pil_img2rgb(Image.open(item["dpc_dir"]))
        gt_scalars = item["scalars"]
        label = _sample_label(item, idx)
        imaging_text = item.get("imaging_text", "")
        elem_kw = {
            "formula": item.get("formula"),
            "elements": item.get("elements"),
        }
        elem_line = format_elements_line(**elem_kw)
        image_prompt = (
            f"{item.get('image_prompt', 'Predict the normalized DPC direction field from this STEM micrograph.')} "
            f"{imaging_text} {elem_line}"
        ).strip()
        if Path(item["dpc_dir"]).is_file():
            scalar_prompt = build_scalar_dpc_human_prompt(
                imaging_text, sigma_log_space=sigma_log_space, **elem_kw
            )
            use_dpc_for_scalars = True
        else:
            scalar_prompt = item.get("scalar_prompt") or build_scalar_dpc_human_prompt(
                imaging_text, sigma_log_space=sigma_log_space, **elem_kw
            )
            use_dpc_for_scalars = False

        # --- DPCDir image generation ---
        _set_seed(profile["seed"])
        gen_context = inferencer.init_gen_context()
        cfg_img_context = deepcopy(gen_context)
        resized = vae_transform.resize_transform(stem_img)
        image_shape = resized.size[::-1]

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            gen_context = inferencer.update_context_image(
                resized, gen_context, vae=True, vit=use_vit
            )
            cfg_text_context = deepcopy(gen_context)
            gen_context = inferencer.update_context_text(image_prompt, gen_context)
            cfg_img_context = inferencer.update_context_text(image_prompt, cfg_img_context)
            pred_dpc = inferencer.gen_image(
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

        pred_dpc_rgb = pred_dpc.convert("RGB")
        gt_dpc_rgb = gt_dpc.convert("RGB")
        pred_np = np.array(pred_dpc_rgb.resize(gt_dpc_rgb.size, Image.BICUBIC))
        gt_np = np.array(gt_dpc_rgb)
        ssim_dpc = _ssim_gray(pred_np, gt_np)
        psnr_dpc = _psnr(pred_np, gt_np)
        if ssim_dpc is not None:
            dpc_ssims.append(ssim_dpc)
        dpc_psnrs.append(psnr_dpc)

        pred_dpc_path = output_dir / f"{label}_pred_dpc.png"
        pred_dpc_rgb.save(pred_dpc_path)

        # --- Scalar JSON ---
        # The scalar head reads the reference DPC field alongside the STEM image.
        if use_dpc_for_scalars:
            extra = [pil_img2rgb(Image.open(item["dpc_dir"]))]
        else:
            extra = None
        pred_scalar_text = scalar_inf.predict_scalars(
            stem_img,
            scalar_prompt,
            extra_images=extra,
        )
        pred_scalars_raw = parse_scalar_json(pred_scalar_text)
        pred_scalars = None
        pred_sigma_log: dict[str, float] | None = None
        sigma_leak_flags: dict[str, bool] = {}
        if pred_scalars_raw is not None:
            if sigma_log_space:
                pred_sigma_log, pred_scalars, sigma_leak_flags = apply_sigma_log_decode(
                    pred_scalars_raw
                )
            else:
                pred_scalars = pred_scalars_raw
        scalar_errors: dict[str, float | None] = {}
        scalar_log_errors: dict[str, float | None] = {}
        if pred_scalars is not None:
            json_ok += 1
            for key in SCALAR_KEYS:
                err = abs(pred_scalars[key] - float(gt_scalars[key]))
                scalar_mae[key].append(err)
                scalar_errors[key] = err
                if key in ("sigma_p", "sigma_n"):
                    if sigma_log_space and pred_sigma_log is not None:
                        log_err = abs(
                            float(pred_sigma_log[key])
                            - math.log10(max(abs(float(gt_scalars[key])), 1e-12))
                        )
                    else:
                        log_err = _log10_mae(pred_scalars[key], float(gt_scalars[key]))
                    scalar_log_mae[key].append(log_err)
                    scalar_log_errors[key] = log_err

        # --- Reconstruction SSIM (stub) ---
        recon_ddpc_ssim = recon_idpc_ssim = None
        if pred_scalars is not None and item.get("ddpc") and item.get("idpc"):
            recon = reconstruct_fields(pred_dpc_path, pred_scalars)
            if Path(item["ddpc"]).is_file():
                recon_ddpc_ssim = _field_ssim(recon["ddpc"], item["ddpc"])
                if recon_ddpc_ssim is not None:
                    ddpc_ssims.append(recon_ddpc_ssim)
            if Path(item["idpc"]).is_file():
                recon_idpc_ssim = _field_ssim(recon["idpc"], item["idpc"])
                if recon_idpc_ssim is not None:
                    idpc_ssims.append(recon_idpc_ssim)

        row = {
            "sample_id": item.get("sample_id"),
            "mode": item.get("mode"),
            "label": label,
            "dpc_ssim": ssim_dpc,
            "dpc_psnr": psnr_dpc,
                "pred_scalar_text": pred_scalar_text,
                "pred_scalars_raw": pred_scalars_raw,
                "pred_sigma_log": pred_sigma_log,
                "sigma_leak_flags": sigma_leak_flags,
                "pred_scalars": pred_scalars,
            "gt_scalars": gt_scalars,
            "scalar_errors": scalar_errors,
            "scalar_log_errors": scalar_log_errors,
            "recon_ddpc_ssim": recon_ddpc_ssim,
            "recon_idpc_ssim": recon_idpc_ssim,
        }
        samples_out.append(row)

        if idx < save_vis_max:
            grid = _make_grid(stem_img, pred_dpc_rgb, gt_dpc_rgb)
            grid.save(output_dir / f"{label}_stem_pred_gt_dpc.png")

    def _mean(xs: list[float]) -> float | None:
        return float(np.mean(xs)) if xs else None

    by_mode: dict[str, dict[str, Any]] = {}
    for mode in sorted({str(s.get("mode", "unknown")) for s in samples_out}):
        rows = [s for s in samples_out if str(s.get("mode")) == mode]
        by_mode[mode] = {
            "num_samples": len(rows),
            "mean_dpc_ssim": _mean([s["dpc_ssim"] for s in rows if s["dpc_ssim"] is not None]),
            "mean_dpc_psnr": _mean([s["dpc_psnr"] for s in rows if s["dpc_psnr"] is not None]),
            "json_parse_rate": _mean([1.0 if s["pred_scalars"] else 0.0 for s in rows]),
        }

    metrics: dict[str, Any] = {
        "num_samples": len(samples_out),
        "mean_dpc_ssim": _mean(dpc_ssims),
        "mean_dpc_psnr": _mean(dpc_psnrs),
        "json_parse_rate": json_ok / len(samples_out) if samples_out else 0.0,
        "scalar_mae": {k: _mean(v) for k, v in scalar_mae.items()},
        "scalar_log10_mae": {k: _mean(v) for k, v in scalar_log_mae.items()},
        "routed_scalars": scalar_inferencer is not None,
        "sigma_log_space": sigma_log_space,
        "sigma_decode_clamp": LOG_SIGMA_ABS_MAX if sigma_log_space else None,
        "mean_recon_ddpc_ssim": _mean(ddpc_ssims),
        "mean_recon_idpc_ssim": _mean(idpc_ssims),
        "by_mode": by_mode,
        "samples": samples_out,
        "reconstruction_note": "stub physics in g1_reconstruct_fields.py",
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(
        f"[g1_u4_validate] n={metrics['num_samples']} "
        f"dpc_ssim={metrics['mean_dpc_ssim']:.4f} "
        f"dpc_psnr={metrics['mean_dpc_psnr']:.2f} "
        f"json_ok={metrics['json_parse_rate']:.2%} "
        f"sigma_p_log_mae={metrics['scalar_log10_mae'].get('sigma_p')} "
        f"-> {output_dir}",
        flush=True,
    )
    return metrics
