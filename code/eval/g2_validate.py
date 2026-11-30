# Copyright 2025 — SEM MLLM G2 validation during BAGEL SFT.
"""Run G2 denoise validation on rank 0 using the training EMA (FSDP)."""

from __future__ import annotations

import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

import torch
import torch.distributed as dist
from PIL import Image
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from data.data_utils import pil_img2rgb
from data.transforms import ImageTransform
from inferencer import InterleaveInferencer

from release_paths import resolve_item


def _tensor_dict_to_device(data: dict, device: torch.device) -> dict:
    """BAGEL prepare_* helpers return CPU tensors; move them before forward on GPU."""
    out = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


class DeviceAwareInferencer(InterleaveInferencer):
    """Moves generation_input tensors to the model device (fixes CPU/CUDA mismatch)."""

    def __init__(self, *args, device=None, **kwargs):
        super().__init__(*args, **kwargs)
        if device is None:
            device = next(self.model.parameters()).device
        self.infer_device = device
        self.float_save_path = None

    def decode_image(self, latent, image_shape):
        H, W = image_shape
        h, w = H // self.model.latent_downsample, W // self.model.latent_downsample
        latent = latent.reshape(1, h, w, self.model.latent_patch_size, self.model.latent_patch_size, self.model.latent_channel)
        latent = torch.einsum("nhwpqc->nchpwq", latent)
        latent = latent.reshape(1, self.model.latent_channel, h * self.model.latent_patch_size, w * self.model.latent_patch_size)
        image = self.vae_model.decode(latent)
        image = (image * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255
        if self.float_save_path is not None:
            np.save(self.float_save_path, image.float().cpu().numpy())
        image = Image.fromarray((image).to(torch.uint8).cpu().numpy())
        return image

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
    def update_context_image(self, image, gen_context, vae=True, vit=True):
        assert vae or vit
        past_key_values = gen_context["past_key_values"]
        kv_lens = gen_context["kv_lens"]
        ropes = gen_context["ropes"]

        if vae:
            generation_input, kv_lens, ropes = self.model.prepare_vae_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                images=[image],
                transforms=self.vae_transform,
                new_token_ids=self.new_token_ids,
            )
            generation_input = _tensor_dict_to_device(generation_input, self.infer_device)
            past_key_values = self.model.forward_cache_update_vae(
                self.vae_model, past_key_values, **generation_input
            )

        if vit:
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
    def gen_image(
        self,
        image_shape,
        gen_context,
        cfg_text_scale=4.0,
        cfg_img_scale=1.5,
        cfg_text_precontext=None,
        cfg_img_precontext=None,
        cfg_interval=(0.4, 1.0),
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        num_timesteps=50,
        timestep_shift=1.0,
        enable_taylorseer=False,
    ):
        past_key_values = gen_context["past_key_values"]
        kv_lens = gen_context["kv_lens"]
        ropes = gen_context["ropes"]
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            image_sizes=[image_shape],
            new_token_ids=self.new_token_ids,
        )
        generation_input = _tensor_dict_to_device(generation_input, self.infer_device)

        cfg_text_past_key_values = cfg_text_precontext["past_key_values"]
        kv_lens_cfg = cfg_text_precontext["kv_lens"]
        ropes_cfg = cfg_text_precontext["ropes"]
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg,
            image_sizes=[image_shape],
        )
        generation_input_cfg_text = _tensor_dict_to_device(
            generation_input_cfg_text, self.infer_device
        )

        cfg_img_past_key_values = cfg_img_precontext["past_key_values"]
        kv_lens_cfg = cfg_img_precontext["kv_lens"]
        ropes_cfg = cfg_img_precontext["ropes"]
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg,
            image_sizes=[image_shape],
        )
        generation_input_cfg_img = _tensor_dict_to_device(
            generation_input_cfg_img, self.infer_device
        )

        unpacked_latent = self.model.generate_image(
            past_key_values=past_key_values,
            cfg_text_past_key_values=cfg_text_past_key_values,
            cfg_img_past_key_values=cfg_img_past_key_values,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale,
            cfg_img_scale=cfg_img_scale,
            cfg_interval=cfg_interval,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            timestep_shift=timestep_shift,
            **generation_input,
            cfg_text_packed_position_ids=generation_input_cfg_text[
                "cfg_packed_position_ids"
            ],
            cfg_text_packed_query_indexes=generation_input_cfg_text[
                "cfg_packed_query_indexes"
            ],
            cfg_text_key_values_lens=generation_input_cfg_text["cfg_key_values_lens"],
            cfg_text_packed_key_value_indexes=generation_input_cfg_text[
                "cfg_packed_key_value_indexes"
            ],
            cfg_img_packed_position_ids=generation_input_cfg_img[
                "cfg_packed_position_ids"
            ],
            cfg_img_packed_query_indexes=generation_input_cfg_img[
                "cfg_packed_query_indexes"
            ],
            cfg_img_key_values_lens=generation_input_cfg_img["cfg_key_values_lens"],
            cfg_img_packed_key_value_indexes=generation_input_cfg_img[
                "cfg_packed_key_value_indexes"
            ],
            enable_taylorseer=enable_taylorseer,
        )

        return self.decode_image(unpacked_latent[0], image_shape)


# BAGEL app.py image-edit defaults (zero-shot reference: ~0.6 SSIM on EM data).
INFERENCE_PROFILES: dict[str, dict[str, Any]] = {
    "app": {
        "vae_max_size": 1024,
        "vae_min_size": 512,
        "vit_max_size": 980,
        "vit_min_size": 224,
        "use_vit": True,
        "cfg_text_scale": 4.0,
        "cfg_img_scale": 2.0,
        "cfg_interval": (0.0, 1.0),
        "cfg_renorm_type": "text_channel",
        "num_timesteps": 50,
        "timestep_shift": 3.0,
        "seed": 42,
    },
    # Gen-only SFT training layout (need_vit_cond=false); use only for in-training eval.
    "sft": {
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
    },
}


def _set_seed(seed: int) -> None:
    if seed <= 0:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


A2_PROMPT_TEMPLATES = [
    "Restore this low-SNR electron microscopy image to a high-SNR, structurally faithful image.",
    "Denoise this STEM micrograph while preserving atomic lattice contrast and edges.",
    "Remove acquisition noise from this image and recover a clean reference micrograph.",
    "Enhance the signal-to-noise ratio of this electron microscopy image without blurring fine structure.",
]


def _psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2)
    if mse <= 1e-12:
        return float("inf")
    return float(20 * np.log10(255.0 / np.sqrt(mse)))


def _ssim_gray(pred: np.ndarray, gt: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity as ssim
    except ImportError:
        return None
    pred_g = pred.mean(axis=-1) if pred.ndim == 3 else pred
    gt_g = gt.mean(axis=-1) if gt.ndim == 3 else gt
    return float(ssim(pred_g, gt_g, data_range=255))


def _make_grid(noisy: Image.Image, pred: Image.Image, clean: Image.Image) -> Image.Image:
    h = max(noisy.height, pred.height, clean.height)
    panels = []
    for im, label in [(noisy, "noisy"), (pred, "pred"), (clean, "gt")]:
        canvas = Image.new("RGB", (im.width, h), (32, 32, 32))
        canvas.paste(im, (0, (h - im.height) // 2))
        panels.append(canvas)
    total_w = sum(p.width for p in panels)
    grid = Image.new("RGB", (total_w, h + 28), (32, 32, 32))
    x = 0
    for p, label in zip(panels, ["noisy", "pred", "gt"]):
        grid.paste(p, (x, 28))
        x += p.width
    return grid


def _sample_label(item: dict[str, Any], idx: int = 0) -> str:
    """Unique filename stem: sample_id + mode + SNR (manifest can repeat sample_id)."""
    sid = str(item.get("sample_id", f"{idx:02d}"))
    mode = str(item.get("mode", "UNK")).upper()
    snr = str(item.get("snr", "unk"))
    return f"{sid}_{mode}_snr{snr}"


def load_manifest(manifest_path: str) -> list[dict[str, Any]]:
    with open(manifest_path) as f:
        items = json.load(f)
    valid = []
    for item in items:
        item = resolve_item(item, ("noisy", "clean"))
        if Path(item["noisy"]).is_file() and Path(item["clean"]).is_file():
            valid.append(item)
        else:
            print(f"[g2_validate] skip missing files: {item.get('sample_id', '?')}")
    return valid


@torch.no_grad()
def run_a2_validation(
    *,
    step: int,
    ema_model: torch.nn.Module,
    vae_model: torch.nn.Module,
    tokenizer,
    new_token_ids: dict,
    manifest_path: str,
    output_dir: str,
    inference_profile: str = "sft",
    num_shots: int = 0,
    logger=None,
) -> dict[str, Any]:
    """All ranks enter FSDP summon; rank 0 denoises val images and saves grids + metrics."""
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
                num_shots=num_shots,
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
    inference_profile: str = "app",
    num_shots: int = 0,
    logger=None,
) -> dict[str, Any]:
    samples = load_manifest(manifest_path)
    if not samples:
        if logger:
            logger.warning("[g2_validate] no valid validation samples")
        return {}

    profile = INFERENCE_PROFILES.get(inference_profile)
    if profile is None:
        raise ValueError(
            f"Unknown inference_profile={inference_profile!r}; "
            f"choose from {list(INFERENCE_PROFILES)}"
        )

    # output_dir is already the run folder (e.g. val_offline/step_0000500 from the shell script)
    step_dir = Path(output_dir)
    step_dir.mkdir(parents=True, exist_ok=True)

    vae_transform = ImageTransform(
        profile["vae_max_size"], profile["vae_min_size"], 16
    )
    vit_transform = ImageTransform(
        profile["vit_max_size"], profile["vit_min_size"], 14
    )
    use_vit = profile["use_vit"] and getattr(ema_model.config, "visual_und", False)

    psnrs, ssims = [], []
    metrics: dict[str, Any] = {
        "step": step,
        "inference_profile": inference_profile,
        "num_shots": num_shots,
        "samples": [],
    }

    def _few_shot_demos(target: dict[str, Any], k: int) -> list[dict[str, Any]]:
        demos = []
        for other in samples:
            if other is target or other.get("noisy") == target.get("noisy"):
                continue
            demos.append(other)
            if len(demos) >= k:
                break
        return demos

    def _prefix_few_shot(ctx, demos: list[dict[str, Any]]):
        for demo in demos:
            d_noisy = pil_img2rgb(Image.open(demo["noisy"]))
            d_clean = pil_img2rgb(Image.open(demo["clean"]))
            d_prompt = demo.get("prompt") or A2_PROMPT_TEMPLATES[0]
            ctx = inferencer.update_context_image(
                vae_transform.resize_transform(d_noisy), ctx, vae=True, vit=use_vit
            )
            ctx = inferencer.update_context_text(d_prompt, ctx)
            ctx = inferencer.update_context_image(
                vae_transform.resize_transform(d_clean), ctx, vae=True, vit=use_vit
            )
        return ctx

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

    for idx, item in enumerate(samples):
        label = _sample_label(item, idx)
        noisy = pil_img2rgb(Image.open(item["noisy"]))
        clean = pil_img2rgb(Image.open(item["clean"]))
        prompt = item.get("prompt") or A2_PROMPT_TEMPLATES[0]
        inferencer.float_save_path = str(step_dir / f"{label}_pred_float.npy")

        _set_seed(profile["seed"])
        gen_context = inferencer.init_gen_context()
        cfg_img_context = deepcopy(gen_context)
        demos = _few_shot_demos(item, num_shots) if num_shots > 0 else []

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if demos:
                gen_context = _prefix_few_shot(gen_context, demos)
                cfg_img_context = deepcopy(gen_context)

            resized = vae_transform.resize_transform(noisy)
            image_shape = resized.size[::-1]
            gen_context = inferencer.update_context_image(
                resized, gen_context, vae=True, vit=use_vit
            )
            cfg_text_context = deepcopy(gen_context)
            gen_context = inferencer.update_context_text(prompt, gen_context)
            cfg_img_context = inferencer.update_context_text(prompt, cfg_img_context)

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

        inferencer.float_save_path = None
        pred_rgb = pred.convert("RGB")
        clean_rgb = clean.convert("RGB")
        noisy_rgb = noisy.convert("RGB")

        pred_np = np.array(pred_rgb.resize(clean_rgb.size, Image.BICUBIC))
        gt_np = np.array(clean_rgb)
        noisy_np = np.array(
            vae_transform.resize_transform(noisy_rgb).resize(
                clean_rgb.size, Image.BICUBIC
            )
        )
        p = _psnr(pred_np, gt_np)
        p_noisy = _psnr(noisy_np, gt_np)
        s = _ssim_gray(pred_np, gt_np)
        psnrs.append(p)
        ssims.append(s)

        grid = _make_grid(noisy_rgb, pred_rgb, clean_rgb)
        grid.save(step_dir / f"{label}_noisy_pred_gt.png")
        pred_rgb.save(step_dir / f"{label}_pred.png")

        metrics["samples"].append(
            {
                "sample_id": item.get("sample_id", f"{idx:02d}"),
                "label": label,
                "mode": item.get("mode"),
                "snr": item.get("snr"),
                "prompt": prompt,
                "noisy": item["noisy"],
                "clean": item["clean"],
                "psnr": p,
                "psnr_noisy_baseline": p_noisy,
                "ssim": s,
            }
        )

    metrics["mean_psnr"] = float(np.mean(psnrs)) if psnrs else None
    metrics["mean_psnr_noisy_baseline"] = float(
        np.mean([s["psnr_noisy_baseline"] for s in metrics["samples"]])
    ) if metrics["samples"] else None
    valid_ssim = [s for s in ssims if s is not None]
    metrics["mean_ssim"] = float(np.mean(valid_ssim)) if valid_ssim else None
    metrics["num_timesteps"] = profile["num_timesteps"]
    metrics["timestep_shift"] = profile["timestep_shift"]
    metrics["use_vit"] = use_vit

    with open(step_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    psnr_s = f"{metrics['mean_psnr']:.3f}" if metrics["mean_psnr"] is not None else "n/a"
    ssim_s = f"{metrics['mean_ssim']:.4f}" if metrics["mean_ssim"] is not None else "n/a"
    msg = f"[g2_validate] step={step} mean_psnr={psnr_s} mean_ssim={ssim_s} -> {step_dir}"
    print(msg, flush=True)
    if logger:
        logger.info(msg)

    return metrics
