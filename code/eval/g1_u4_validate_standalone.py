#!/usr/bin/env python3
"""Single-GPU G1+U4 dual-output validation (DPCDir image + scalar JSON)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

BAGEL_ROOT = os.environ.get("BAGEL_ROOT", "")
SEM_SCRIPTS = os.environ.get("SEM_MLLM_SCRIPTS", str(Path(__file__).resolve().parent))
if not BAGEL_ROOT:
    raise SystemExit(
        "BAGEL_ROOT is not set. Point it at the BAGEL code checkout "
        "(the directory that contains modeling/ and data/)."
    )
for p in (BAGEL_ROOT, SEM_SCRIPTS):
    if p and p not in sys.path:
        sys.path.insert(0, p)

from data.data_utils import add_special_tokens
from modeling.autoencoder import load_ae
from modeling.bagel import (
    Bagel,
    BagelConfig,
    Qwen2ForCausalLM,
    Qwen2Config,
    SiglipVisionConfig,
    SiglipVisionModel,
)
from modeling.qwen2 import Qwen2Tokenizer

from g1_u4_validate import G1U4DualInferencer, load_manifest, validate_manifest


def load_bagel_dual(model_path: str, ckpt_path: str, *, device: str = "cuda"):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for G1+U4 validation")
    torch.cuda.set_device(0)

    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
    llm_config.layer_module = "Qwen2MoTDecoderLayer"
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    language_model = Qwen2ForCausalLM(llm_config)
    language_model.init_moe()
    vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))

    vit_config = SiglipVisionConfig.from_json_file(
        os.path.join(model_path, "vit_config.json")
    )
    vit_config.rope = False
    vit_config.num_hidden_layers -= 1
    vit_model = SiglipVisionModel(vit_config)
    vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    config = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        latent_patch_size=2,
        max_latent_size=64,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        timestep_shift=3.0,
    )
    model = Bagel(language_model, vit_model, config)

    state = load_ckpt_state(ckpt_path)
    state.pop("latent_pos_embed.pos_embed", None)
    state.pop("vit_pos_embed.pos_embed", None)
    model.load_state_dict(state, strict=False)
    del state  # drop the host copy before the bf16/device move; peak RAM matters at 8-way concurrency
    dev = torch.device(device)
    model.to(device=dev, dtype=torch.bfloat16).eval()
    vae_model.to(device=dev).eval()
    return model, vae_model


def load_ckpt_state(path: str) -> dict:
    """Load checkpoint weights: a single file, a directory holding
    ema.safetensors or model.safetensors, or an HF-style sharded checkpoint
    (model-*.safetensors + model.safetensors.index.json)."""
    if os.path.isfile(path):
        return load_file(path, device="cpu")
    for name in ("ema.safetensors", "model.safetensors"):
        p = os.path.join(path, name)
        if os.path.isfile(p):
            return load_file(p, device="cpu")
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index):
        import json

        with open(index) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        state = {}
        for shard in shards:
            state.update(load_file(os.path.join(path, shard), device="cpu"))
        return state
    raise FileNotFoundError(f"no ema.safetensors, model.safetensors or shard index under {path}")

def main() -> None:
    p = argparse.ArgumentParser(description="G1+U4 offline dual-output validation.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--model_path",
        default=os.environ.get("MODEL_PATH", ""),
        help="BAGEL base model directory (llm_config.json, vit_config.json, ae.safetensors).",
    )
    p.add_argument("--manifest", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--save_vis_max", type=int, default=10)
    p.add_argument(
        "--sigma_log_space",
        action="store_true",
        help="Model predicts log10(sigma_p/n); convert for metrics.",
    )
    args = p.parse_args()

    ckpt_path = args.checkpoint  # file or dir; load_ckpt_state resolves
    model, vae_model = load_bagel_dual(args.model_path, ckpt_path)
    tokenizer = Qwen2Tokenizer.from_pretrained(args.model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    inferencer = G1U4DualInferencer(
        model=model,
        vae_model=vae_model,
        tokenizer=tokenizer,
        vae_transform=None,
        vit_transform=None,
        new_token_ids=new_token_ids,
        device=next(model.parameters()).device,
    )

    manifest = load_manifest(args.manifest)
    metrics = validate_manifest(
        inferencer,
        vae_model,
        manifest,
        Path(args.output_dir),
        max_samples=args.max_samples,
        save_vis_max=args.save_vis_max,
        sigma_log_space=args.sigma_log_space,
    )
    print(json.dumps({k: metrics[k] for k in (
        "num_samples", "mean_dpc_ssim", "mean_dpc_psnr", "json_parse_rate",
        "scalar_mae", "scalar_log10_mae", "sigma_log_space",
        "mean_recon_ddpc_ssim", "mean_recon_idpc_ssim",
    ) if k in metrics}, indent=2))


if __name__ == "__main__":
    main()
