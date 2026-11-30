#!/usr/bin/env python3
"""Single-GPU G2 denoise validation from a saved ema/model safetensors checkpoint."""

from __future__ import annotations

import argparse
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

from g2_validate import _validate_rank0


def load_bagel(
    model_path: str,
    ckpt_path: str,
    *,
    visual_und: bool = True,
    device: str = "cuda",
):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for G2 validation")
    torch.cuda.set_device(0)

    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
    llm_config.layer_module = "Qwen2MoTDecoderLayer"
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    language_model = Qwen2ForCausalLM(llm_config)
    language_model.init_moe()
    vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))

    vit_model = None
    vit_config = None
    if visual_und:
        vit_config = SiglipVisionConfig.from_json_file(
            os.path.join(model_path, "vit_config.json")
        )
        vit_config.rope = False
        vit_config.num_hidden_layers -= 1
        vit_model = SiglipVisionModel(vit_config)
        vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    config = BagelConfig(
        visual_gen=True,
        visual_und=visual_und,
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


def main():
    p = argparse.ArgumentParser(description="G2 offline validation (zero-shot / few-shot).")
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--model_path",
        default=os.environ.get("MODEL_PATH", ""),
        help="BAGEL base model directory (llm_config.json, vit_config.json, ae.safetensors).",
    )
    p.add_argument("--manifest", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--profile", choices=["app", "sft"], default="sft")
    p.add_argument("--gen_only_model", action="store_true")
    p.add_argument("--num_shots", type=int, default=0)
    p.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Cap the number of samples (smoke testing); the manifest is sliced on disk.",
    )
    args = p.parse_args()

    manifest_path = args.manifest
    if args.max_samples is not None and args.max_samples > 0:
        import json

        rows = json.loads(Path(manifest_path).read_text())
        head = rows[: args.max_samples]
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        manifest_path = str(Path(args.output_dir) / "_manifest_head.json")
        Path(manifest_path).write_text(json.dumps(head, indent=2))
        print(f"[g2] capped manifest to {len(head)} of {len(rows)} samples")

    ckpt_path = args.checkpoint  # file or dir; load_ckpt_state resolves

    visual_und = not args.gen_only_model
    model, vae_model = load_bagel(args.model_path, ckpt_path, visual_und=visual_und)
    tokenizer = Qwen2Tokenizer.from_pretrained(args.model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    _validate_rank0(
        step=args.step,
        ema_model=model,
        vae_model=vae_model,
        tokenizer=tokenizer,
        new_token_ids=new_token_ids,
        manifest_path=manifest_path,
        output_dir=args.output_dir,
        inference_profile=args.profile,
        num_shots=args.num_shots,
        logger=None,
    )


if __name__ == "__main__":
    main()
