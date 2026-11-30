#!/usr/bin/env python3
"""Single-GPU U3 bbox coordinate validation from a saved VLM checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import yaml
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

RELEASE_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("UNISTEM_DATA_ROOT", RELEASE_ROOT / "data"))
CONFIG_DIR = Path(os.environ.get("UNISTEM_CONFIG_DIR", RELEASE_ROOT / "code" / "configs"))

from data.data_utils import add_special_tokens
from data.transforms import ImageTransform
from modeling.bagel import (
    Bagel,
    BagelConfig,
    Qwen2ForCausalLM,
    Qwen2Config,
    SiglipVisionConfig,
    SiglipVisionModel,
)
from modeling.qwen2 import Qwen2Tokenizer

from u1_validate import VLMInferencer
from u3_coord_validate import validate_manifest


def load_bagel_vlm(model_path: str, ckpt_path: str, *, device: str = "cuda"):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for U3 coordinate validation")
    torch.cuda.set_device(0)

    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
    llm_config.layer_module = "Qwen2MoTDecoderLayer"
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    language_model = Qwen2ForCausalLM(llm_config)
    language_model.init_moe()

    vit_config = SiglipVisionConfig.from_json_file(
        os.path.join(model_path, "vit_config.json")
    )
    vit_config.rope = False
    vit_config.num_hidden_layers -= 1
    vit_model = SiglipVisionModel(vit_config)
    vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    config = BagelConfig(
        visual_gen=False,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
    )
    model = Bagel(language_model, vit_model, config)

    state = load_ckpt_state(ckpt_path)
    state.pop("latent_pos_embed.pos_embed", None)
    state.pop("vit_pos_embed.pos_embed", None)
    model.load_state_dict(state, strict=False)
    del state  # drop the host copy before the bf16/device move; peak RAM matters at 8-way concurrency
    dev = torch.device(device)
    model.to(device=dev, dtype=torch.bfloat16).eval()
    return model


def build_vit_transform(yaml_config: str) -> ImageTransform:
    with open(yaml_config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    args = cfg["vlm_sft"]["image_transform_args"]
    return ImageTransform(
        max_image_size=args["max_image_size"],
        min_image_size=args["min_image_size"],
        image_stride=args["image_stride"],
        max_pixels=args["max_pixels"],
    )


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
    p = argparse.ArgumentParser(description="U3 offline bbox coordinate validation.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--model_path",
        default=os.environ.get("MODEL_PATH", ""),
        help="BAGEL base model directory (llm_config.json, vit_config.json, ae.safetensors).",
    )
    p.add_argument("--manifest", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument(
        "--center_threshold_px",
        type=float,
        default=20.0,
        help="Primary match threshold: max L2 (px) between box centers.",
    )
    p.add_argument("--iou_threshold", type=float, default=0.5, help="Secondary IoU metric.")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--save_vis_max", type=int, default=10)
    p.add_argument("--max_gen_length", type=int, default=1024)
    p.add_argument(
        "--images_dir",
        default=str(DATA_ROOT / "u3_dislocation" / "images"),
    )
    p.add_argument(
        "--dataset_config",
        default=str(CONFIG_DIR / "sem_u3_dislocation.yaml"),
    )
    args = p.parse_args()

    ckpt_path = args.checkpoint  # file or dir; load_ckpt_state resolves

    model = load_bagel_vlm(args.model_path, ckpt_path)
    tokenizer = Qwen2Tokenizer.from_pretrained(args.model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
    vit_transform = build_vit_transform(args.dataset_config)

    inferencer = VLMInferencer(
        model,
        None,
        tokenizer,
        vit_transform,
        vit_transform,
        new_token_ids,
        device=next(model.parameters()).device,
    )

    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)

    metrics = validate_manifest(
        inferencer,
        manifest,
        Path(args.output_dir),
        center_threshold_px=args.center_threshold_px,
        iou_threshold=args.iou_threshold,
        max_samples=args.max_samples,
        save_vis_max=args.save_vis_max,
        images_dir=Path(args.images_dir),
        max_gen_length=args.max_gen_length,
    )
    print(
        f"U3 coord val: P={metrics['precision']:.4f} "
        f"R={metrics['recall']:.4f} F1={metrics['f1']:.4f} "
        f"(n={metrics['num_samples']}, IoU@{args.iou_threshold})"
    )


if __name__ == "__main__":
    main()
