#!/usr/bin/env python3
"""End-to-end chain evaluation data preparation for SEM-MLLM.

Chain under test
----------------
    noisy EM image  --(G2 denoise)-->  restored image
                    --(G1+U4 DPC gen)-->   normalized DPC field image
                    --(G1+U4 VLM)     -->   sigma_p / sigma_n / DPC_Mmax / ...
    restored image  --(U1 VLM)     -->   vacancy coordinates
    restored image  --(U2 VLM)   -->   structure + chemical formula

Nothing in the model code is changed: every existing validator reads image
paths out of its manifest, so a chain is assembled purely by rewriting
manifests that point at the restored PNGs produced by the denoiser.

Conditions reported for every downstream task
---------------------------------------------
    clean   : the clean reference image            (upper bound / oracle)
    noisy   : the noisy image, no denoising        (do-nothing baseline)
    den     : the denoised image                   (the actual chain)

Sub-commands
------------
    g1_u4-prepare    G2 manifests + G1+U4 clean/noisy manifests (official noise)
    g1_u4-denoised   G1+U4 "den" manifests from an G2 output directory
    vlm-prepare   G2 + U1/U2 clean/noisy manifests (synthesised noise)
    vlm-denoised  U1/U2 "den" manifests from an G2 output directory
    summary       aggregate every metrics.json under an output tree

Noise
-----
G1+U4 (and therefore the G2 denoiser evaluation) uses the *official* noisy
PNGs shipped with the release, so the denoiser sees exactly the distribution
it was trained on.

U1 / U2 have no released noisy counterpart, so noise is synthesised with
the documented model:

    lambda(r) = s^2 * I(r) / I_max
    K(r)      ~ Poisson(lambda(r))
    I_noisy   = (I_max / s^2) * K(r)

applied on the grey-mapped PNG (I = png/255), then re-mapped by the noisy
image's own min/max, exactly like the released PNGs.  Peak-pixel SNR is s.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

G2_VAL_RAW = "g2_denoise/val_raw"
G1_U4_MANIFEST = "g1_u4_field/val_manifest_local.json"
TASK_MANIFESTS = {
    "u1": ("u1_vacancy/val_manifest_quick.json", "u1_vacancy/images"),
    "u2_structure": ("u2_structure/splits/val_manifest_quick.json", "u2_structure/images"),
}


# --------------------------------------------------------------------------- #
# image helpers
# --------------------------------------------------------------------------- #
def centre_crop(im: Image.Image, size: int) -> Image.Image:
    """Centre crop to size x size, upscaling first if the image is too small."""
    w, h = im.size
    if w < size or h < size:
        k = size / float(min(w, h))
        im = im.resize(
            (max(size, int(round(w * k))), max(size, int(round(h * k)))),
            Image.BICUBIC,
        )
        w, h = im.size
    left = (w - size) // 2
    top = (h - size) // 2
    return im.crop((left, top, left + size, top + size))


def to_gray(im: Image.Image) -> Image.Image:
    return im.convert("L") if im.mode != "L" else im


def poisson_noise(src: Path, dst: Path, snr: float, seed: int) -> None:
    """Documented release noise model, applied on the grey-mapped PNG."""
    a = np.asarray(to_gray(Image.open(src)), dtype=np.float64) / 255.0
    imax = float(a.max())
    if imax <= 0:
        to_gray(Image.open(src)).save(dst)
        return
    lam = (snr * snr) * (a / imax)
    rng = np.random.default_rng(seed)
    k = rng.poisson(lam).astype(np.float64)
    noisy = (imax / (snr * snr)) * k
    lo, hi = float(noisy.min()), float(noisy.max())
    out = (noisy - lo) / (hi - lo) if hi > lo else np.zeros_like(noisy)
    Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8)).save(dst)


def stable_seed(text: str, snr: float) -> int:
    h = 0
    for ch in f"{text}|{snr}":
        h = (h * 131 + ord(ch)) & 0x7FFFFFFF
    return h


# --------------------------------------------------------------------------- #
# io helpers
# --------------------------------------------------------------------------- #
def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"[chain] wrote {path} ({len(obj) if isinstance(obj, list) else '-'} entries)")


def downsample_first(seq: list[dict], n: int | None) -> list[dict]:
    return seq if not n or n <= 0 or n >= len(seq) else seq[:n]


A2_PROMPT = "Restore this low-SNR electron microscopy image to a high-SNR, structurally faithful image."


def a2_label(item: dict[str, Any], idx: int = 0) -> str:
    """Exactly g2_validate._sample_label: <sample_id>_<MODE>_snr<snr>."""
    sid = str(item.get("sample_id", f"{idx:02d}"))
    mode = str(item.get("mode", "UNK")).upper()
    snr = str(item.get("snr", "unk"))
    return f"{sid}_{mode}_snr{snr}"


def find_pred(a2_out: Path, item: dict[str, Any], fallback: dict[str, Path]) -> Path | None:
    """Restored PNG written by g2_validate for this manifest item."""
    lab = str(item.get("a2_label") or a2_label(item))
    p = a2_out / f"{lab}_pred.png"
    if p.is_file():
        return p
    return fallback.get(lab)


def write_pred_index(a2_out: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for p in sorted(a2_out.glob("**/*_pred.png")):
        index[p.name[: -len("_pred.png")]] = p
    return index


# --------------------------------------------------------------------------- #
# g1_u4-prepare
# --------------------------------------------------------------------------- #
def cmd_a1_prepare(args: argparse.Namespace) -> None:
    proc = Path(args.data_root)
    out = Path(args.out)
    raw = proc / G2_VAL_RAW
    (out / "images").mkdir(parents=True, exist_ok=True)

    items = load_json(Path(args.g1_u4_manifest) if args.g1_u4_manifest else proc / G1_U4_MANIFEST)
    snrs = [int(s) for s in re.split(r"[,\s]+", args.snrs) if s]

    picked: list[dict] = []
    for it in items:
        sid, mode = str(it["sample_id"]), str(it["mode"])
        orig = raw / "A2Original_Images" / mode / f"A1_{sid}_Orig_{mode}.png"
        if not orig.is_file():
            continue
        noisy = {
            s: raw / f"A2Images_SNR_{s}" / mode / f"A1_{sid}_SNR_{s}_{mode}.png"
            for s in snrs
        }
        if not all(p.is_file() for p in noisy.values()):
            continue
        picked.append({"item": it, "sid": sid, "mode": mode, "orig": orig, "noisy": noisy})

    picked.sort(key=lambda r: (int(r["sid"]) if r["sid"].isdigit() else 0, r["mode"]))
    picked = downsample_first(picked, args.max_samples)
    if not picked:
        raise SystemExit("[chain] no (G1+U4, G2) overlap found - check --data-root")

    a2_man: dict[int, list[dict]] = {s: [] for s in snrs}
    a1_clean: dict[int, list[dict]] = {s: [] for s in snrs}
    a1_noisy: dict[int, list[dict]] = {s: [] for s in snrs}

    for r in picked:
        sid, mode = r["sid"], r["mode"]
        stem = f"{sid}_{mode}"
        clean_png = out / "images" / f"{stem}_clean.png"
        if not clean_png.is_file():
            centre_crop(to_gray(Image.open(r["orig"])), args.crop).save(clean_png)
        for s in snrs:
            noisy_png = out / "images" / f"{stem}_noisy_snr{s}.png"
            if not noisy_png.is_file():
                centre_crop(to_gray(Image.open(r["noisy"][s])), args.crop).save(noisy_png)

            a2_man[s].append(
                {
                    "sample_id": sid,
                    "mode": mode,
                    "snr": s,
                    "noisy": str(r["noisy"][s]),
                    "clean": str(r["orig"]),
                    "prompt": A2_PROMPT,
                }
            )
            for cond, png in (("clean", clean_png), ("noisy", noisy_png)):
                e = dict(r["item"])
                e["stem"] = str(png)
                e["image"] = str(png)
                # full-size G2 original: the restored PNG is at that geometry,
                # so the "den" crop lands on the same pixels as "clean"/"noisy"
                e["source_image"] = str(r["orig"])
                e["a1_image"] = r["item"].get("stem")
                e["condition"] = cond
                e["snr"] = s
                e["chain_sample_id"] = stem
                e["a2_label"] = a2_label(a2_man[s][-1])
                (a1_clean if cond == "clean" else a1_noisy)[s].append(e)

    for s in snrs:
        dump_json(out / "manifests" / f"g2_snr{s}.json", a2_man[s])
        dump_json(out / "manifests" / f"g1_u4_snr{s}_clean.json", a1_clean[s])
        dump_json(out / "manifests" / f"g1_u4_snr{s}_noisy.json", a1_noisy[s])

    print(f"[chain] g1_u4 chain samples = {len(picked)} (x4 modes), snrs = {snrs}")
    print(f"[chain] crops (256 default) written to {out / 'images'}")


# --------------------------------------------------------------------------- #
# g1_u4-denoised
# --------------------------------------------------------------------------- #
def cmd_a1_denoised(args: argparse.Namespace) -> None:
    out = Path(args.out)
    src_manifest = load_json(Path(args.manifest))
    index = write_pred_index(Path(args.a2_out))
    (out / "images").mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    missing = 0
    for e in src_manifest:
        stem = e.get("chain_sample_id") or f"{e.get('sample_id')}_{e.get('mode')}"
        pred = find_pred(Path(args.a2_out), e, index)
        src = Path(e.get("source_image") or e["stem"])
        if pred is None or not src.is_file():
            missing += 1
            continue
        with Image.open(src) as im:
            native = im.size
        with Image.open(pred) as im:
            restored = im.convert("RGB").resize(native, Image.BICUBIC)
        png = out / "images" / f"{stem}_den_snr{args.snr}.png"
        centre_crop(to_gray(restored), args.crop).save(png)

        d = dict(e)
        d["stem"] = str(png)
        d["image"] = str(png)
        d["condition"] = "den"
        d["denoised_from"] = str(pred)
        rows.append(d)

    if missing:
        print(f"[chain] WARNING {missing} samples had no restored image")
    if not rows:
        raise SystemExit(f"[chain] no restored images found under {args.a2_out}")
    dump_json(Path(args.out_manifest), rows)


# --------------------------------------------------------------------------- #
# vlm-prepare
# --------------------------------------------------------------------------- #
def cmd_vlm_prepare(args: argparse.Namespace) -> None:
    proc = Path(args.data_root)
    out = Path(args.out)
    task = args.task
    man_rel, img_rel = TASK_MANIFESTS[task]
    items = load_json(Path(args.manifest) if args.manifest else proc / man_rel)
    images_dir = Path(args.images_dir) if args.images_dir else proc / img_rel
    snrs = [int(s) for s in re.split(r"[,\s]+", args.snrs) if s]
    items = downsample_first(items, args.max_samples)

    (out / "images").mkdir(parents=True, exist_ok=True)
    a2_man = {s: [] for s in snrs}
    dq = {s: {"clean": [], "noisy": []} for s in snrs}

    kept = 0
    for idx, it in enumerate(items):
        src = None
        if it.get("image_src") and Path(it["image_src"]).is_file():
            src = Path(it["image_src"])
        if src is None:
            cand = images_dir / str(it["image"])
            if cand.is_file():
                src = cand
        if src is None:
            print(f"[chain] skip {task}[{idx}] - image not found ({it.get('image')})")
            continue
        kept += 1
        stem = f"{task}_{idx:03d}"
        clean_png = out / "images" / f"{stem}_clean.png"
        if not clean_png.is_file():
            # achromatic RGBA in the release -> plain grey keeps all conditions alike
            to_gray(Image.open(src)).save(clean_png)

        for s in snrs:
            noisy_png = out / "images" / f"{stem}_noisy_snr{s}.png"
            if not noisy_png.is_file():
                poisson_noise(src, noisy_png, s, stable_seed(stem, s))
            a2_man[s].append(
                {
                    "sample_id": stem,
                    "mode": task,
                    "snr": s,
                    "noisy": str(noisy_png),
                    "clean": str(clean_png),
                    "prompt": A2_PROMPT,
                }
            )
            for cond, png in (("clean", clean_png), ("noisy", noisy_png)):
                d = dict(it)
                d["image"] = png.name
                d["image_src"] = str(png)
                d["source_image_src"] = str(src)
                d["condition"] = cond
                d["snr"] = s
                d["chain_sample_id"] = stem
                d["a2_label"] = a2_label(a2_man[s][-1])
                dq[s][cond].append(d)

    if not kept:
        raise SystemExit(f"[chain] no usable {task} images found")
    for s in snrs:
        dump_json(out / "manifests" / f"{task}_g2_snr{s}.json", a2_man[s])
        dump_json(out / "manifests" / f"{task}_snr{s}_clean.json", dq[s]["clean"])
        dump_json(out / "manifests" / f"{task}_snr{s}_noisy.json", dq[s]["noisy"])
    print(f"[chain] {task}: {kept} samples, snrs={snrs}")


# --------------------------------------------------------------------------- #
# vlm-denoised
# --------------------------------------------------------------------------- #
def cmd_vlm_denoised(args: argparse.Namespace) -> None:
    out = Path(args.out)
    src_manifest = load_json(Path(args.manifest))
    index = write_pred_index(Path(args.a2_out))
    (out / "images").mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    missing = 0
    for e in src_manifest:
        stem = e.get("chain_sample_id") or f"{args.task}_{e.get('sample_id')}"
        pred = find_pred(Path(args.a2_out), e, index)
        src = Path(e.get("source_image_src") or e.get("image_src") or e["image"])
        if pred is None:
            missing += 1
            continue
        with Image.open(src) as im:
            native = im.size
        with Image.open(pred) as im:
            restored = im.convert("RGB").resize(native, Image.BICUBIC)
        png = out / "images" / f"{stem}_den_snr{args.snr}.png"
        to_gray(restored).save(png)
        d = dict(e)
        d["image"] = png.name
        d["image_src"] = str(png)
        d["condition"] = "den"
        d["denoised_from"] = str(pred)
        rows.append(d)

    if missing:
        print(f"[chain] WARNING {missing} samples had no restored image")
    if not rows:
        raise SystemExit(f"[chain] no restored images found under {args.a2_out}")
    dump_json(Path(args.out_manifest), rows)


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #
SCALARS_OF_INTEREST = (
    "mean_psnr",
    "mean_ssim",
    "mean_psnr_noisy_baseline",
    "mean_dpc_ssim",
    "mean_dpc_psnr",
    "json_parse_rate",
    "formula_exact_rate",
    "formula_exact",
    "json_parse",
    "f1",
    "precision",
    "recall",
    "mean_abs",
    "threshold_px",
    "num_samples",
    "samples",
)


def run_key(rel: str) -> tuple:
    """Order rows for the markdown table: task, snr, condition (clean/noisy/den)."""
    parts = rel.split("/")
    task = parts[0] if len(parts) > 1 else ""
    name = parts[-1]
    m = re.search(r"snr(\d+)", name)
    snr = int(m.group(1)) if m else 0
    cond = 0
    for i, c in enumerate(("clean", "noisy", "den", "pred", "g2")):
        if name.endswith(c) or f"_{c}" in name:
            cond = i
            break
    task_order = {"g1_u4": 0, "u1": 1, "u2_structure": 2, "g2": 3}
    return (task_order.get(task.split("_")[0], 9), snr, cond, rel)


def cmd_summary(args: argparse.Namespace) -> None:
    root = Path(args.out)
    runs: dict[str, dict[str, Any]] = {}
    for p in sorted(root.glob("**/metrics.json")):
        rel = p.parent.relative_to(root).as_posix()
        m = load_json(p)
        flat: dict[str, Any] = {}
        for k in SCALARS_OF_INTEREST:
            v = m.get(k)
            if isinstance(v, (int, float)):
                flat[k] = round(float(v), 6)
        for k, v in (m.get("scalar_log10_mae") or {}).items():
            if isinstance(v, (int, float)):
                flat[f"log10mae_{k}"] = round(float(v), 6)
        for k, v in (m.get("count_error") or {}).items():
            if isinstance(v, (int, float)):
                flat[f"count_{k}"] = round(float(v), 6)
        runs[rel] = flat

    dump_json(root / "chain_summary.json", runs)

    hdr = ["run", "n", "psnr", "ssim", "dpc_ssim", "dpc_psnr", "formula", "f1", "sig_p", "sig_n"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for rel, f in sorted(runs.items(), key=lambda kv: run_key(kv[0])):
        def g(*names: str) -> str:
            for n in names:
                if n in f:
                    return f"{f[n]:.4g}"
            return "-"

        lines.append(
            "| "
            + " | ".join(
                [
                    rel,
                    g("num_samples", "samples"),
                    g("mean_psnr"),
                    g("mean_ssim"),
                    g("mean_dpc_ssim"),
                    g("mean_dpc_psnr"),
                    g("formula_exact_rate", "formula_exact"),
                    g("f1"),
                    g("log10mae_sigma_p"),
                    g("log10mae_sigma_n"),
                ]
            )
            + " |"
        )
    print("\n".join(lines))
    if args.markdown:
        Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[chain] wrote {args.markdown}")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--data-root",
        default=os.environ.get(
            "SEM_DATA_ROOT",
            os.environ.get(
                "UNISTEM_DATA_ROOT",
                str(Path(__file__).resolve().parents[2] / "data"),
            ),
        ),
    )
    ap.add_argument("--out", required=True, help="chain workspace directory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("g1_u4-prepare")
    p.add_argument("--snrs", default="2,10")
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--g1_u4-manifest", default=None)
    p.add_argument("--max-samples", type=int, default=None)
    p.set_defaults(func=cmd_a1_prepare)

    p = sub.add_parser("g1_u4-denoised")
    p.add_argument("--snr", type=int, required=True)
    p.add_argument("--g2-out", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-manifest", required=True)
    p.add_argument("--crop", type=int, default=256)
    p.set_defaults(func=cmd_a1_denoised)

    p = sub.add_parser("vlm-prepare")
    p.add_argument("--task", choices=sorted(TASK_MANIFESTS), required=True)
    p.add_argument("--snrs", default="5,10")
    p.add_argument("--manifest", default=None)
    p.add_argument("--images-dir", default=None)
    p.add_argument("--max-samples", type=int, default=None)
    p.set_defaults(func=cmd_vlm_prepare)

    p = sub.add_parser("vlm-denoised")
    p.add_argument("--task", choices=sorted(TASK_MANIFESTS), required=True)
    p.add_argument("--snr", type=int, required=True)
    p.add_argument("--g2-out", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-manifest", required=True)
    p.set_defaults(func=cmd_vlm_denoised)

    p = sub.add_parser("summary")
    p.add_argument("--markdown", default=None)
    p.set_defaults(func=cmd_summary)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()