#!/usr/bin/env python3
"""Materialise the *released* (sampled) benchmark from the internal dataset.

The CVPR supplementary archive is capped at 200 MB, which is far below the
size of the full evaluation set (tens of GB of 256x256 PNGs).  We therefore
ship a deterministic **sub-sample** of every task family together with the
*complete* evaluation code.  Every metric in ``code/metrics`` is recomputed
from per-sample ground truth / prediction pairs, so a sub-sample changes only
the confidence interval -- not the definition of any number in the paper.

The output directory mirrors the layout of the internal ``data/processed``
tree so that every released script works unchanged::

    <out>/g1_u4_field/val_manifest_local.json          + images/ dpcdir/
    <out>/g2_denoise/val_manifest_local.json   + val_raw/...
    <out>/u1_vacancy/val_manifest_quick.json        + images/
    <out>/u2_structure/splits/val_manifest_quick.json       + images/
    <out>/u3_dislocation/val_manifest.json      + images/

All image paths inside the emitted manifests are **relative to <out>**, which
the released validators resolve through ``code/eval/release_paths.py``
(override with ``$UNISTEM_DATA_ROOT``).

Usage (on the internal cluster)::

    python code/tools/sample_benchmark.py \
        --src-root /path/to/bench_full \
        --out-root <release>/data
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

PNG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MIN_BYTES = 1024  # a handful of zero/truncated files exist in the internal tree


def usable(path: Path | str | None) -> bool:
    """True when ``path`` is a real, non-truncated image file."""
    if not path:
        return False
    p = Path(str(path))
    try:
        return p.is_file() and p.stat().st_size >= MIN_BYTES
    except OSError:
        return False


# --------------------------------------------------------------------------- #
# copying with de-duplication + byte accounting
# --------------------------------------------------------------------------- #
class Copier:
    """Copy source files into the release tree, de-duplicating by source path."""

    def __init__(self, src_root: Path, out_root: Path, dry_run: bool = False):
        self.src_root = src_root.resolve()
        self.out_root = out_root.resolve()
        self.dry_run = dry_run
        self.seen: dict[Path, str] = {}
        self.total_bytes = 0
        self.n_files = 0

    def rel(self, dst: Path) -> str:
        return dst.resolve().relative_to(self.out_root).as_posix()

    def place(self, src: Path, dst: Path) -> str:
        """Copy ``src`` to ``dst`` and return the release-relative posix path."""
        src = Path(src)
        if not src.is_file():
            raise FileNotFoundError(f"missing source asset: {src}")
        key = src.resolve()
        if key in self.seen:
            return self.seen[key]
        size = key.stat().st_size
        if not self.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(key, dst)  # copy2 follows symlinks -> dereferences U3 links
        rel = self.rel(dst)
        self.seen[key] = rel
        self.total_bytes += size
        self.n_files += 1
        return rel


def _pick(rng: random.Random, items: list, n: int) -> list:
    items = sorted(items, key=lambda x: json.dumps(x, sort_keys=True, default=str))
    if n is None or n >= len(items):
        return items
    return sorted(rng.sample(items, n), key=lambda x: json.dumps(x, sort_keys=True, default=str))


def _pick_prefer(rng: random.Random, pool: list, prefer, n: int) -> list:
    """Pick ``n`` items, preferring ids in ``prefer`` before topping up.

    The G1+U4 and G2 manifests mostly address disjoint sample ids, but the coupled
    chain (``chain_e2e_build.py g1_u4-prepare``) needs G1+U4 ids that also have G2
    raw images.  Taking the intersection first, then filling from the remainder,
    keeps the chain runnable without shrinking either task's sample.
    """
    prefer = set(prefer or ())
    hot = [x for x in pool if x in prefer]
    cold = [x for x in pool if x not in prefer]
    chosen = _pick(rng, hot, min(n, len(hot)))
    rest = n - len(chosen)
    if rest > 0:
        chosen += _pick(rng, cold, rest)
    return chosen


def _rel_to_src(path: Path, src_root: Path) -> Path | None:
    try:
        return Path(path).resolve().relative_to(src_root)
    except (ValueError, OSError):
        return None


# --------------------------------------------------------------------------- #
# G1+U4  DPC field reconstruction + material scalars
# --------------------------------------------------------------------------- #
def sample_a1(
    cp: Copier, src_root: Path, rng: random.Random, n_ids: int, prefer_ids=None,
) -> tuple[list, dict]:
    manifest_path = src_root / "g1_u4_field" / "val_manifest_local.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id: dict[str, list] = defaultdict(list)
    for e in entries:
        by_id[str(e["sample_id"])].append(e)
    complete = []
    for sid, es in by_id.items():
        modes = {e.get("mode") for e in es}
        if len(modes) >= 4 and all(usable(e.get("stem")) and usable(e.get("dpc_dir")) for e in es):
            complete.append(sid)
    chosen = _pick_prefer(rng, complete, prefer_ids, n_ids)

    out_entries = []
    stats = {
        "source_entries": len(entries),
        "source_ids": len(by_id),
        "complete_ids": len(complete),
        "chain_capable_ids": len([s for s in complete if prefer_ids and s in set(prefer_ids)]),
    }
    for sid in chosen:
        for e in by_id[sid]:
            new = dict(e)
            for key in ("stem", "dpc_dir"):
                src = Path(e[key])
                if not src.is_absolute():
                    src = src_root / src
                sub = _rel_to_src(src, src_root) or Path("g1_u4_field") / key.replace("stem", "images") / src.name
                new[key] = cp.place(src, cp.out_root / sub)
            # dDPC / iDPC may be stored as bare basenames next to the DPCDir file
            for key in ("ddpc", "idpc"):
                if not e.get(key):
                    continue
                cand = Path(e[key])
                if not cand.is_absolute():
                    cand = (src_root / "g1_u4_field" / "dpcdir" / cand.name)
                if not cand.is_file():
                    alt = Path(e["dpc_dir"]).parent / Path(e[key]).name
                    alt2 = src_root / "g1_u4_field" / "dpcdir" / Path(e[key]).name
                    cand = alt if alt.is_file() else alt2
                if cand.is_file():
                    new[key] = cp.place(cand, cp.out_root / "g1_u4_field" / "dpcdir" / cand.name)
                else:
                    new[key] = None
            out_entries.append(new)
    stats.update(kept_ids=len(chosen), kept_entries=len(out_entries))
    return out_entries, stats


# --------------------------------------------------------------------------- #
# G2  denoising generation
# --------------------------------------------------------------------------- #
def sample_a2(
    cp: Copier, src_root: Path, rng: random.Random, n_ids: int, snrs: list[int],
    keep_ids: set[str] | None = None,
) -> tuple[list, dict]:
    manifest_path = src_root / "g2_denoise" / "splits" / "val_manifest_local.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id: dict[str, list] = defaultdict(list)
    for e in entries:
        if not (usable(e.get("noisy")) and usable(e.get("clean"))):
            continue
        if int(e["snr"]) not in snrs:
            continue
        by_id[str(e["sample_id"])].append(e)
    pool = sorted(by_id)
    inter = [s for s in pool if keep_ids and s in set(keep_ids)]
    chosen = _pick_prefer(rng, pool, inter, n_ids)

    out_entries = []
    for sid in chosen:
        for e in by_id[sid]:
            new = dict(e)
            for key in ("noisy", "clean"):
                src = Path(e[key])
                if not src.is_absolute():
                    src = src_root / src
                sub = _rel_to_src(src, src_root) or Path("g2_denoise") / "val_raw" / src.parent.name / src.name
                new[key] = cp.place(src, cp.out_root / sub)
            out_entries.append(new)
    stats = {
        "source_entries": len(entries),
        "source_ids": len(by_id),
        "overlap_with_g1_u4_ids": len(inter),
        "kept_ids": len(chosen),
        "kept_entries": len(out_entries),
        "snrs": sorted(snrs),
    }
    return out_entries, stats


# --------------------------------------------------------------------------- #
# U1 / U2 / U3  VLM-side tasks (image + text prompt)
# --------------------------------------------------------------------------- #
def a2_pool_ids(src_root: Path, snrs) -> set[str]:
    """G2 ids that have usable noisy+clean images for *every* requested SNR.

    G1+U4 and G2 mainly address different sample ids; ``chain_e2e_build.py
    g1_u4-prepare`` nonetheless needs G1+U4 ids that also have G2 raw images, so this
    set is fed back into the G1+U4 selector as a preference.
    """
    p = src_root / "g2_denoise" / "splits" / "val_manifest_local.json"
    need = {int(s) for s in snrs}
    have: dict[str, set] = defaultdict(set)
    for e in json.loads(p.read_text(encoding="utf-8")):
        s = int(e["snr"])
        if s not in need:
            continue

        def _ok(v):
            if not v:
                return False
            q = Path(v)
            return usable(q if q.is_absolute() else src_root / q)

        if _ok(e.get("noisy")) and _ok(e.get("clean")):
            have[str(e["sample_id"])].add(s)
    return {sid for sid, got in have.items() if need <= got}


def sample_vlm_task(
    cp: Copier,
    src_root: Path,
    rng: random.Random,
    *,
    manifest_rel: str,
    images_rel: str,
    n: int,
    rekey: str = "image",
) -> tuple[list, dict]:
    """Sample a VLM task; images land in ``images_rel`` and ``image`` is rewritten.

    ``image_src`` is cleared so the released validators fall back to
    ``--images_dir / item["image"]`` (see ``u1_validate.py``).
    """
    manifest_path = src_root / manifest_rel
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    pool = []
    for e in entries:
        name = Path(str(e[rekey]))
        src = Path(str(e.get("image_src") or ""))
        if not usable(src):
            src = src_root / images_rel / name
        if not usable(src):
            src = src_root / images_rel / name.name
        if usable(src):
            e = dict(e)
            e["__src"] = str(src)
            pool.append(e)
    chosen = _pick(rng, pool, n)

    out_entries = []
    for e in chosen:
        new = dict(e)
        src = Path(new.pop("__src"))
        name = Path(str(new[rekey]))
        # copy the bytes, but keep ``image`` relative to *images_dir*: the released
        # validators and metric scripts resolve ``--images_dir / item["image"]``.
        cp.place(src, cp.out_root / images_rel / name)
        new[rekey] = str(name)
        new["image_src"] = None
        if manifest_rel.startswith("u3_dislocation/"):
            # The coordinate task does not use the unreleased pure-image path.
            new.pop("pure", None)
        out_entries.append(new)
    stats = {"source_entries": len(entries), "kept_entries": len(out_entries)}
    return out_entries, stats


# --------------------------------------------------------------------------- #
def _write(path: Path, payload, dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


PATH_KEYS = {
    "g1_u4_field/val_manifest_local.json": ("stem", "dpc_dir", "ddpc", "idpc"),
    "g2_denoise/splits/val_manifest_local.json": ("noisy", "clean"),
}


def verify(out_root: Path) -> int:
    """Check that every path in every emitted manifest resolves inside out_root."""
    problems = 0
    for rel, keys in PATH_KEYS.items():
        p = out_root / rel
        if not p.is_file():
            print(f"  [verify] missing manifest {rel}")
            problems += 1
            continue
        for entry in json.loads(p.read_text(encoding="utf-8")):
            for k in keys:
                v = entry.get(k)
                if v is None:
                    continue
                if Path(str(v)).is_absolute():
                    print(f"  [verify] {rel}: {k} is absolute ({v})")
                    problems += 1
                elif not usable(out_root / v):
                    print(f"  [verify] {rel}: {k} unusable ({v})")
                    problems += 1
    for rel, (key, images_rel) in {
        "u1_vacancy/val_manifest_quick.json": ("file_source", "u1_vacancy/images"),
        "u2_structure/splits/val_manifest_quick.json": ("sample_id", "u2_structure/images"),
        "u3_dislocation/val_manifest.json": ("task_id", "u3_dislocation/images"),
    }.items():
        p = out_root / rel
        if not p.is_file():
            print(f"  [verify] missing manifest {rel}")
            problems += 1
            continue
        for entry in json.loads(p.read_text(encoding="utf-8")):
            if entry.get("image_src") is not None:
                print(f"  [verify] {rel}: image_src not cleared for {entry.get(key)}")
                problems += 1
            img = out_root / images_rel / str(entry["image"])
            if not usable(img):
                print(f"  [verify] {rel}: image unusable ({entry['image']})")
                problems += 1
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-root", default=os.environ.get("UNISTEM_SRC_ROOT", ""),
                    help="internal data/processed directory (must be given)")
    ap.add_argument("--out-root", default=str(Path(__file__).resolve().parents[2] / "data"))
    ap.add_argument("--seed", type=int, default=20250601)
    ap.add_argument("--g1-u4-ids", type=int, default=64, help="G1+U4 sample ids (x4 modes)")
    ap.add_argument("--g2-ids", type=int, default=32,
                    help="G2 sample ids; G1+U4 ids that also have G2 data are preferred first")
    ap.add_argument("--g2-snrs", default="2,5,10")
    ap.add_argument("--u1", type=int, default=500)
    ap.add_argument("--u2", dest="u2_structure", type=int, default=400)
    ap.add_argument("--u3", type=int, default=300, help="U3 has 300 val samples in total")
    ap.add_argument("--max-total-mb", type=float, default=185.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if not args.src_root:
        ap.error("--src-root (or $UNISTEM_SRC_ROOT) is required")
    src_root = Path(args.src_root).resolve()
    out_root = Path(args.out_root).resolve()
    if not src_root.is_dir():
        ap.error(f"source root does not exist: {src_root}")

    rng = random.Random(args.seed)
    cp = Copier(src_root, out_root, dry_run=args.dry_run)

    g1_u4_snrs = {int(s) for s in args.g2_snrs.split(",") if s.strip()}

    print(f"[sample] src={src_root}\n[sample] out={out_root}\n[sample] seed={args.seed}")
    plan = []

    g2_ids = a2_pool_ids(src_root, g1_u4_snrs)
    a1_entries, g1_u4_stats = sample_a1(cp, src_root, rng, args.g1_u4_ids, prefer_ids=g2_ids)
    _write(out_root / "g1_u4_field" / "val_manifest_local.json", a1_entries, args.dry_run)
    plan.append(("g1_u4_field", g1_u4_stats))

    g1_u4_ids = {str(e["sample_id"]) for e in a1_entries}
    a2_entries, g2_stats = sample_a2(cp, src_root, rng, args.g2_ids, g1_u4_snrs, keep_ids=g1_u4_ids)
    _write(out_root / "g2_denoise" / "splits" / "val_manifest_local.json", a2_entries, args.dry_run)
    plan.append(("g2_denoise", g2_stats))

    b1_entries, b1_stats = sample_vlm_task(
        cp, src_root, rng,
        manifest_rel="u1_vacancy/val_manifest.json",
        images_rel="u1_vacancy/images", n=args.u1,
    )
    _write(out_root / "u1_vacancy" / "val_manifest_quick.json", b1_entries, args.dry_run)
    plan.append(("u1_vacancy", b1_stats))

    b24_entries, u2_stats = sample_vlm_task(
        cp, src_root, rng,
        manifest_rel="u2_structure/splits/val_manifest.json",
        images_rel="u2_structure/images", n=args.u2_structure,
    )
    _write(out_root / "u2_structure" / "splits" / "val_manifest_quick.json", b24_entries, args.dry_run)
    plan.append(("u2_structure", u2_stats))

    b5_entries, b5_stats = sample_vlm_task(
        cp, src_root, rng,
        manifest_rel="u3_dislocation/val_manifest.json",
        images_rel="u3_dislocation/images", n=args.u3,
    )
    _write(out_root / "u3_dislocation" / "val_manifest.json", b5_entries, args.dry_run)
    plan.append(("u3_dislocation", b5_stats))

    print("\n=== release benchmark =========================================")
    for name, st in plan:
        kept = st.get("kept_entries", 0)
        total = st.get("source_entries", 0)
        extra = ""
        if "kept_ids" in st:
            extra = f" ids={st['kept_ids']}/{st['source_ids']}"
        if st.get("chain_capable_ids"):
            extra += f" chain_g1_u4_ids={st['chain_capable_ids']}"
        if st.get("overlap_with_g1_u4_ids") is not None:
            extra += f" a1_overlap={st['overlap_with_g1_u4_ids']}"
        print(f"  {name:<20} {kept:>5} / {total:<6} entries{extra}")
    mb = cp.total_bytes / (1024 * 1024)
    print(f"  files copied        {cp.n_files:>5}")
    print(f"  payload             {mb:8.1f} MB  (budget {args.max_total_mb:.0f} MB)")
    print("===============================================================")

    if mb > args.max_total_mb:
        print(f"[sample] ERROR: {mb:.1f} MB exceeds --max-total-mb {args.max_total_mb:.0f}", file=sys.stderr)
        return 2

    if not args.dry_run:
        bad = verify(out_root)
        if bad:
            print(f"[sample] ERROR: {bad} unusable path(s) in emitted manifests", file=sys.stderr)
            return 3
        print("[sample] verify: every referenced asset exists and is non-truncated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
