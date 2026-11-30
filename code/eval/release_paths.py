#!/usr/bin/env python3
"""Path resolution helpers for the UniSTEM release package.

The released benchmark manifests store every image path *relative to the
release data root* (``<release>/data``) so that the package is fully
relocatable.  This module turns such a relative path into an absolute one.

Resolution order
----------------
1. Absolute paths are returned untouched (so manifests produced by the
   original internal pipeline keep working).
2. Relative paths are resolved against, in order:
     * ``$UNISTEM_DATA_ROOT`` (explicit override)
     * ``<release>/data``  (auto-detected from this file's location)
     * the current working directory

Nothing else in the release imports a hard-coded absolute path.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# --------------------------------------------------------------------------- #
# Task naming
# --------------------------------------------------------------------------- #
# Paper task names are canonical and used throughout the release; the directory
# prefixes below are what the scripts create on disk.
#
#   paper   release dir prefix   task
#   G1      g1_u4_s              DPC field reconstruction (generation)
#   U4      g1_u4_s              Scalar parameters            (understanding)
#   G2      g2_s                 Image denoising              (generation)
#   U1      u1                   Vacancy point defects        (understanding)
#   U2      u2_s                 Structure and chemistry      (understanding)
#   U3      u3                   Dislocation / boxes          (understanding)
#
# G1 and U4 are two heads of the same model pass, so they share a prefix.
TASK_NAMES = (
    ("G1", "g1_u4_s", "DPC field reconstruction (generation)"),
    ("U4", "g1_u4_s", "Scalar parameters (understanding)"),
    ("G2", "g2_s", "Image denoising (generation)"),
    ("U1", "u1", "Vacancy point defects (understanding)"),
    ("U2", "u2_s", "Structure and chemistry (understanding)"),
    ("U3", "u3", "Dislocation and coordinate boxes (understanding)"),
)

PAPER_TASKS = {paper: {"dir_prefix": pre, "title": title} for paper, pre, title in TASK_NAMES}

# Historic identifiers (used by internal tables and by the metric JSON keys).
LEGACY_TASKS = {
    "a1": "G1",
    "a1_field": "G1",
    "a1_scalar": "U4",
    "a2": "G2",
    "a2_denoise_full": "G2",
    "b1": "U1",
    "b1_vacancy": "U1",
    "b2_4": "U2",
    "b24": "U2",
    "b5": "U3",
    "b5_dislocation_vlm": "U3",
    # current release identifiers (summary keys / metric stems)
    "g1_u4": "G1",
    "g2": "G2",
    "u2": "U2",
}


# Legacy directory prefixes written by earlier internal revisions of this
# release (a1_s3, a2_s1, b24_s1, b1, b5).  paper_task() checks them after the
# current prefixes so that old result dumps keep decoding.
LEGACY_DIR_PREFIXES = (
    ("a1_s", "G1"),
    ("a2_s", "G2"),
    ("b24_s", "U2"),
    ("b1", "U1"),
    ("b5", "U3"),
)


def paper_task(name: str) -> str:
    """Map a task identifier to its paper name (``G1``, ``U4``, ...).

    Accepts a paper name, a legacy metric key, or an output directory name such
    as ``g1_u4_s0``.  Unknown names are returned unchanged.
    """
    if name in PAPER_TASKS:
        return name
    if name in LEGACY_TASKS:
        return LEGACY_TASKS[name]
    stem = re.sub(r"_s\d+$", "", name)
    for paper, pre, _ in TASK_NAMES:
        if stem == pre.rstrip("_") or name.startswith(pre):
            return paper
    for pre, paper in LEGACY_DIR_PREFIXES:
        if name.startswith(pre):
            return paper
    return name


def task_table() -> str:
    """Human-readable ``paper name <- release dir`` legend for script banners."""
    return "\n".join(
        f"  {paper:<3} {pre:<7} {title}" for paper, pre, title in TASK_NAMES
    )


def release_root() -> Path:
    """Root of the release package (the directory that contains ``code/``)."""
    return Path(__file__).resolve().parents[2]


def default_data_root() -> Path:
    """Data root used when ``$UNISTEM_DATA_ROOT`` is not set."""
    env = os.environ.get("UNISTEM_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return release_root() / "data"


def resolve(path: str | os.PathLike | None, data_root: str | os.PathLike | None = None) -> Path:
    """Resolve a manifest image path to an absolute path.

    Relative paths are anchored on ``data_root`` (or ``default_data_root()``).
    """
    if path is None:
        return Path("")
    p = Path(str(path)).expanduser()
    if p.is_absolute():
        return p
    base = Path(data_root).expanduser().resolve() if data_root else default_data_root()
    return base / p


def resolve_item(item: dict, keys, data_root: str | os.PathLike | None = None) -> dict:
    """Return a shallow copy of ``item`` with ``keys`` resolved to absolute paths."""
    out = dict(item)
    for k in keys:
        if out.get(k):
            out[k] = str(resolve(out[k], data_root))
    return out