#!/usr/bin/env python3
"""Reconstruct dDPC / iDPC from predicted DPCDir + material scalars.

Phase 0 placeholder: confirm reconstruction formula with simulation team before
using eval metrics that depend on this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def load_grayscale(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32)
    return arr / 255.0


def reconstruct_fields(
    dpc_dir_png: str | Path,
    scalars: dict[str, float],
) -> dict[str, Any]:
    """Return reconstructed field maps from normalized DPCDir + scalars.

    TODO: replace stub logic with simulation-consistent formulas once confirmed.
    Current stub:
      - denormalized DPC magnitude proxy = dpc_dir * DPC_Mmax
      - dDPC / iDPC placeholders scale GT-like PNG magnitudes by predicted Cmax/Max
    """
    dpc_dir = load_grayscale(dpc_dir_png)
    dpc_mag = dpc_dir * float(scalars["DPC_Mmax"])
    ddpc = dpc_mag * float(scalars["dDPC_Cmax"])
    idpc = dpc_mag * float(scalars["iDPC_Max"])
    return {
        "dpc_mag": dpc_mag,
        "ddpc": ddpc,
        "idpc": idpc,
        "note": "stub reconstruction — replace with confirmed physics",
    }
