#!/usr/bin/env python3
"""Parse U2 Z_Orientation strings from CSV into integer lists."""

from __future__ import annotations

import re

ORIENTATION_RE = re.compile(r"^\[(.*)\]$")


def parse_z_orientation(value: str) -> list[int]:
    """Convert CSV Z_Orientation like ``[0 0 1]`` or ``[1 -1 0 0]`` to int list."""
    text = value.strip()
    if not text:
        raise ValueError("empty Z_Orientation")

    m = ORIENTATION_RE.match(text)
    if not m:
        raise ValueError(f"invalid Z_Orientation format: {value!r}")

    inner = m.group(1).strip()
    if not inner:
        raise ValueError(f"empty orientation vector: {value!r}")

    parts = inner.split()
    try:
        vec = [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"non-integer orientation values: {value!r}") from exc

    if len(vec) not in (3, 4):
        raise ValueError(f"expected 3 or 4 indices, got {len(vec)} in {value!r}")
    return vec


def orientation_angle_deg(a: list[int], b: list[int]) -> float | None:
    """Angle in degrees between two Miller index directions (same dimension)."""
    if len(a) != len(b):
        return None
    import math

    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return None
    cos_theta = max(-1.0, min(1.0, dot / (na * nb)))
    return math.degrees(math.acos(cos_theta))
