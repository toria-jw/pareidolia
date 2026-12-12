"""Can these masks make a readable face?"""
from __future__ import annotations

import numpy as np

from ..models import Masks

MAX_EYE_RATIO = 5.0 # max area ratio between the eyes
MAX_FEATURE_SHARE = 0.5 # max share of the body one feature may cover


def _touches_edge(m: np.ndarray) -> bool:
    return bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())


def problems(masks: Masks) -> list[str]:
    """Reasons the masks fail; empty = ok."""
    out = []
    f = masks.features
    if "eye_l" not in f or "eye_r" not in f:
        out.append("needs two eyes")
    body_area = masks.body.sum()
    for name, m in f.items():
        if not m.any():
            out.append(f"{name} is empty")
        elif _touches_edge(m):
            out.append(f"{name} touches the photo edge")
        elif m.sum() > MAX_FEATURE_SHARE * body_area:
            out.append(f"{name} covers most of the body")
    if "eye_l" in f and "eye_r" in f and f["eye_l"].any() and f["eye_r"].any():
        a, b = f["eye_l"].sum(), f["eye_r"].sum()
        if max(a, b) / min(a, b) > MAX_EYE_RATIO:
            out.append("eyes differ too much in size")
    return out
