"""Personality: 100 points, round(80 * object_confidence) from claude, the rest from the photo.

energy: saturation      warmth: warm vs cool hues     boldness: feature contrast
mischief: edge density  patience: eye roundness

Writes traits.json.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from .. import config
from ..models import TRAIT_NAMES, Draft, Masks, Render, Traits

MEASURE_PX = 600 # longer side of the copy that is measured
FULL_SATURATION = 0.6 # mean saturation for maximum energy
GREY_SATURATION = 0.25 # below this, hue counts proportionally less
BUSY_EDGES = 0.12 # share of edge pixels for maximum mischief


def claude_share(object_confidence: float) -> int:
    p = min(max(object_confidence, 0.0), 1.0)
    return round(config.CLAUDE_TRAIT_MAX * p)


def split_points(scores: dict[str, float], total: int) -> Traits:
    """Split `total` in proportion to the scores (largest remainder, exact sum)."""
    weights = {n: max(scores.get(n, 0.0), 0.0) for n in TRAIT_NAMES}
    s = sum(weights.values())
    if s == 0:
        weights, s = {n: 1.0 for n in TRAIT_NAMES}, float(len(TRAIT_NAMES))
    exact = {n: total * w / s for n, w in weights.items()}
    points = {n: int(v) for n, v in exact.items()}
    leftover = total - sum(points.values())
    for n in sorted(TRAIT_NAMES, key=lambda n: exact[n] - points[n], reverse=True)[:leftover]:
        points[n] += 1
    return Traits(**points)


def _roundness(m: np.ndarray) -> float:
    """4 pi area / perimeter^2: 1 = circle."""
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.5
    c = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(c, True)
    return float(min(1.0, 4 * np.pi * cv2.contourArea(c) / max(perimeter ** 2, 1e-6)))


def image_scores(image: np.ndarray, masks: Masks) -> dict[str, float]:
    """0-1 score per trait, measured inside the object's box."""
    s = min(1.0, MEASURE_PX / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    size = (small.shape[1], small.shape[0])
    shrink = lambda m: cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    body = shrink(masks.body)
    feats = {n: shrink(m) for n, m in masks.features.items()}
    if not body.any():
        return {n: 0.5 for n in TRAIT_NAMES}

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, sat = hsv[..., 0][body].astype(np.float32), hsv[..., 1][body] / 255.0
    warm = float(sat[(hue < 25) | (hue >= 160)].sum()) # opencv hue is 0-180
    cool = float(sat[(hue >= 85) & (hue < 140)].sum())
    colourful = min(1.0, float(sat.mean()) / GREY_SATURATION)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    surface = float(np.median(gray[body]))
    contrasts = [abs(float(gray[m].mean()) - surface) / 128 for m in feats.values() if m.any()]
    edges = cv2.Canny(gray.astype(np.uint8), 60, 140) > 0
    eyes = [_roundness(m) for n, m in feats.items() if n.startswith("eye") and m.any()]

    return {
        "energy": min(1.0, float(sat.mean()) / FULL_SATURATION),
        "warmth": 0.5 + 0.5 * colourful * (warm - cool) / max(warm + cool, 1e-6),
        "boldness": min(1.0, float(np.mean(contrasts))) if contrasts else 0.5,
        "mischief": min(1.0, float(edges[body].mean()) / BUSY_EDGES),
        "patience": float(np.mean(eyes)) if eyes else 0.5,
    }


def final_traits(claude_traits: Traits, object_confidence: float,
                 scores: dict[str, float]) -> tuple[Traits, Traits]:
    """(claude's points, the image's points); together they sum to 100."""
    c = claude_share(object_confidence)
    mine = split_points({n: getattr(claude_traits, n) for n in TRAIT_NAMES}, c)
    return mine, split_points(scores, config.TOTAL_TRAIT_POINTS - c)


def run(draft: Draft, render: Render) -> None:
    scores = image_scores(draft.image, draft.masks)
    from_claude, from_image = final_traits(draft.found.claude_traits,
                                           draft.found.object_confidence, scores)
    draft.traits = from_claude + from_image
    if draft.out:
        as_dict = lambda t: {n: getattr(t, n) for n in TRAIT_NAMES}
        (draft.out / "traits.json").write_text(json.dumps({
            "traits": as_dict(draft.traits), "from_claude": as_dict(from_claude),
            "from_image": as_dict(from_image), "image_scores": scores}, indent=2))
