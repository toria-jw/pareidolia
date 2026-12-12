"""Photo + masks -> sprite-size layers."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .. import config
from ..models import Layers, Masks

# 8x8 bayer thresholds in (0, 1)
_BAYER = np.array([[0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26],
                   [12, 44, 4, 36, 14, 46, 6, 38], [60, 28, 52, 20, 62, 30, 54, 22],
                   [3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25],
                   [15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21]],
                  np.float32) / 64 + 1 / 128


@dataclass(frozen=True)
class Params:
    dark_cut: int = 0 # features this much brighter than the body are white
    outline_px: int = round(1 * config.SPRITE_SCALE)
    body_tone: float = 0.6 # flat card tone when shading = 0 (0 black, 1 white)
    shading: float = 0.85 # 0 = flat grey, 1 = the photo's brightness
    blur: float = 0.0075 # share of sprite width
    fill_margin_px: int = round(3 * config.SPRITE_SCALE) # card is rebuilt this far around features
    tone_range: tuple[float, float] = (0.15, 0.9)
    margin: float = 0.3 # context around eyes + mouth, share of their size
    glare: float = 0.6 # highlights above this quantile are flattened; 1 = off
    inner_ink: float = 0.45 # min contrast of marks kept inside features, 0-1; 0 = off
    marks_in_dark: bool = False # also keep light marks in black features (mostly glare)
    card_levels: int = 0 # snap card tones to this many steps; 0 = off
    pupil_share: tuple[float, float] = (0.06, 0.5) # (min, max) share of the eye's area for a pupil
    edges: float = 0.0 # share of strongest sobel edges drawn over the card; 0 = off
    detail_line_px: int = round(1 * config.SPRITE_SCALE) # outline width of named markings
    detail_lift: float = 0.12 # how much lighter markings are inside
    edge_min_px: int = round(15 * config.SPRITE_SCALE) # shorter edge lines are dropped
    edge_grain_px: float = 3.0 * config.SPRITE_SCALE # blur before edge detection
    edge_line_px: int = 2
    edge_contrast: float = 0.0 # CLAHE clip limit before edges; 0 = off
    straighten: bool = True # rotate so the eyes are level
    max_tilt: float = 35.0 # degrees; larger tilts are left alone


def ordered_dither(tone: np.ndarray) -> np.ndarray:
    """Tone 0-1 -> bool, True = black."""
    h, w = tone.shape
    th = np.tile(_BAYER, (h // 8 + 1, w // 8 + 1))[:h, :w]
    return tone < th


def _crop_box(features: dict[str, np.ndarray], margin: float) -> tuple[int, int, int, int]:
    """x0, y0, x1, y1 around the features, at the sprite's aspect ratio. May pass the photo edge."""
    ys, xs = np.where(np.logical_or.reduce(list(features.values())))
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    w = (xs.max() - xs.min()) * (1 + 2 * margin)
    h = (ys.max() - ys.min()) * (1 + 2 * margin)
    aspect = config.SPRITE_W / config.SPRITE_H
    w, h = max(w, h * aspect), max(h, w / aspect)
    return int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)


def _to_sprite(img: np.ndarray, box: tuple[int, int, int, int], fill: float | None,
               interp: int) -> np.ndarray:
    """Crop and scale to SPRITE_W x SPRITE_H. Past the photo edge: fill, or repeat the edge if None."""
    x0, y0, x1, y1 = box
    pad = max(0, -x0, -y0, x1 - img.shape[1], y1 - img.shape[0])
    if pad:
        mode = cv2.BORDER_REPLICATE if fill is None else cv2.BORDER_CONSTANT
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, mode, value=fill or 0)
    crop = img[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    if fill is None: # stretch: letterboxing would leave a dark line at the edge
        return cv2.resize(crop, (config.SPRITE_W, config.SPRITE_H), interpolation=interp)
    s = min(config.SPRITE_W / crop.shape[1], config.SPRITE_H / crop.shape[0])
    w, h = max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))
    small = cv2.resize(crop, (w, h), interpolation=interp)
    out = np.full((config.SPRITE_H, config.SPRITE_W), fill or 0, small.dtype)
    oy, ox = (config.SPRITE_H - h) // 2, (config.SPRITE_W - w) // 2
    out[oy:oy + h, ox:ox + w] = small
    return out


def _smooth_fill(img: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Weighted blur of the valid pixels, for filling holes."""
    w = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    v = cv2.GaussianBlur(np.where(valid, img, 0).astype(np.float32), (0, 0), sigma)
    return v / np.maximum(w, 1e-6)


def _thicken(m: np.ndarray) -> np.ndarray:
    """Grow features thinner than MIN_FEATURE_PX."""
    k = config.MIN_FEATURE_PX
    if m.any() and cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)).sum() == 0:
        return cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    return m


def _edge_lines(g: np.ndarray, keep: np.ndarray, face: np.ndarray, share: float,
                min_px: int, grain_px: float, line_px: int, local_contrast: float) -> np.ndarray:
    """Strongest sobel edges as thin lines, favouring those near the face."""
    if local_contrast > 0:
        clahe = cv2.createCLAHE(clipLimit=local_contrast, tileGridSize=(4, 4))
        g = clahe.apply(np.clip(g, 0, 255).astype(np.uint8)).astype(np.float32)
    soft = cv2.GaussianBlur(g, (0, 0), grain_px)
    near_face = cv2.GaussianBlur(face.astype(np.float32), (0, 0), config.SPRITE_W * 0.12)
    weight = 0.4 + 0.6 * near_face / (near_face.max() + 1e-6)
    dx = cv2.Sobel(soft, cv2.CV_32F, 1, 0) * weight
    dy = cv2.Sobel(soft, cv2.CV_32F, 0, 1) * weight
    mag = np.hypot(dx, dy)
    hi = float(np.quantile(mag[keep], 1 - share))
    lines = cv2.Canny(dx.astype(np.int16), dy.astype(np.int16), hi * 0.5, hi, L2gradient=True) > 0
    lines &= keep
    n, labels, stats, _ = cv2.connectedComponentsWithStats(lines.astype(np.uint8), connectivity=8)
    big = np.zeros(n, bool)
    big[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    lines = big[labels]
    if line_px > 1:
        lines = cv2.dilate(lines.astype(np.uint8), np.ones((line_px, line_px), np.uint8)).astype(bool)
    return lines


def _marks(g: np.ndarray, m: np.ndarray, contrast: float, light: bool) -> np.ndarray:
    """Dark marks in a light feature, or light marks in a dark one."""
    k = 2 * round(config.SPRITE_SCALE) + 1 # skip the feature's shaded edge
    inner = cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    if not inner.any() or contrast <= 0:
        return np.zeros_like(m)
    if light:
        ink = inner & (g < np.percentile(g[inner], 75) * (1 - contrast))
    else:
        base = np.percentile(g[inner], 25)
        ink = inner & (g > base + contrast * (255 - base))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 3 * config.SPRITE_SCALE ** 2
    return keep[labels]


def _pupil(marks: np.ndarray, eye: np.ndarray, share: tuple[float, float]) -> np.ndarray | None:
    """The eye's biggest mark if it is pupil-like (sized, round, central), else None."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = labels == i
    if not share[0] <= blob.sum() / eye.sum() <= share[1]:
        return None
    c = max(cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL,
                             cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    if cv2.contourArea(c) < 0.8 * max(cv2.contourArea(cv2.convexHull(c)), 1):
        return None
    _, _, bw, bh = cv2.boundingRect(c)
    if max(bw, bh) > 2.5 * min(bw, bh): # too stretched
        return None
    ys, xs = np.where(eye)
    ecx, ecy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    hw, hh = max(1, (xs.max() - xs.min()) / 2), max(1, (ys.max() - ys.min()) / 2)
    py, px = np.where(blob)
    if abs(px.mean() - ecx) > 0.6 * hw or abs(py.mean() - ecy) > 0.6 * hh:
        return None
    return blob


def eye_tilt(masks: Masks) -> float:
    """Degrees from level, + = right eye lower. 0 without two eyes."""
    f = masks.features
    if not ("eye_l" in f and "eye_r" in f and f["eye_l"].any() and f["eye_r"].any()):
        return 0.0
    def mid(m: np.ndarray) -> tuple[float, float]: # bbox center, so odd shapes don't skew it
        ys, xs = np.where(m)
        return (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    (ly, lx), (ry, rx) = mid(f["eye_l"]), mid(f["eye_r"])
    return float(np.degrees(np.arctan2(ry - ly, rx - lx)))


def straighten(image: np.ndarray, masks: Masks, max_tilt: float) -> tuple[np.ndarray, Masks]:
    angle = eye_tilt(masks)
    if abs(angle) < 1 or abs(angle) > max_tilt:
        return image, masks
    ys, xs = np.where(np.logical_or.reduce(list(masks.features.values())))
    center = (float(xs.mean()), float(ys.mean()))
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    size = (image.shape[1], image.shape[0])
    turn = lambda mk: cv2.warpAffine(mk.astype(np.uint8), m, size, flags=cv2.INTER_NEAREST) > 0
    return (cv2.warpAffine(image, m, size, borderMode=cv2.BORDER_REPLICATE),
            Masks(body=turn(masks.body),
                  features={n: turn(v) for n, v in masks.features.items()},
                  details={n: turn(v) for n, v in masks.details.items()}))


def stylize(image: np.ndarray, masks: Masks, params: Params) -> Layers:
    """card: the photo's softened brightness, filling the sprite
    features: solid black if darker than the body, else white, with their marks
    details: named markings, outlined
    """
    if params.straighten:
        image, masks = straighten(image, masks, params.max_tilt)
    box = _crop_box(masks.features, params.margin)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = _to_sprite(gray, box, None, cv2.INTER_AREA)
    feats = {n: _thicken(_to_sprite(m.astype(np.float32), box, 0.0, cv2.INTER_AREA) > 0.5)
             for n, m in masks.features.items()}

    level = float(np.median(gray[masks.body]))
    any_feature = np.logical_or.reduce(list(feats.values()))
    raw = g.copy()
    # fill the card under and around features, or they leave a ghost outline when they move
    k = 2 * params.fill_margin_px + 1
    hole = cv2.dilate(any_feature.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    g[hole] = _smooth_fill(g, ~hole, 0.06 * config.SPRITE_W)[hole]
    shade = cv2.GaussianBlur(g, (0, 0), params.blur * config.SPRITE_W) / 255
    if params.glare < 1:
        cap = float(np.quantile(shade[~any_feature], params.glare))
        shade = np.minimum(shade, cap + 0.15 * np.maximum(shade - cap, 0))
    lo, hi = params.tone_range
    photo = lo + (hi - lo) * shade
    tone = (1 - params.shading) * params.body_tone + params.shading * photo
    lid_tone = float(np.median(tone[~any_feature]))

    for m in masks.details.values():
        shape = _to_sprite(m.astype(np.float32), box, 0.0, cv2.INTER_AREA) > 0.5
        k = 2 * params.detail_line_px + 1
        inner = cv2.erode(shape.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        tone[inner] = np.clip(tone[inner] + params.detail_lift, 0, 1)
        tone[shape & ~inner & ~any_feature] = 0.0

    # no edge lines next to features or on the card border
    near = cv2.dilate(any_feature.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    keep = ~near
    keep[:3], keep[-3:], keep[:, :3], keep[:, -3:] = False, False, False, False
    if params.edges > 0:
        tone[_edge_lines(g, keep, any_feature, params.edges, params.edge_min_px,
                         params.edge_grain_px, params.edge_line_px, params.edge_contrast)] = 0.0
    if params.card_levels > 1:
        steps = params.card_levels - 1
        tone = np.round(tone * steps) / steps
        lid_tone = round(lid_tone * steps) / steps

    fills, light, pupils = {}, {}, {}
    for n, m in feats.items():
        light[n] = float(np.mean(gray[masks.features[n]])) >= level + params.dark_cut
        base = 1.0 if light[n] else 0.0
        marks = (_marks(raw, m, params.inner_ink, light[n])
                 if light[n] or params.marks_in_dark else np.zeros_like(m))
        pupil = _pupil(marks, m, params.pupil_share) if n.startswith("eye") else None
        if pupil is not None:
            pupils[n] = pupil
            marks &= ~pupil
        fill = np.full(tone.shape, base, np.float32)
        fill[marks] = 1.0 - base
        fills[n] = fill

    return Layers(tone=tone, features=feats, lid_tone=lid_tone,
                  outline_px=params.outline_px, fills=fills, light=light, pupils=pupils)
