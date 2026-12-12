"""Ellipse hints + box -> masks, using grabcut (falls back to region growing)."""
from __future__ import annotations

import cv2
import numpy as np

from ..models import Ellipse, FindResult, Masks

GC_SIZE = 160 # grabcut runs on a crop shrunk to this size
GC_ROUNDS = 5
DIFF_FROM_BODY = 30 # gray levels a feature must differ from its surroundings
SEARCH = 1.6 # search radius, x the ellipse's longer radius
LEAK_SHARE = 0.25 # touching more of the search edge than this = leaked
CUT = 0.4 # 0.5 = halfway between feature and surface color; lower = tighter
NOTCH = 0.3 # fill gaps narrower than this share of the feature's width
PAIR_MATCH = 0.8 # similar eyes overlapping less than this get the better one's shape
PAIR_SIZE = 1.1 # eye hints within this size ratio count as similar
PAIR_SOLID = 0.85 # only eyes at least this convex are matched
SOLID = 0.9 # features at least this convex are replaced by their hull


def segment(image: np.ndarray, found: FindResult,
            hints: dict[str, Ellipse] | None = None,
            stroke_hints: dict[str, list[list[int]]] | None = None) -> Masks:
    if hints is None:
        raise NotImplementedError("SAM segmentation not built yet; pass hand-labelled hints")
    h, w = image.shape[:2]
    body = np.zeros((h, w), bool)
    b = found.object_box
    if b is None:
        raise ValueError("object_box needed for the body mask")
    body[max(b.y, 0):b.y + b.h, max(b.x, 0):b.x + b.w] = True

    features = {name: _clean(_grabcut(image, e) & body, max(3, min(e.rx, e.ry) // 8))
                for name, e in hints.items()}
    _match_eyes(features, hints)
    details = {}
    for name, strokes in (stroke_hints or {}).items():
        m = np.zeros((h, w), np.uint8)
        for x1, y1, x2, y2, width in strokes:
            cv2.line(m, (x1, y1), (x2, y2), 1, width)
        details[name] = m.astype(bool) & body
    return Masks(body=body, features=features, details=details)


def _crop(m: np.ndarray) -> np.ndarray:
    ys, xs = np.where(m)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two cropped shapes with centers aligned."""
    h, w = max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1])
    pad = lambda m: np.pad(m, (((h - m.shape[0]) // 2, h - m.shape[0] - (h - m.shape[0]) // 2),
                               ((w - m.shape[1]) // 2, w - m.shape[1] - (w - m.shape[1]) // 2)))
    a, b = pad(a), pad(b)
    return float((a & b).sum() / max((a | b).sum(), 1))


def _solidity(m: np.ndarray) -> float:
    c = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
            key=cv2.contourArea)
    return cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1)


def _match_eyes(features: dict[str, np.ndarray], hints: dict[str, Ellipse]) -> None:
    """If similar eyes were segmented unevenly, replace the worse with the better, mirrored.
    Better = area closer to its ellipse.
    """
    if not ("eye_l" in features and "eye_r" in features):
        return
    m, e = features, hints
    if not (m["eye_l"].any() and m["eye_r"].any()):
        return
    similar = lambda a, b: max(a, b) <= PAIR_SIZE * min(a, b)
    if not (similar(e["eye_l"].rx, e["eye_r"].rx) and similar(e["eye_l"].ry, e["eye_r"].ry)):
        return
    if min(_solidity(m["eye_l"]), _solidity(m["eye_r"])) < PAIR_SOLID:
        return
    a, b = _crop(m["eye_l"]), _crop(m["eye_r"])
    if _overlap(a, b[:, ::-1]) >= PAIR_MATCH:
        return
    miss = lambda n: abs(m[n].sum() / (np.pi * e[n].rx * e[n].ry) - 1)
    good, bad = ("eye_l", "eye_r") if miss("eye_l") <= miss("eye_r") else ("eye_r", "eye_l")
    shape = _crop(m[good])[:, ::-1]
    ys, xs = np.where(m[good])
    off_x = -((xs.min() + xs.max()) / 2 - e[good].cx) # mirrored
    off_y = (ys.min() + ys.max()) / 2 - e[good].cy
    cx, cy = e[bad].cx + off_x, e[bad].cy + off_y
    h, w = m[bad].shape
    y0, x0 = int(round(cy - shape.shape[0] / 2)), int(round(cx - shape.shape[1] / 2))
    out = np.zeros((h, w), bool)
    sy0, sx0 = max(0, -y0), max(0, -x0)
    y1, x1 = min(h, y0 + shape.shape[0]), min(w, x0 + shape.shape[1])
    out[max(y0, 0):y1, max(x0, 0):x1] = shape[sy0:sy0 + y1 - max(y0, 0), sx0:sx0 + x1 - max(x0, 0)]
    m[bad] = out


def _clean(mask: np.ndarray, k: int) -> np.ndarray:
    """Largest piece only, holes filled, edges smoothed."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    if contours:
        c = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [c], -1, 1, -1)
        _fill_notches(filled, c)
    blur = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), k / 3)
    return blur > 0.5


def _fill_notches(filled: np.ndarray, contour: np.ndarray) -> None:
    _, _, w, h = cv2.boundingRect(contour)
    d = int(NOTCH * min(w, h)) | 1 # must be odd
    if d < 3:
        return
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    pad = d
    big = cv2.copyMakeBorder(filled, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    closed = cv2.morphologyEx(big, cv2.MORPH_CLOSE, disk)[pad:-pad, pad:-pad]
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 1, -1)
    if contours:
        c = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        if cv2.contourArea(c) >= SOLID * cv2.contourArea(hull):
            cv2.drawContours(filled, [hull], -1, 1, -1)


def _ellipse(shape: tuple[int, int], e: Ellipse, scale: float) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (e.cx, e.cy), (max(1, int(e.rx * scale)), max(1, int(e.ry * scale))),
                0, 0, 360, 1, -1)
    return m.astype(bool)


def _grabcut(image: np.ndarray, e: Ellipse) -> np.ndarray:
    """Seeds: core = feature, ellipse = probably feature, search circle = probably surface."""
    h, w = image.shape[:2]
    r = int(SEARCH * max(e.rx, e.ry))
    x0, y0, x1, y1 = max(e.cx - r, 0), max(e.cy - r, 0), min(e.cx + r, w), min(e.cy + r, h)
    s = min(1.0, GC_SIZE / max(x1 - x0, y1 - y0))
    small = cv2.resize(image[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    at = lambda k: _ellipse(small.shape[:2], Ellipse(int((e.cx - x0) * s), int((e.cy - y0) * s),
                            max(1, int(e.rx * s)), max(1, int(e.ry * s))), k)
    seed = np.full(small.shape[:2], cv2.GC_BGD, np.uint8)
    seed[_ellipse(small.shape[:2], Ellipse(int((e.cx - x0) * s), int((e.cy - y0) * s),
                                           int(r * s * 0.9), int(r * s * 0.9)), 1.0)] = cv2.GC_PR_BGD
    seed[at(1.1)] = cv2.GC_PR_FGD
    seed[at(0.3)] = cv2.GC_FGD
    try:
        cv2.grabCut(small, seed, (0, 0, 1, 1), np.zeros((1, 65)), np.zeros((1, 65)), GC_ROUNDS,
                    cv2.GC_INIT_WITH_MASK)
    except cv2.error: # e.g. a one-color crop
        return _grow(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), e)
    fg = ((seed == cv2.GC_FGD) | (seed == cv2.GC_PR_FGD)).astype(np.float32)
    out = np.zeros((h, w), bool)
    out[y0:y1, x0:x1] = cv2.resize(fg, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > 0.5
    return out if out.any() else _grow(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), e)


def _grow(gray: np.ndarray, e: Ellipse) -> np.ndarray:
    """Connected pixels around the center that look more like it than the surface."""
    h, w = gray.shape
    g = cv2.GaussianBlur(gray, (0, 0), max(1.0, min(e.rx, e.ry) / 15)).astype(np.float32)
    core = _ellipse((h, w), e, 0.4)
    r = int(SEARCH * max(e.rx, e.ry))
    window = _ellipse((h, w), Ellipse(e.cx, e.cy, r, r), 1.0)
    ring = _ellipse((h, w), e, 2.2) & ~_ellipse((h, w), e, 1.5)
    inside, outside = float(np.median(g[core])), float(np.median(g[ring]))
    if abs(inside - outside) < DIFF_FROM_BODY: # too faint: use the ellipse
        return _ellipse((h, w), e, 1.0)

    cut = inside + CUT * (outside - inside)
    like = window & ((g < cut) if inside < outside else (g > cut))
    n, labels = cv2.connectedComponents(like.astype(np.uint8))
    hits = np.bincount(np.asarray(labels[core & like], np.intp), minlength=n)
    hits[0] = 0
    if hits.max() == 0:
        return _ellipse((h, w), e, 1.0)
    grown = labels == hits.argmax()

    edge = window & ~cv2.erode(window.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if (grown & edge).sum() > LEAK_SHARE * edge.sum(): # leaked
        return _ellipse((h, w), e, 1.0) & like
    return grown
