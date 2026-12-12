"""Layers -> every clip in config.CLIPS."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .. import config
from ..models import Clip, FindResult, Layers
from .stylize import ordered_dither


@dataclass(frozen=True)
class Pose:
    """One frame's expression; 0 = neutral."""
    lid_l: float = 0.0 # top eyelid closed, 0-1
    lid_r: float = 0.0
    happy: float = 0.0 # bottom lids raised in an arc
    slant: float = 0.0 # top lids tilted, inner corners lower
    eyes: float = 0.0 # size change, + = bigger
    smile: float = 0.0 # corners up (+) or down (-)
    jaw: float = 0.0 # opens downward
    look_x: float = 0.0 # pupils, -1 left .. 1 right
    look_y: float = 0.0 # -1 up .. 1 down
    shift: float = 0.0 # whole sprite sideways, px


def _ramp(n: int, peak: float = 1.0) -> list[float]:
    """One in-between, then hold: at ~2.5 fps few strong poses read best."""
    return [peak * (0.6 if i == 0 else 1.0) for i in range(n)]


def poses(clip: str, n: int) -> list[Pose]:
    r = _ramp(n)
    if clip == "idle":
        rest, glance = Pose(), Pose(look_x=0.8)
        return ([rest, rest, glance, Pose(look_x=0.8, smile=0.15)] + [rest] * n)[:n]
    if clip == "blink":
        return [Pose(lid_l=v, lid_r=v) for v in ([0.6, 1.0, 0.4] + [0.0] * n)[:n]]
    if clip == "happy":
        return [Pose(happy=0.7 * v, smile=v) for v in r]
    if clip == "surprised":
        return [Pose(eyes=0.25 * v, jaw=0.9 * v, look_y=-0.4 * v) for v in r]
    if clip == "angry":
        return [Pose(lid_l=0.2 * v, lid_r=0.2 * v, slant=v, smile=-0.8 * v) for v in r]
    if clip == "annoyed":
        return [Pose(lid_l=0.5 * v, lid_r=0.5 * v, smile=-0.3 * v, look_x=-0.8 * v) for v in r]
    if clip == "talk":
        return [Pose(jaw=j) for j in ([0.0, 0.8, 0.2, 0.9, 0.1, 0.6] * n)[:n]]
    if clip == "wink":
        return [Pose(lid_r=v, smile=0.5) for v in ([0.5, 1.0, 1.0, 0.3] + [0.0] * n)[:n]]
    if clip == "jolt":
        return [Pose(shift=s * config.SPRITE_SCALE, eyes=0.2) for s in ([8, -8, 5, -2] + [0] * n)[:n]]
    raise ValueError(f"no poses for clip {clip!r}")


# --- frame rendering ---------------------------------------------------------
_YY, _XX = np.mgrid[0:config.SPRITE_H, 0:config.SPRITE_W].astype(np.float32)
JAW_MARGIN_PX = 4 * config.SPRITE_SCALE # min gap between an open mouth and the card's bottom


def _bbox(m: np.ndarray) -> tuple[float, float, float, float]:
    """Center x, center y, half width, half height."""
    ys, xs = np.where(m)
    return ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2,
            max(1.0, (xs.max() - xs.min()) / 2), max(1.0, (ys.max() - ys.min()) / 2))


def _feature_field(name: str, m: np.ndarray, pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    """Sampling offsets (dx, dy) that move one feature for this pose."""
    dx = np.zeros_like(_XX)
    dy = np.zeros_like(_YY)
    if not m.any():
        return dx, dy
    cx, cy, hw, hh = _bbox(m)
    if name.startswith("eye") and pose.eyes:
        s = 1 + pose.eyes
        dx += (_XX - cx) * (1 / s - 1)
        dy += (_YY - cy) * (1 / s - 1)
    if name == "mouth" and (pose.smile or pose.jaw):
        u = np.clip((_XX - cx) / hw, -1.2, 1.2)
        # bend scales with width: using height distorts small round and tall mouths
        dy += pose.smile * min(hh, 0.35 * hw) * 0.9 * (u ** 2 - 0.35)
        top = cy - hh
        room = max(0.0, config.SPRITE_H - JAW_MARGIN_PX - (cy + hh))
        stretch = min(1 + 0.7 * pose.jaw, 1 + room / (2 * hh))
        dy += (_YY - top) * (1 / stretch - 1)
    return dx, dy


def _frame_field(pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    dx = np.full_like(_XX, -pose.shift)
    return dx, np.zeros_like(_YY)


def _look(eye: np.ndarray, pupil: np.ndarray, pose: Pose) -> tuple[float, float]:
    """Pupil offset (x, y px), kept inside the eye."""
    ex, ey, ehw, ehh = _bbox(eye)
    px, py, phw, phh = _bbox(pupil)
    to = lambda v, c, room, p: float(abs(v) * (c + np.sign(v) * 0.85 * max(room, 0) - p))
    return to(pose.look_x, ex, ehw - phw, px), to(pose.look_y, ey, ehh - phh, py)


def _remap(img: np.ndarray, dx: np.ndarray, dy: np.ndarray, fill: float | None,
           interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Sample img at (x + dx, y + dy). fill None = repeat the edge."""
    mode = cv2.BORDER_REPLICATE if fill is None else cv2.BORDER_CONSTANT
    return cv2.remap(img.astype(np.float32), _XX + dx, _YY + dy, interp,
                     borderMode=mode, borderValue=0.0 if fill is None else fill)


LID_LINE_PX = max(1, round(config.SPRITE_SCALE)) # whole px, or the line flickers between frames
MIN_OPEN_PX = round(3 * config.SPRITE_SCALE) ** 2 # smaller open bits of an eye count as covered (area)


def _lids(eye: np.ndarray, top: float, bottom: float, slant: float,
          inner_side: int) -> tuple[np.ndarray, np.ndarray]:
    """(covered, line) masks. covered shows the card; line is the lid edge, absent on a shut eye."""
    none = np.zeros(eye.shape, bool)
    if not eye.any() or (top <= 0 and bottom <= 0 and slant <= 0):
        return none, none
    cx, cy, hw, hh = _bbox(eye)
    u = np.clip((_XX[0] - cx) / hw, -1, 1)
    y0, y1 = cy - hh, cy + hh
    reach = min(2 * hh, 1.6 * hw) # tall eyes: lids move by width, not height
    top_on, bot_on = top > 0 or slant > 0, bottom > 0
    edge_top = y0 + 2 * hh * top + slant * reach * 0.45 * (1 + inner_side * u)
    edge_bot = y1 - reach * bottom * (0.55 + 0.45 * (1 - u ** 2))
    covered = eye & (((_YY < edge_top) & top_on) | ((_YY > edge_bot) & bot_on))
    n, labels, stats, _ = cv2.connectedComponentsWithStats((eye & ~covered).astype(np.uint8),
                                                           connectivity=8)
    sliver = np.zeros(n, bool)
    sliver[1:] = stats[1:, cv2.CC_STAT_AREA] < MIN_OPEN_PX
    covered |= sliver[labels]

    cols = eye.any(axis=0)
    first = np.argmax(eye, axis=0)
    last = eye.shape[0] - 1 - np.argmax(eye[::-1], axis=0)
    rows = np.arange(eye.shape[0])[:, None]
    lp = LID_LINE_PX
    line = none.copy()
    if top_on:
        start = np.ceil(edge_top)
        line |= (rows >= start) & (rows < start + lp) & (cols & (start > first) & (start <= last))
    if bot_on:
        end = np.floor(edge_bot)
        line |= (rows <= end) & (rows > end - lp) & (cols & (end < last) & (end >= first))
    return covered, line & eye & ~covered


def render(layers: Layers, pose: Pose) -> np.ndarray:
    """One 1-bit frame, True = black."""
    tone = layers.tone.copy()
    moved, fields = {}, {}
    for name, m in layers.features.items():
        fields[name] = _feature_field(name, m, pose)
        moved[name] = _remap(m, *fields[name], 0.0) > 0.5
    lids = {name: _lids(moved[name], lid, pose.happy, pose.slant, inner)
            for name, inner, lid in (("eye_l", 1, pose.lid_l), ("eye_r", -1, pose.lid_r))
            if name in moved}
    # all rims go under every fill, so one never cuts into a neighbour
    rim = np.zeros(tone.shape, bool)
    for name, shape in moved.items():
        if layers.light.get(name, True):
            open_ = shape & ~lids[name][0] if name in lids else shape
            rim |= cv2.dilate(open_.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    tone[rim] = 0.0
    for name, shape in moved.items():
        dx, dy = fields[name]
        light = layers.light.get(name, True)
        fill = layers.fills.get(name)
        tone[shape] = (_remap(fill, dx, dy, None, cv2.INTER_NEAREST)[shape] if fill is not None
                       else (1.0 if light else 0.0))
        if name in layers.pupils:
            ox, oy = _look(layers.features[name], layers.pupils[name], pose)
            pupil = _remap(layers.pupils[name], dx - ox, dy - oy, 0.0) > 0.5
            tone[pupil & shape] = 0.0 if light else 1.0
    for covered, line in lids.values():
        tone[covered] = layers.tone[covered]
        tone[line] = 0.0
    if pose.shift:
        tone = _remap(tone, *_frame_field(pose), layers.lid_tone, cv2.INTER_NEAREST)
    o = layers.outline_px
    if o > 0:
        tone[:o], tone[-o:], tone[:, :o], tone[:, -o:] = 0.0, 0.0, 0.0, 0.0
    return ordered_dither(tone)


def animate(layers: Layers, found: FindResult) -> dict[str, Clip]:
    return {name: Clip(name, tuple(render(layers, p) for p in poses(name, n)))
            for name, n in config.CLIPS.items()}


def contact_sheet(clips: dict[str, Clip], out_dir: Path) -> Path:
    """contact_sheet.png: middle frame of each clip, labelled."""
    cols, pad, label = 5, 8, 18
    tiles = []
    for name, clip in clips.items():
        f = clip.frames[len(clip.frames) // 2]
        tile = cv2.copyMakeBorder(np.where(f, 0, 255).astype(np.uint8), label, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(tile, name, (pad, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "contact_sheet.png"
    cv2.imwrite(str(path), cv2.resize(sheet, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    return path
