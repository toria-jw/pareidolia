"""Files on disk.

capture: data/captures/<timestamp>/ with photo.jpg + find.json
sample:  data/samples/<name>.jpg + <name>.json (hand labels)
"""
from __future__ import annotations

import json
from dataclasses import asdict, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import config
from .models import Clip, Ellipse, FindResult, Masks
from .stages.stylize import Params


def new_capture_dir(name: str | None = None) -> Path:
    d = config.CAPTURES_DIR / (name or datetime.now().strftime("%Y%m%d-%H%M%S"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_capture(path: Path) -> bool:
    return path.is_dir() and (path / "photo.jpg").exists() and (path / "find.json").exists()


def is_sample(path: Path) -> bool:
    return path.is_file() and path.with_suffix(".json").exists()


def captures() -> list[Path]:
    """Newest first."""
    if not config.CAPTURES_DIR.exists():
        return []
    return [p for p in sorted(config.CAPTURES_DIR.iterdir(), reverse=True) if is_capture(p)]


def samples() -> list[Path]:
    return sorted(p for p in config.SAMPLES_DIR.glob("*.jpg") if is_sample(p))


def load_image(photo: Path) -> np.ndarray:
    """BGR, exif rotation applied."""
    img = cv2.imread(str(photo))
    if img is None:
        raise FileNotFoundError(photo)
    return img


def load_sample(photo: Path) -> tuple[np.ndarray, FindResult, dict[str, Ellipse],
                                      dict[str, list[list[int]]]]:
    """Image, find result, ellipse hints, detail strokes.

    <name>.json: "find" (find.schema.json shape), "ellipses" {name: [cx, cy, rx, ry]},
    optional "strokes" {name: [[x1, y1, x2, y2, width], ...]}; all in photo px.
    """
    labels = json.loads(photo.with_suffix(".json").read_text())
    hints = {n: Ellipse(*v) for n, v in labels["ellipses"].items()}
    return load_image(photo), FindResult.from_dict(labels["find"]), hints, labels.get("strokes", {})


def read_find(capture_dir: Path) -> FindResult:
    d = json.loads((capture_dir / "find.json").read_text())
    if "claude_traits" in d: # older captures
        for f in d["features"]:
            f["x"], f["y"] = f["point"]["x"], f["point"]["y"]
            f["kind"] = str(f["kind"]).split(".")[-1].lower()
        d["traits"] = d.pop("claude_traits")
        d["details"] = [{"name": x["name"], **x["box"]} for x in d.get("details", [])]
    return FindResult.from_dict(d)


def load_capture(capture_dir: Path) -> tuple[np.ndarray, FindResult, dict[str, Ellipse]]:
    from .pipeline import hints_from

    found = read_find(capture_dir)
    return load_image(capture_dir / "photo.jpg"), found, hints_from(found)


def load_any(path: Path) -> tuple[np.ndarray, FindResult, dict[str, Ellipse],
                                  dict[str, list[list[int]]]]:
    if path.is_dir():
        return (*load_capture(path), {})
    return load_sample(path)


def save_params(params: Params, capture_dir: Path) -> None:
    (capture_dir / "params.json").write_text(json.dumps(asdict(params), indent=2))


def read_params(capture_dir: Path) -> Params | None:
    """Saved stylize settings, or None. Unknown names are ignored."""
    path = capture_dir / "params.json"
    if not path.exists():
        return None
    defaults = Params()
    known = {f.name for f in fields(Params)}
    saved: dict[str, Any] = {k: tuple(v) if isinstance(getattr(defaults, k), tuple) else v
                             for k, v in json.loads(path.read_text()).items() if k in known}
    return replace(defaults, **saved)


MASK_COLORS = [(0, 0, 255), (0, 200, 0), (255, 120, 0), (200, 0, 200)]


def save_masks_view(image: np.ndarray, masks: Masks, out: Path) -> Path:
    """masks.jpg: body outlined, features tinted."""
    view = image.copy()
    cv2.drawContours(view, cv2.findContours(masks.body.astype(np.uint8), cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 255, 0), 6)
    for m, c in zip(masks.features.values(), MASK_COLORS):
        view[m] = (0.5 * view[m] + 0.5 * np.array(c)).astype(np.uint8)
    s = 1000 / max(view.shape[:2])
    path = out / "masks.jpg"
    cv2.imwrite(str(path), cv2.resize(view, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    return path


def _label(img: np.ndarray, text: str, at: tuple[int, int]) -> None:
    for color, width in (((0, 0, 0), 3), ((0, 255, 255), 1)):
        cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, width, cv2.LINE_AA)


def with_grid(image: np.ndarray, capture_dir: Path, max_px: int = 1200) -> Path:
    """Save photo.jpg + grid.jpg. Grid labels are in original photo px, so claude's coordinates need no conversion."""
    cv2.imwrite(str(capture_dir / "photo.jpg"), image)
    h, w = image.shape[:2]
    s = min(1.0, max_px / max(h, w))
    view = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    step = max(h, w) // 10
    for x in range(0, w, step):
        X = int(x * s)
        cv2.line(view, (X, 0), (X, view.shape[0]), (0, 0, 255), 1)
        _label(view, str(x), (X + 3, 16))
    for y in range(0, h, step):
        Y = int(y * s)
        cv2.line(view, (0, Y), (view.shape[1], Y), (255, 160, 0), 1)
        _label(view, str(y), (3, Y + 16))
    path = capture_dir / "grid.jpg"
    cv2.imwrite(str(path), view)
    return path


def save_preview(found: FindResult, clips: dict[str, Clip], out: Path) -> Path:
    """Save contact_sheet.png + face.gif; returns the gif."""
    from PIL import Image, ImageDraw

    from .screen import place, render_eink
    from .stages.animate import contact_sheet

    contact_sheet(clips, out)
    frames = []
    for name, clip in clips.items():
        for f in clip.frames:
            screen = Image.fromarray(cv2.cvtColor(render_eink(place(f)), cv2.COLOR_BGR2RGB))
            ImageDraw.Draw(screen).text((8, 6), f"{found.name}: {name}", fill=(120, 120, 120))
            frames.append(screen)
    path = out / "face.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=int(config.FRAME_INTERVAL_S * 1000), loop=0)
    return path
