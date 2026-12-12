from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from enum import Enum
from pathlib import Path

import numpy as np

TRAIT_NAMES = ("energy", "warmth", "boldness", "mischief", "patience")

# --- Raw events from the device (decoded packets) -------------------------------
class Button(Enum):
    CAMERA = 0
    ENCODER = 2 # push switch (id 1 is retired)
    BOARD_A = 3 # spare keys on the e-paper board
    BOARD_B = 4


@dataclass(frozen=True)
class Press:
    button: Button
    down: bool


@dataclass(frozen=True)
class Turn:
    steps: int # signed


@dataclass(frozen=True)
class Motion:
    accel_g: tuple[float, float, float]
    gyro_dps: tuple[float, float, float]


Event = Press | Turn | Motion


# --- Stimuli: what the reaction model understands (events after translation) ---
@dataclass(frozen=True)
class Poke:
    strength: float # 1.0 = encoder turn; jolts are stronger


Stimulus = Poke


# --- Personality ------------------------------------------------------------
@dataclass(frozen=True)
class Traits:
    energy: int = 0
    warmth: int = 0
    boldness: int = 0
    mischief: int = 0
    patience: int = 0

    def total(self) -> int:
        return sum(getattr(self, n) for n in TRAIT_NAMES)

    def __add__(self, other: Traits) -> Traits:
        return Traits(**{n: getattr(self, n) + getattr(other, n) for n in TRAIT_NAMES})


# --- Pipeline -----------------------------------------------------------------
@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int


class FeatureKind(Enum):
    HOLE = "hole"
    MARK = "mark"
    PROTRUSION = "protrusion"


@dataclass(frozen=True)
class Feature:
    name: str # "eye_l" | "eye_r" | "mouth" | "nose"
    point: Point
    kind: FeatureKind
    rx: int = 0 # half width / height, photo px (0 = unknown)
    ry: int = 0


@dataclass(frozen=True)
class Detail:
    """Secondary marking (e.g. an X), drawn as an outline."""
    name: str
    box: Box


@dataclass(frozen=True)
class FindResult:
    """Claude's reply. to_dict / from_dict use the find.schema.json shape."""
    is_face: bool
    face_confidence: float
    object_label: str
    object_confidence: float
    object_box: Box | None
    features: tuple[Feature, ...]
    claude_traits: Traits
    name: str
    details: tuple[Detail, ...] = ()

    def to_dict(self) -> dict:
        b = self.object_box
        return {
            "is_face": self.is_face, "face_confidence": self.face_confidence,
            "object_label": self.object_label, "object_confidence": self.object_confidence,
            "object_box": {"x": b.x, "y": b.y, "w": b.w, "h": b.h} if b else None,
            "features": [{"name": f.name, "x": f.point.x, "y": f.point.y, "rx": f.rx, "ry": f.ry,
                          "kind": f.kind.value} for f in self.features],
            "traits": {n: getattr(self.claude_traits, n) for n in TRAIT_NAMES},
            "name": self.name,
            "details": [{"name": d.name, "x": d.box.x, "y": d.box.y, "w": d.box.w, "h": d.box.h}
                        for d in self.details],
        }

    @classmethod
    def from_dict(cls, d: dict) -> FindResult:
        box = d.get("object_box")
        return cls(
            is_face=d["is_face"],
            face_confidence=d["face_confidence"],
            object_label=d["object_label"],
            object_confidence=d["object_confidence"],
            object_box=Box(**box) if box else None,
            features=tuple(Feature(f["name"], Point(f["x"], f["y"]), FeatureKind(f["kind"]),
                                   f.get("rx", 0), f.get("ry", 0))
                           for f in d["features"]),
            claude_traits=Traits(**d["traits"]),
            name=d["name"],
            details=tuple(Detail(x["name"], Box(x["x"], x["y"], x["w"], x["h"]))
                          for x in d.get("details", [])),
        )


@dataclass(frozen=True)
class Ellipse:
    """Feature area in photo px."""
    cx: int
    cy: int
    rx: int
    ry: int


@dataclass(frozen=True)
class Masks:
    """Bool arrays the size of the photo."""
    body: np.ndarray
    features: dict[str, np.ndarray]
    details: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class Layers:
    """Still card + feature layers drawn over it, all SPRITE_H x SPRITE_W.

    tone: card, 0 (black) - 1 (white), with the area under features filled in
    lid_tone: median card tone, fills the strip uncovered by a jolt
    fills: each feature's own tones, moved with it
    light: True = white feature (gets a dark rim)
    pupils: eye name -> pupil mask, only for eyes that have one
    """
    tone: np.ndarray
    features: dict[str, np.ndarray]
    lid_tone: float
    outline_px: int = 1
    fills: dict[str, np.ndarray] = field(default_factory=dict)
    light: dict[str, bool] = field(default_factory=dict)
    pupils: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class Clip:
    name: str
    frames: tuple[np.ndarray, ...] # SPRITE_H x SPRITE_W bool, True = black


@dataclass
class Draft:
    """A face in progress; extra stages may change params, clips and traits."""
    image: np.ndarray # BGR
    found: FindResult
    masks: Masks
    params: Any # stylize.Params
    clips: dict[str, Clip]
    traits: Traits
    out: Path | None # None = save nothing
    use_claude: bool # False when rebuilding saved photos


Render = Callable[[Draft], dict[str, Clip]] # draft -> clips, with its current params


@dataclass(frozen=True)
class Developed:
    found: FindResult
    clips: dict[str, Clip]
    capture_dir: Path
    traits: Traits


@dataclass(frozen=True)
class Failure:
    reason: str # "no_face" | "low_confidence" | "error"
    message: str = "Can't find a face, try again or find a different one."


# --- live game state (mutable) ---------------------------------------
@dataclass
class FaceState:
    annoyance: float = 0.0
    pokes_total: int = 0
