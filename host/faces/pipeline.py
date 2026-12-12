"""Photo -> animated face.

claude find -> segment -> checks -> stylize -> animate -> EXTRA_STAGES

Each run writes to data/captures/<timestamp>/: photo.jpg, grid.jpg, find.json, masks.jpg,
traits.json, review.json, params.json, contact_sheet.png, face.gif (error.txt on failure).
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import claude, config, store
from .extras import review, traits
from .models import Box, Developed, Draft, Ellipse, Failure, FindResult
from .stages import animate, checks, segment, stylize

# optional, run in order; remove one to turn it off
EXTRA_STAGES = (traits, review)


class FaceProblems(ValueError):
    """The masks can't make a readable face."""


def hints_from(found: FindResult) -> dict[str, Ellipse]:
    return {f.name: Ellipse(f.point.x, f.point.y, max(f.rx, 5), max(f.ry, 5))
            for f in found.features if f.name != "nose"}


def confident_face(found: FindResult) -> bool:
    return found.is_face and found.face_confidence >= config.FACE_CONFIDENCE_MIN


def _render(draft: Draft) -> dict:
    return animate.animate(stylize.stylize(draft.image, draft.masks, draft.params), draft.found)


def develop(image: np.ndarray, found: FindResult, hints: dict[str, Ellipse],
            strokes: dict[str, list[list[int]]] | None = None,
            params: stylize.Params | None = None, out: Path | None = None,
            use_claude: bool = False) -> Draft:
    """Everything after claude find. Saves files only if `out` is given. Raises FaceProblems."""
    if found.object_box is None: # no box: use the whole photo
        h, w = image.shape[:2]
        found = replace(found, object_box=Box(0, 0, w, h))
    masks = segment.segment(image, found, hints, strokes)
    if out:
        store.save_masks_view(image, masks, out)
    if issues := checks.problems(masks):
        raise FaceProblems(", ".join(issues))
    draft = Draft(image, found, masks, params or stylize.Params(), {}, found.claude_traits,
                  out, use_claude)
    draft.clips = _render(draft)
    for stage in EXTRA_STAGES:
        stage.run(draft, _render)
    if out:
        store.save_preview(found, draft.clips, out)
    return draft


def run(image: np.ndarray) -> Developed | Failure:
    out = store.new_capture_dir()
    try:
        found = claude.find(store.with_grid(image, out))
    except Exception as e: # claude missing, timeout, bad reply
        (out / "error.txt").write_text(repr(e))
        return Failure("error", f"Couldn't develop the photo ({type(e).__name__})")
    (out / "find.json").write_text(json.dumps(found.to_dict(), indent=2))

    if not found.is_face:
        return Failure("no_face")
    if not confident_face(found):
        return Failure("low_confidence")
    try:
        draft = develop(image, found, hints_from(found), out=out, use_claude=True)
    except FaceProblems as e:
        (out / "error.txt").write_text(str(e))
        return Failure("no_face")
    return Developed(found, draft.clips, out, draft.traits)
