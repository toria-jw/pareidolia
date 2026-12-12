"""Claude checks the contact sheet and may adjust one stylize setting per round.
Writes review.json and params.json.
"""
from __future__ import annotations

import json
from dataclasses import replace

from .. import claude, store
from ..models import Draft, Render
from ..stages import animate

MAX_ROUNDS = 2 # claude calls, ~20-60 s each
# stylize settings claude may change: (min, max)
TUNABLE: dict[str, tuple[float, float]] = {
    "dark_cut": (-60, 60),
    "shading": (0.0, 1.0),
    "blur": (0.0, 0.03),
    "margin": (0.1, 1.0),
    "glare": (0.3, 1.0),
    "inner_ink": (0.0, 1.0),
    "outline_px": (0, 6),
}


def prompt(sheet_name: str) -> str:
    knobs = "; ".join(f"{k} ({lo} to {hi})" for k, (lo, hi) in TUNABLE.items())
    return (f"Read {sheet_name}. These are key poses of a 1-bit animated face for a "
            "400x300 e-paper screen, made from a photo of an object. Do the eyes and mouth "
            "read clearly, with no tearing, bleeding, missing parts or stray marks? If not, "
            "suggest one fix: a stylize setting and how much to change it (delta). "
            f"Settings: {knobs}. Set ok true and fix null if it already reads well.")


def apply_fix(params, fix: dict | None):
    """Move one setting by delta, clamped to its TUNABLE range."""
    if not fix or fix.get("param") not in TUNABLE:
        return params
    name = fix["param"]
    lo, hi = TUNABLE[name]
    value = min(max(getattr(params, name) + fix.get("delta", 0), lo), hi)
    return replace(params, **{name: type(getattr(params, name))(value)})


def run(draft: Draft, render: Render) -> None:
    if not draft.use_claude or draft.out is None:
        return
    rounds = []
    for _ in range(MAX_ROUNDS):
        sheet = animate.contact_sheet(draft.clips, draft.out)
        try:
            reply = claude.ask(prompt(sheet.name), "review", draft.out)
        except Exception as e: # a failed review keeps the face as it is
            rounds.append({"error": repr(e)})
            break
        rounds.append(reply)
        params = apply_fix(draft.params, reply.get("fix"))
        if reply.get("ok") or params == draft.params:
            break
        draft.params = params
        draft.clips = render(draft)
    (draft.out / "review.json").write_text(json.dumps(rounds, indent=2))
    store.save_params(draft.params, draft.out)
    print(f"review: {len(rounds)} round(s), final settings in {draft.out / 'params.json'}"
          if rounds and "error" not in rounds[-1] else f"review failed: {rounds[-1]}")
