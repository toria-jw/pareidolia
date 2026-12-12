"""Claude Code in non-interactive mode. ANTHROPIC_API_KEY must not be set (it would bill the API)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from . import config
from .models import FindResult


class ClaudeError(RuntimeError):
    pass


def ask(prompt: str, schema_name: str, cwd: Path, timeout_s: float = 120) -> dict:
    """One `claude -p` call; returns output matching schemas/<schema_name>.schema.json.
    cwd: folder holding the image.
    """
    if os.environ.get("ANTHROPIC_API_KEY"):
        raise ClaudeError("ANTHROPIC_API_KEY is set; unset it to use the subscription")
    schema = (config.SCHEMAS_DIR / f"{schema_name}.schema.json").read_text()
    cmd = ["claude", "-p", prompt,
           "--allowedTools", "Read",
           "--output-format", "json",
           "--json-schema", schema]
    # cwd = image folder, so Read needs no permission prompt
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, cwd=cwd)
    if done.returncode != 0:
        raise ClaudeError(done.stdout or done.stderr)
    reply = json.loads(done.stdout)
    if "structured_output" not in reply:
        raise ClaudeError(f"no structured output: {reply.get('result')!r}")
    return reply["structured_output"]


def find(gridded_photo: Path) -> FindResult:
    data = ask(
        f"Read {gridded_photo.name}. It has a coordinate grid labelled in photo pixels; "
        "give every coordinate and size in those pixels. Decide if it contains an "
        "object that looks like a face (pareidolia). For each eye and the mouth give its "
        "center (x, y) and half width / half height (rx, ry) tightly around the dark or "
        "contrasting shape. object_box covers the whole object. List secondary markings "
        "that add character (an X, a stripe) under details, but not general edges or "
        "texture. Follow the schema exactly; trait points must "
        f"sum to round({config.CLAUDE_TRAIT_MAX} * object_confidence).",
        "find", gridded_photo.parent,
    )
    return FindResult.from_dict(data)
