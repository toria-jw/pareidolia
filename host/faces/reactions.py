"""Which clip a face plays. Pure functions."""
from __future__ import annotations

import math
import random
from dataclasses import replace

from . import config
from .models import Event, FaceState, Motion, Poke, Stimulus, Traits, Turn


def to_stimulus(event: Event) -> Stimulus | None:
    if isinstance(event, Turn) and event.steps:
        return Poke(config.POKE_STRENGTH)
    if isinstance(event, Motion) and (j := jolt_g(event)) >= config.JOLT_G:
        return Poke(strength=config.POKE_STRENGTH * (1 + j / config.JOLT_G))
    return None


def jolt_g(event: Motion) -> float:
    """Distance from resting (1 g). The firmware uses the same rule (body.cpp)."""
    return abs(math.dist(event.accel_g, (0, 0, 0)) - 1.0)


def _scale(trait: int) -> float:
    """Trait points (0-100) -> 0-1."""
    return min(max(trait / config.TOTAL_TRAIT_POINTS, 0.0), 1.0)


def decay(state: FaceState, traits: Traits, dt_s: float) -> FaceState:
    rate = config.ANNOYANCE_DECAY_PER_S * (1 + 2 * _scale(traits.patience))
    return replace(state, annoyance=max(0.0, state.annoyance - rate * dt_s))


def react(stimulus: Stimulus, traits: Traits, state: FaceState,
          rng: random.Random) -> tuple[str, FaceState]:
    """(stimulus, personality, state) -> (clip name, new state)."""
    step = stimulus.strength / (1 + 4 * _scale(traits.patience))
    state = replace(state, annoyance=state.annoyance + step, pokes_total=state.pokes_total + 1)

    if stimulus.strength > config.POKE_STRENGTH:          # a jolt
        return ("surprised" if rng.random() < _scale(traits.boldness) * 2 else "jolt"), state
    if state.annoyance >= 2 * config.ANNOYANCE_THRESHOLD:
        return "angry", state
    if state.annoyance >= config.ANNOYANCE_THRESHOLD:
        return "annoyed", state
    if rng.random() < _scale(traits.warmth) * 2:
        return "happy", state
    return rng.choice(["wink", "talk"]) if rng.random() < _scale(traits.boldness) * 2 else "surprised", state


def idle(traits: Traits, rng: random.Random) -> str:
    if rng.random() < _scale(traits.mischief):
        return rng.choice(["talk", "wink"])
    return "blink" if rng.random() < 0.3 + _scale(traits.energy) else "idle"
