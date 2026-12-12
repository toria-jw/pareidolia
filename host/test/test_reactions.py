import random

from faces.models import FaceState, Poke, Traits
from faces.models import Motion
from faces.reactions import react, to_stimulus


def test_touchy_face_gets_angry_faster():
    touchy, patient = Traits(patience=0), Traits(patience=90)
    s1, s2 = FaceState(), FaceState()
    for _ in range(3):
        c1, s1 = react(Poke(1.0), touchy, s1, random.Random(0))
        _, s2 = react(Poke(1.0), patient, s2, random.Random(0))
    assert c1 == "angry"
    assert s2.annoyance < s1.annoyance


def test_jolt_is_a_strong_poke_and_resting_is_nothing():
    assert to_stimulus(Motion((0, 0, 1), (0, 0, 0))) is None  # gravity alone
    poke = to_stimulus(Motion((1.5, 0, 1), (0, 0, 0)))  # 0.8 g past resting
    assert poke is not None and poke.strength > 1  # stronger than an encoder turn: a jolt
