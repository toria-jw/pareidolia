"""pipeline end to end on a sample photo, with claude replaced by its hand labels."""
import json
from pathlib import Path

from faces import claude, config, pipeline, store
from faces.models import Developed, FindResult

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"


def test_pipeline_runs_on_sample(tmp_path, monkeypatch):
    labels = json.loads((SAMPLES / "IMG_0350.json").read_text())
    for f in labels["find"]["features"]: # sizes as claude would give them
        f["rx"], f["ry"] = labels["ellipses"][f["name"]][2:]
    monkeypatch.setattr(config, "CAPTURES_DIR", tmp_path)
    monkeypatch.setattr(claude, "find", lambda path: FindResult.from_dict(labels["find"]))

    result = pipeline.run(store.load_image(SAMPLES / "IMG_0350.jpg"))
    assert isinstance(result, Developed), result
    assert set(result.clips) == set(config.CLIPS)
    for name in ("photo.jpg", "grid.jpg", "find.json", "face.gif"):
        assert (result.capture_dir / name).exists()


def test_find_result_round_trips():
    labels = json.loads((SAMPLES / "IMG_0309.json").read_text())
    found = FindResult.from_dict(labels["find"])
    assert FindResult.from_dict(found.to_dict()) == found


def test_review_nudges_settings_and_rerenders(tmp_path, monkeypatch):
    from faces.extras import review
    from faces.stages import stylize
    replies = [{"ok": False, "issues": ["eyes too thin"], "fix": {"param": "margin", "delta": 5}},
               {"ok": True, "issues": [], "fix": None}]
    monkeypatch.setattr(claude, "ask", lambda *a, **k: replies.pop(0))
    image, found, hints, strokes = store.load_sample(SAMPLES / "IMG_0350.jpg")
    draft = pipeline.develop(image, found, hints, strokes, out=tmp_path, use_claude=True)
    assert draft.params.margin == review.TUNABLE["margin"][1]  # clamped to its range
    assert store.read_params(tmp_path) == draft.params  # reloading the capture reuses it
    assert json.loads((tmp_path / "traits.json").read_text())["traits"]
    assert draft.traits.total() == 100
    assert stylize.Params().margin != draft.params.margin
