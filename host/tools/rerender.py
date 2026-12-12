"""Re-render saved faces without claude or a camera.

python tools/rerender.py                       # all samples + captures
python tools/rerender.py --only samples        # or: --only captures
python tools/rerender.py --set blur=0.01 margin=0.25 --name sharper
python tools/rerender.py ../data/captures/20261119-161132 ../data/samples/IMG_0309.jpg

--set takes any stylize.Params field or segment.py setting (CUT, NOTCH, SOLID, SEARCH).
Writes data/renders/<name or timestamp>/: overview.png, settings.txt and a folder per face.
"""
import argparse
import ast
import sys
import traceback
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from faces import config, pipeline, store  # noqa: E402
from faces.screen import render_eink  # noqa: E402
from faces.stages import segment, stylize  # noqa: E402

RENDERS = config.DATA_DIR / "renders"


def find_inputs(paths: list[str], only: str | None) -> list[Path]:
    if paths:
        return [Path(p).resolve() for p in paths]
    found = []
    if only in (None, "samples"):
        found += store.samples()
    if only in (None, "captures"):
        found += sorted(store.captures())
    return found


def apply_settings(pairs: list[str]) -> stylize.Params:
    params = {}
    names = {f.name for f in fields(stylize.Params)}
    for pair in pairs:
        key, _, raw = pair.partition("=")
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        if key in names:
            params[key] = value
        elif hasattr(segment, key):
            setattr(segment, key, value)
        else:
            sys.exit(f"unknown setting {key!r} (stylize.Params: {', '.join(sorted(names))})")
    return stylize.Params(**params)


def tile(frame: np.ndarray | None, label: str) -> np.ndarray:
    w, h = config.SPRITE_W * 2, config.SPRITE_H * 2
    img = render_eink(frame, 2) if frame is not None else np.full((h, w, 3), 230, np.uint8)
    img = cv2.copyMakeBorder(img, 24, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(img, label[:38], (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="sample .jpg files or capture folders (default: all)")
    ap.add_argument("--only", choices=["samples", "captures"])
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--name", help="output folder name (default: timestamp)")
    args = ap.parse_args()

    params = apply_settings(args.set)
    out = RENDERS / (args.name or datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.txt").write_text("\n".join(
        [f"{k} = {v}" for k, v in asdict(params).items()] +
        [f"segment.{k} = {getattr(segment, k)}" for k in ("CUT", "NOTCH", "SOLID", "SEARCH")]) + "\n")

    tiles = []
    for path in find_inputs(args.paths, args.only):
        label = path.stem if path.is_file() else path.name
        try:
            image, found, hints, strokes = store.load_any(path)
            face_dir = out / label
            face_dir.mkdir(exist_ok=True)
            try:
                clips = pipeline.develop(image, found, hints, strokes, params, face_dir).clips
            except pipeline.FaceProblems as e:
                print(f"  {label}: {e}")
                tiles.append(tile(None, f"{label}: FAILED checks"))
                continue
            tiles.append(tile(clips["idle"].frames[0], f"{found.name} ({label})"))
            print(f"  {found.name} ({label})")
        except Exception as e:
            traceback.print_exc()
            tiles.append(tile(None, f"{label}: {type(e).__name__}"))

    if not tiles:
        sys.exit("nothing to render")
    cols = 4
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(out / "overview.png"), sheet)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
