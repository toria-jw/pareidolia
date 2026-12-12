"""Hand-labelled photo -> animated face preview, without claude.

python tools/preview_face.py ../data/samples/IMG_0309.jpg

Needs <photo>.json next to the photo. Writes masks.jpg, contact_sheet.png and face.gif
to data/captures/<photo name>/.
"""
import sys
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

from faces import pipeline, store  # noqa: E402


def main(photo: Path) -> None:
    out = store.new_capture_dir(photo.stem)
    image, found, hints, strokes = store.load_sample(photo)
    try:
        pipeline.develop(image, found, hints, strokes, out=out)
    except pipeline.FaceProblems as e:
        sys.exit(f"{photo.name}: {e} (see {out / 'masks.jpg'})")
    print(f"{found.name} ({found.object_label}) -> {out}")


if __name__ == "__main__":
    for arg in sys.argv[1:] or sys.exit(__doc__):
        main(Path(arg).resolve())
