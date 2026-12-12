"""Run the full pipeline (claude included) on saved photos.

python tools/develop.py                      # every photo in data/samples
python tools/develop.py IMG_0350 IMG_0393    # name, file name or path

Writes data/captures/<timestamp>/ per photo.
"""
import sys
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

from faces import config, pipeline, store  # noqa: E402
from faces.models import Developed  # noqa: E402

SAMPLES = config.SAMPLES_DIR
PHOTO_EXTS = {".jpg", ".jpeg", ".png"} # no .heic: cv2 can't read it


def main(photo: Path) -> None:
    print(f"{photo.name}: developing (claude takes ~20-60 s)...")
    result = pipeline.run(store.load_image(photo))
    if isinstance(result, Developed):
        print(f"  {result.found.name} ({result.found.object_label}) -> {result.capture_dir}")
    else:
        print(f"  {result.reason}: {result.message}")


def resolve(arg: str) -> Path:
    path = Path(arg).expanduser()
    if path.exists():
        return path.resolve()
    for p in sorted(SAMPLES.glob(f"{path.stem}.*")):
        if p.suffix.lower() in PHOTO_EXTS:
            return p
    sys.exit(f"no photo called {arg} in {SAMPLES}")


if __name__ == "__main__":
    photos = [resolve(a) for a in sys.argv[1:]] or sorted(
        p for p in SAMPLES.iterdir() if p.suffix.lower() in PHOTO_EXTS)
    for photo in photos:
        main(photo)
