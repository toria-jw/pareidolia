# pareidolia
4.031 digital camera project

## setup

Python 3.10+

**1st-time:**

```bash
cd host
python3 -m venv pareidolia # create venv
source pareidolia/bin/activate # turn on (Windows: pareidolia\Scripts\activate)
pip install --upgrade pip
pip install -e ".[dev]" # this package + numpy, opencv, pyserial, pytest, mypy
```

**new terminals:**

```bash
cd host
source pareidolia/bin/activate
```

`deactivate` turns it off. 

if buggy, delete `host/pareidolia/` and redo the 1st-time step

**shortcut (optional):** 
one word jump to project and activate venv

(zsh) add to `~/.zshrc`
(bash) use `~/.bashrc` instead of `~/.zshrc`

```bash
echo "alias pareidolia='cd <repo pathname>/host && source pareidolia/bin/activate'" >> ~/.zshrc
source ~/.zshrc # load (new terminals load automatically)
```

## making faces (venv on, from `host/`)

**handheld:** firmware/face_terminal uploaded, board plugged in

```bash
python -m faces.main
python -m faces.main --face Fuzzlo # another face (name, capture folder or path); the default
                                  # is config.DEFAULT_FACE (the IMG_0350 box)
```

**simulator:** laptop window + webcam, no board

```bash
python -m faces.main --sim
python -m faces.main --sim --face ../data/samples/IMG_0350.jpg # start on a sample
```

enter/space: camera (takes the photo) · p: turn encoder (poke) ·
f: push encoder (next face) · s: shake · q: quit. the window refreshes at e-ink speed, with the full-refresh flash

**sample photo:** full pipeline incl. claude, no camera

```bash
python tools/develop.py # every photo in data/samples
python tools/develop.py IMG_0350 # just this one (or any path)
```

saves to `data/captures/<timestamp>/` like a live capture

**hand-labelled sample:** no claude, no camera

```bash
python tools/preview_face.py ../data/samples/IMG_0350.jpg
```

needs `IMG_0350.json` next to the photo (copy an existing one: `find` is claude's
reply format, `ellipses` are `[x, y, rx, ry]` per feature in photo pixels).
saves to `data/captures/IMG_0350/`

**every capture/sample output:** `masks.jpg` (check first) · `contact_sheet.png` · `face.gif`

## re-rendering (no claude, no camera)

re-runs segment → stylize → animate on saved photos with different settings,
into `data/renders/<name>/` with an `overview.png` of every face side by side

```bash
python tools/rerender.py # all samples + live captures
python tools/rerender.py --only samples # or --only captures
python tools/rerender.py ../data/captures/20261119-161132 ../data/samples/IMG_0309.jpg # specific ones
python tools/rerender.py --set blur=0.01 margin=0.5 --name test # try settings, name the folder
```

`--set` takes any `stylize.Params` field (`blur`, `margin`, `shading`, ...) or
`segment.py` setting (`CUT`, `NOTCH`, `SOLID`, `SEARCH`). each run saves its
`settings.txt`

## Common commands (venv on, from `host/`)

```bash
pytest # everything; also fails if protocol.h is stale
mypy faces tools
python tools/gen_protocol_h.py # after changing faces/protocol.py, screen size or Button ids
```

## optional parts (easy to remove)

- **laptop, after animate:** `faces/extras/` — `traits.py` (image half of the personality,
  writes `traits.json`) and `review.py` (claude checks the contact sheet and nudges one
  stylize setting, up to 2 rounds; writes `review.json` + `params.json`). turn one off by
  removing it from `EXTRA_STAGES` in `faces/pipeline.py`
- **firmware:** `USE_IMU` (motion sensor, `imu.cpp`) and `USE_BODY` (servo head, heart
  led, vibration motor, shutter led: `body.cpp`) in `firmware/face_terminal/config.h`

## not built yet

- **SAM segmentation:** claude's ellipses stand in for masks (`segment.py`)
- **saving faces to a library** and game state between runs (today: `data/captures/`)
