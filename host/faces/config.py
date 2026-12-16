"""Shared settings. Stage-specific ones are in segment.py, checks.py and stylize.Params."""
from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CAPTURES_DIR = DATA_DIR / "captures" # <timestamp>/ per capture
SAMPLES_DIR = DATA_DIR / "samples" # <name>.jpg + <name>.json labels
DEFAULT_FACE: Path | None = SAMPLES_DIR / "IMG_0350.jpg" # shown at startup; None = newest capture
SCHEMAS_DIR = ROOT / "host" / "schemas"
CONFUSED_GIF = ROOT / "host" / "faces" / "assets" / "confused.gif" # ?_? face for "no face found"

# --- Screen: Waveshare Pico-ePaper-4.2 ---------------------------------------
SCREEN_W = 400
SCREEN_H = 300
ROW_BYTES = SCREEN_W // 8 # 1 bit per pixel
SPRITE_W = 400
SPRITE_H = 300
SPRITE_SCALE = SPRITE_W / 200 # pixel sizes were tuned at 200 wide
FRAME_INTERVAL_S = 0.4 # one partial refresh
FULL_REFRESH_EVERY = 15 # partial refreshes between full ones (clears ghosting)

# --- Serial link -------------------------------------------------------------
SERIAL_PORT = None # None = auto-detect
SERIAL_BAUD = 115200
# must exceed the firmware's worst case: 10 s refresh + 4 s panel reset
ACK_TIMEOUT_S = 25.0

# --- Camera ------------------------------------------------------------------
CAMERA_INDEX = 0

# --- Pipeline ----------------------------------------------------------------
FACE_CONFIDENCE_MIN = 0.6
MIN_FEATURE_PX = round(3 * SPRITE_SCALE) # thinner features are thickened

# --- Personality -------------------------------------------------------------
TOTAL_TRAIT_POINTS = 100
CLAUDE_TRAIT_MAX = 80 # claude's share = round(80 * object_confidence)

# --- Reactions ---------------------------------------------------------------
ANNOYANCE_THRESHOLD = 1.0
ANNOYANCE_DECAY_PER_S = 0.05 # scaled up by patience
POKE_STRENGTH = 1.0
POKE_COOLDOWN_S = 0.8 # one encoder spin = one poke
JOLT_G = 0.6 # acceleration this far from 1 g is a jolt
JOLT_COOLDOWN_S = 0.8 # one shake = one jolt
# held upright, the camera button doesn't shoot: it scans and asks you to turn it.
# Needs the IMU (firmware USE_IMU 1). UPRIGHT_AXIS: the accel axis that points down when upright
UPRIGHT_CHECK = False
UPRIGHT_AXIS = 0
UPRIGHT_G = 0.7
IMU_INTERVAL_MS = 50

# --- Clips every face is baked with (name -> frame count) ---------------------
CLIPS = {
    "idle": 6, "blink": 3, "happy": 6, "surprised": 4, "angry": 6,
    "annoyed": 6, "talk": 6, "wink": 4, "jolt": 4,
}
