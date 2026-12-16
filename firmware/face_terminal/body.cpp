#include <Servo.h>
#include "body.h"
#include "config.h"
#include "protocol.h"
#include "sound.h"

static Servo head;
static float excite = 0; // 0 calm .. 1 frantic
static uint8_t heart_mode = HEART_FLASH; // flashes once at switch-on, then dim until the laptop says
static uint32_t heart_since = 0;
static uint32_t wiggle_start = 0, last_jolt = 0, last_poke = 0, beat_start = 0, buzz_until = 0, shutter_until = 0;

static void buzz(uint16_t ms) {
  uint32_t until = millis() + ms;
  if ((int32_t)(until - buzz_until) > 0) buzz_until = until;
}

void body_begin() {
  pinMode(PIN_SHUTTER_LED, OUTPUT);
  pinMode(PIN_MOTOR, OUTPUT);
  pinMode(PIN_HEART_LED, OUTPUT);
  head.attach(PIN_SERVO);
  head.write(HEAD_CENTER);
  heart_since = millis();
  sound_play(WAKE);
}

static void on_button(uint8_t id) {
  uint32_t now = millis();
  if (id == BTN_CAMERA) {
    shutter_until = now + SHUTTER_LED_MS;
    buzz(40);
  }
}

static void on_turn() {
  uint32_t now = millis();
  if (last_poke && now - last_poke <= POKE_COOLDOWN_MS) return;
  last_poke = now;
  buzz(80); // the laptop plays the sound: it knows the mood
  wiggle_start = now;
  excite = min(1.0f, excite + 0.3f);
}

static void on_motion(const int16_t* v) {
  float ax = v[0] / 16384.0, ay = v[1] / 16384.0, az = v[2] / 16384.0;
  float gyro = sqrt(sq(v[3] / 131.0) + sq(v[4] / 131.0) + sq(v[5] / 131.0));
  float jolt = fabs(sqrt(ax * ax + ay * ay + az * az) - 1.0); // same rule as reactions.py
  excite = max(excite, constrain(jolt * 1.2 + gyro / 400.0, 0, 1));
  uint32_t now = millis();
  if (jolt * 1000 > JOLT_MILLI_G && now - last_jolt > JOLT_COOLDOWN_MS) {
    last_jolt = now;
    buzz(300); // the laptop plays the sound
    excite = 1;
  }
}

void body_react(uint8_t type, const uint8_t* p, uint16_t len) {
  if (type == PKT_BTN && len == 2 && p[1]) on_button(p[0]); // presses only
  else if (type == PKT_ENC && len == 1) on_turn();
  else if (type == PKT_IMU && len == 12) on_motion((const int16_t*)p);
}

void body_light(uint8_t mode) {
  heart_mode = mode;
  heart_since = millis();
}

static float pulse(uint32_t t) { // lub-dub
  return t < 120 ? 1.0 - t / 120.0 : (t >= 200 && t < 300) ? 0.6 * (1.0 - (t - 200) / 100.0) : 0;
}

// 0-255. beat_t: ms since the excitement beat; mode_t: ms since the mode was set
static uint8_t heart_level(uint32_t beat_t, uint32_t mode_t) {
  switch (heart_mode) {
    case HEART_OFF: return 0;
    case HEART_DIM: return 10;
    case HEART_BREATHE: return 10 + 245 * (0.5 - 0.5 * cos(TWO_PI * mode_t / 3000.0));
    case HEART_BLINK: return mode_t % 500 < 250 ? 255 : 0;
    case HEART_FLASH: return mode_t < 350 ? 255 : 10;
    case HEART_BEAT60: return 10 + 245 * pulse(mode_t % 1000);
    case HEART_BEAT160: return 10 + 245 * pulse(mode_t % 375);
    default: return 10 + 245 * pulse(beat_t); // HEART_EXCITE
  }
}

void body_update() {
  uint32_t now = millis();
  static uint32_t last = 0;
  if (now - last < 20) return;
  float dt = (now - last) / 1000.0;
  last = now;
  excite = max(0.0f, excite - dt * 0.15f); // calms down over ~6 s

  float target = HEAD_CENTER;
  uint32_t w = now - wiggle_start;
  if (wiggle_start && w < 600) target += 25 * sin(w / 40.0) * (1 - w / 600.0);
  static float pos = HEAD_CENTER;
  static int written = HEAD_CENTER;
  pos += (target - pos) * 0.2;
  if ((int)pos != written) head.write(written = (int)pos);

  uint32_t period = 60000.0 / (CALM_BPM + (EXCITED_BPM - CALM_BPM) * excite);
  if (now - beat_start >= period) {
    beat_start = now;
    if (excite > 0.6) buzz(25);
  }
  analogWrite(PIN_HEART_LED, heart_level(now - beat_start, now - heart_since));

  digitalWrite(PIN_MOTOR, (int32_t)(buzz_until - now) > 0 ? HIGH : LOW);
  digitalWrite(PIN_SHUTTER_LED, (int32_t)(shutter_until - now) > 0 ? HIGH : LOW);
}
