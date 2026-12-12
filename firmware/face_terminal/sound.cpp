#include "sound.h"
#include "config.h"

const Note SQUEAK[] = {{1200, 60}, {1800, 90}, {0, 0}};
const Note WHOA[] = {{600, 80}, {400, 80}, {300, 120}, {0, 0}};
const Note WAKE[] = {{400, 80}, {700, 80}, {1000, 120}, {0, 0}};

static const Note* tune = nullptr;
static uint32_t note_ends = 0;
static Note single[2];

void sound_begin() { pinMode(PIN_SPEAKER, OUTPUT); }

void sound_play(const Note* t) {
  tune = t;
  note_ends = 0;
}

void sound_tone(uint16_t hz, uint16_t ms) {
  single[0] = {hz, ms};
  single[1] = {0, 0};
  sound_play(single);
}

void sound_update() {
  if (!tune || millis() < note_ends) return;
  if (tune->ms == 0) { tune = nullptr; noTone(PIN_SPEAKER); return; }
  if (tune->hz) tone(PIN_SPEAKER, tune->hz, tune->ms);
  else noTone(PIN_SPEAKER);
  note_ends = millis() + tune->ms;
  tune++;
}
