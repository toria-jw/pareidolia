#include "sound.h"
#include "config.h"
#include "protocol.h"

const Note SQUEAK[] = {{1200, 60}, {1800, 90}, {0, 0}};
const Note WHOA[] = {{600, 80}, {400, 80}, {300, 120}, {0, 0}};
const Note WAKE[] = {{210, 90}, {215, 90}, {230, 60}, {260, 60}, {300, 60}, {340, 120}, {0, 0}}; // "hmm?"

static const Note* tune = nullptr;
static uint32_t note_ends = 0;
static Note single[2];
static Note sent[TUNE_MAX_NOTES + 1]; // a tune from the laptop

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

void sound_tune(const uint8_t* p, uint16_t len) {
  uint8_t n = min((uint16_t)(len / 4), (uint16_t)TUNE_MAX_NOTES);
  for (uint8_t i = 0; i < n; i++, p += 4) sent[i] = {(uint16_t)(p[0] | (p[1] << 8)), (uint16_t)(p[2] | (p[3] << 8))};
  sent[n] = {0, 0};
  sound_play(sent);
}

void sound_update() {
  if (!tune || millis() < note_ends) return;
  if (tune->ms == 0) { tune = nullptr; noTone(PIN_SPEAKER); return; }
  if (tune->hz) tone(PIN_SPEAKER, tune->hz, tune->ms);
  else noTone(PIN_SPEAKER);
  note_ends = millis() + tune->ms;
  tune++;
}
