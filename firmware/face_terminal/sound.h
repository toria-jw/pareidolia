#pragma once
#include <Arduino.h>

struct Note { uint16_t hz; uint16_t ms; }; // hz 0 = rest; ms 0 ends the tune

extern const Note SQUEAK[], WHOA[], WAKE[];

void sound_begin();
void sound_play(const Note* tune);
void sound_tone(uint16_t hz, uint16_t ms);
void sound_tune(const uint8_t* notes, uint16_t len); // TUNE payload: (hz u16, ms u16) pairs
void sound_update(); // call often
