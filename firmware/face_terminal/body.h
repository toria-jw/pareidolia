// instant reactions to inputs, without the laptop
#pragma once
#include <Arduino.h>

void body_begin();
void body_react(uint8_t type, const uint8_t* payload, uint16_t len); // every input packet
void body_update(); // call often
void body_light(uint8_t mode); // HeartMode, set by the laptop
