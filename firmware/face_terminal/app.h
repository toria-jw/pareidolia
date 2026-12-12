#pragma once
#include <Arduino.h>

// same arguments as a packet to the laptop (protocol.h)
typedef void (*InputHandler)(uint8_t type, const uint8_t* payload, uint16_t len);

// keeps inputs, body and sound running; also called during e-paper refreshes
void poll_all();
