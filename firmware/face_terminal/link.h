// packet framing over USB serial (layout: host/faces/protocol.py)
#pragma once
#include <Arduino.h>
#include "protocol.h"

typedef void (*PacketHandler)(uint8_t type, const uint8_t* payload, uint16_t len);

void link_begin();
// calls `handler` once per valid packet
void link_poll(PacketHandler handler);
void link_send(uint8_t type, const uint8_t* payload = nullptr, uint16_t len = 0);
