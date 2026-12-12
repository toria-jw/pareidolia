#include "link.h"

static uint8_t buf[PROTO_MAX_PAYLOAD];
static uint8_t type;
static uint16_t len, got;
static uint8_t sum;
static enum { WAIT_START, TYPE, LEN_LO, LEN_HI, PAYLOAD, CHECK } state = WAIT_START;

void link_begin() {
  Serial.begin(115200);
}

void link_poll(PacketHandler handler) {
  while (Serial.available()) {
    uint8_t b = Serial.read();
    switch (state) {
      case WAIT_START: if (b == PROTO_START) state = TYPE; break;
      case TYPE:   type = b; sum = b; state = LEN_LO; break;
      case LEN_LO: len = b; sum += b; state = LEN_HI; break;
      case LEN_HI:
        len |= (uint16_t)b << 8; sum += b; got = 0;
        state = len > PROTO_MAX_PAYLOAD ? WAIT_START : (len ? PAYLOAD : CHECK);
        break;
      case PAYLOAD: buf[got++] = b; sum += b; if (got == len) state = CHECK; break;
      case CHECK:
        if (b == sum) handler(type, buf, len);
        state = WAIT_START;
        break;
    }
  }
}

void link_send(uint8_t t, const uint8_t* payload, uint16_t n) {
  uint8_t s = t + (n & 0xFF) + (n >> 8);
  Serial.write(PROTO_START); Serial.write(t); Serial.write(n & 0xFF); Serial.write(n >> 8);
  for (uint16_t i = 0; i < n; i++) { Serial.write(payload[i]); s += payload[i]; }
  Serial.write(s);
}
