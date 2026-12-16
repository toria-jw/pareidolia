#include "config.h"
#include "protocol.h"
#include "app.h"
#include "link.h"
#include "eink.h"
#include "io.h"
#include "sound.h"
#if USE_IMU
#include "imu.h"
#endif
#if USE_BODY
#include "body.h"
#endif

// bad lengths get no ACK, so the laptop times out and resends the whole screen
static bool draw_ok(const uint8_t* p, uint16_t len) {
  return len >= 3 && len == 3 + (uint16_t)p[2] * ROW_BYTES;
}

// rows written while the panel was busy, which it ignores (debugging)
static uint8_t busy_writes = 0;

static void on_packet(uint8_t type, const uint8_t* p, uint16_t len) {
  if ((type == PKT_DRAW || type == PKT_DRAW_BOTH) && eink_busy() && busy_writes < 255) busy_writes++;
  switch (type) {
    case PKT_PING: { // PONG: [BUSY level, busy_writes]
      uint8_t reply[2] = {eink_busy(), busy_writes};
      link_send(PKT_PONG, reply, 2);
      return;
    }
    case PKT_DRAW:
      if (!draw_ok(p, len)) return;
      eink_write_rows(p[0] | (p[1] << 8), p[2], p + 3);
      break;
    case PKT_DRAW_BOTH:
      if (!draw_ok(p, len)) return;
      eink_write_rows(p[0] | (p[1] << 8), p[2], p + 3, true);
      break;
    case PKT_REFRESH: {
      if (len < 1) return;
      // ACK: [REFRESH, ok, busy_seen]
      uint8_t ok = eink_refresh(p[0] == REFRESH_FULL);
      uint8_t reply[3] = {PKT_REFRESH, ok, eink_busy_seen()};
      link_send(PKT_ACK, reply, 3);
      return;
    }
    case PKT_CLEAR: {
      // ACK: [CLEAR, ok]
      uint8_t reply[2] = {PKT_CLEAR, eink_clear()};
      link_send(PKT_ACK, reply, 2);
      return;
    }
    case PKT_TONE:
      if (len < 4) return;
      sound_tone(p[0] | (p[1] << 8), p[2] | (p[3] << 8));
      break;
    case PKT_TUNE:
      if (len < 4 || len % 4) return;
      sound_tune(p, len);
      break;
    case PKT_LIGHT:
      if (len < 1) return;
#if USE_BODY
      body_light(p[0]);
#endif
      break;
    default: return;
  }
  link_send(PKT_ACK, &type, 1); // the laptop waits for this before sending more
}

static void on_input(uint8_t type, const uint8_t* p, uint16_t len) {
  link_send(type, p, len);
#if USE_BODY
  body_react(type, p, len);
#endif
}

void poll_all() {
  io_poll(on_input);
#if USE_IMU
  imu_poll(on_input);
#endif
#if USE_BODY
  body_update();
#endif
  sound_update();
}

void setup() {
  link_begin();
  io_begin();
  sound_begin();
#if USE_IMU
  imu_begin();
#endif
#if USE_BODY
  body_begin();
#endif
  eink_begin();
  link_send(PKT_HELLO);
}

void loop() {
  link_poll(on_packet);
  poll_all();
}
