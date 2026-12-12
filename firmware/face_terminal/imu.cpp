#include <Wire.h>
#include "imu.h"
#include "config.h"
#include "protocol.h"

static bool ok = false;
static uint32_t last_ms = 0;

void imu_begin() {
  Wire.begin();
  Wire.setWireTimeout(3000, true); // us; a loose wire must not hang the board
  Wire.beginTransmission(IMU_ADDR);
  Wire.write(0x6B); // power management: wake up
  Wire.write(0);
  ok = Wire.endTransmission() == 0;
}

static bool read_raw(int16_t v[7]) {
  Wire.beginTransmission(IMU_ADDR);
  Wire.write(0x3B); // accel, temperature (v[3]), gyro; big-endian
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom(IMU_ADDR, 14) < 14) return false;
  for (int i = 0; i < 7; i++) {
    int hi = Wire.read();
    v[i] = (hi << 8) | Wire.read();
  }
  return true;
}

void imu_poll(InputHandler report) {
  uint32_t now = millis();
  if (now - last_ms < (ok ? IMU_INTERVAL_MS : 1000)) return;
  last_ms = now;
  if (!ok) { imu_begin(); return; }
  int16_t v[7];
  if (!(ok = read_raw(v))) return;
  int16_t out[6] = {v[0], v[1], v[2], v[4], v[5], v[6]};
  report(PKT_IMU, (uint8_t*)out, sizeof(out));
}
