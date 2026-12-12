// MPU-6050 over I2C
#pragma once
#include "app.h"

void imu_begin();
// reports ax, ay, az, gx, gy, gz every IMU_INTERVAL_MS (int16 LE: 16384 per g, 131 per deg/s)
// a missing sensor is retried each second, never blocks
void imu_poll(InputHandler report);
