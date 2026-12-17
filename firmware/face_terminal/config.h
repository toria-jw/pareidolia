#pragma once

// --- optional parts: 0 leaves the module out (nothing else needs changing) --------------
#define USE_IMU 0 // motion sensor (imu.cpp)
#define USE_BODY 1 // servo, heart led, vibration motor, shutter led (body.cpp)

// --- pins (wiring diagram in firmware/prototype/prototype.ino) ---------------------------
// e-paper: one block, the bottom 6 pins on the pro micro's right side (A1 A0 15 14 16 10)
// SCK = 15, MOSI = 16
#define PIN_EPD_CS 10
#define PIN_EPD_DC A0
#define PIN_EPD_RST A1
#define PIN_EPD_BUSY 14 // MISO: input only, which BUSY is anyway

#define PIN_CAMERA_BTN 5
#define PIN_ENC_A 0 // must be an interrupt pin
#define PIN_ENC_B 1
#define PIN_ENC_SW 4 // push switch, to GND. wired but not read yet
// MPU-6050 on I2C: SDA = 2, SCL = 3, AD0 low
#define IMU_ADDR 0x68

#define PIN_HEART_LED 6 // needs pwm; servo takes 9/10's timer, tone takes 5's
#define PIN_SERVO 7 // signal only: the mg995 needs its own 5V 2-3 A supply, grounds joined
#define PIN_MOTOR A2 // through the ULN2003 board (IN1), never direct
#define PIN_SHUTTER_LED 8 // yellow
// 8 ohm speaker: needs a 150-220 ohm series resistor or it overloads the pin
#define PIN_SPEAKER 9
// free: A3

// --- tuning ------------------------------------------------------------------------------
#define DEBOUNCE_MS 20

#define SHUTTER_LED_MS 1500
#define HEAD_CENTER 90 // servo degrees
#define CALM_BPM 60
#define EXCITED_BPM 160
