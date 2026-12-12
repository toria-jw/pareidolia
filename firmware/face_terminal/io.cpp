#include "io.h"
#include "config.h"
#include "protocol.h"

struct Btn { uint8_t pin; ButtonId id; bool down; uint32_t changed_ms; };
static Btn buttons[] = {
  {PIN_CAMERA_BTN, BTN_CAMERA, false, 0},
  {PIN_ENC_SW, BTN_ENCODER, false, 0},
};

// quadrature: one click = 4 changes of A/B, resting with both high. steps count only at rest
static volatile int8_t enc_steps = 0;
static uint8_t enc_state = 3;
static int8_t enc_quarters = 0;

static uint8_t read_encoder() { return (digitalRead(PIN_ENC_A) << 1) | digitalRead(PIN_ENC_B); }

static void on_encoder() {
  static const int8_t MOVE[16] = { // [previous A B][now A B]
    0, -1, 1, 0,
    1, 0, 0, -1,
    -1, 0, 0, 1,
    0, 1, -1, 0,
  };
  uint8_t now = read_encoder();
  enc_quarters += MOVE[(enc_state << 2) | now];
  enc_state = now;
  if (now != 3) return;
  if (enc_quarters >= 2) enc_steps++; // 2 of 4 forgives missed changes
  else if (enc_quarters <= -2) enc_steps--;
  enc_quarters = 0;
}

void io_begin() {
  for (auto& b : buttons) pinMode(b.pin, INPUT_PULLUP);
  pinMode(PIN_ENC_A, INPUT_PULLUP);
  pinMode(PIN_ENC_B, INPUT_PULLUP);
  enc_state = read_encoder();
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_A), on_encoder, CHANGE);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_B), on_encoder, CHANGE);
}

void io_poll(InputHandler report) {
  uint32_t now = millis();
  for (auto& b : buttons) {
    bool down = digitalRead(b.pin) == LOW;
    if (down != b.down && now - b.changed_ms > DEBOUNCE_MS) {
      b.down = down; b.changed_ms = now;
      uint8_t payload[2] = {b.id, (uint8_t)down};
      report(PKT_BTN, payload, 2);
    }
  }
  noInterrupts(); int8_t steps = enc_steps; enc_steps = 0; interrupts();
  if (steps) report(PKT_ENC, (uint8_t*)&steps, 1);
}
