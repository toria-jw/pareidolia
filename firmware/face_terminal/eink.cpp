// waveshare 4.2" e-paper V2 (SSD1683), 400 x 300, black/white
// RAM 0x24 = new image, 0x26 = previous image; partial refresh drives only the differences.
// the controller swaps the two after a partial refresh, so afterwards the shown rows are written to both
#include <SPI.h>
#include "eink.h"
#include "config.h"
#include "app.h"
#include "protocol.h"

static const uint8_t RAM_NEW = 0x24, RAM_OLD = 0x26;

// CS must pulse once per byte: holding it low makes the panel ignore commands
static void send(uint8_t c, const uint8_t* bytes = nullptr, uint16_t n = 0, bool invert = false) {
  digitalWrite(PIN_EPD_DC, LOW);
  digitalWrite(PIN_EPD_CS, LOW);
  SPI.transfer(c);
  digitalWrite(PIN_EPD_CS, HIGH);
  digitalWrite(PIN_EPD_DC, HIGH);
  for (uint16_t i = 0; i < n; i++) {
    digitalWrite(PIN_EPD_CS, LOW);
    SPI.transfer(invert ? ~bytes[i] : bytes[i]);
    digitalWrite(PIN_EPD_CS, HIGH);
  }
}

static void send1(uint8_t c, uint8_t d) { send(c, &d, 1); }

// BUSY is HIGH while working. false = timed out
static bool wait_busy(uint32_t timeout_ms) {
  uint32_t t = millis();
  while (digitalRead(PIN_EPD_BUSY) == HIGH) {
    if (millis() - t > timeout_ms) return false;
    poll_all();
  }
  return true;
}

// RAM window: full width, rows [y0, y1]
static void set_rows(uint16_t y0, uint16_t y1) {
  uint8_t x[2] = {0x00, ROW_BYTES - 1};
  uint8_t y[4] = {(uint8_t)(y0 & 0xFF), (uint8_t)(y0 >> 8), (uint8_t)(y1 & 0xFF), (uint8_t)(y1 >> 8)};
  send(0x44, x, 2);
  send(0x45, y, 4);
  send1(0x4E, 0x00);
  send(0x4F, y, 2);
}

static void fill_ram(uint8_t ram, uint8_t value) {
  uint8_t row[ROW_BYTES];
  memset(row, value, ROW_BYTES);
  for (uint16_t y = 0; y < SCREEN_H; y++) {
    set_rows(y, y);
    send(ram, row, ROW_BYTES);
  }
}

static bool busy_seen = true;

static bool update(bool full) {
  uint8_t ctrl[2] = {(uint8_t)(full ? 0x40 : 0x00), 0x00}; // full: ignore the previous-image RAM
  send(0x21, ctrl, 2);
  send1(0x3C, full ? 0x05 : 0x80); // border: white on full, unchanged on partial
  send1(0x22, full ? 0xF7 : 0xFF); // full or partial waveform
  send(0x20);
  // BUSY rises late: wait for it, or rows sent mid-refresh are ignored
  uint32_t t = millis();
  while (digitalRead(PIN_EPD_BUSY) == LOW) {
    if (millis() - t > 100) { // never rose: wait out the longest refresh
      busy_seen = false;
      delay(full ? 4000 : 1000);
      return full; // a missed partial: reset and redraw everything
    }
  }
  busy_seen = true;
  return wait_busy(10000);
}

static bool update_or_reset(bool full) {
  if (update(full)) return true;
  eink_begin();
  return false;
}

void eink_begin() {
  pinMode(PIN_EPD_CS, OUTPUT);
  digitalWrite(PIN_EPD_CS, HIGH);
  pinMode(PIN_EPD_DC, OUTPUT);
  pinMode(PIN_EPD_RST, OUTPUT);
  pinMode(PIN_EPD_BUSY, INPUT);
  SPI.begin();
  SPI.beginTransaction(SPISettings(4000000, MSBFIRST, SPI_MODE0));

  digitalWrite(PIN_EPD_RST, HIGH); delay(100);
  digitalWrite(PIN_EPD_RST, LOW); delay(2);
  digitalWrite(PIN_EPD_RST, HIGH); delay(100);
  // with a hung refresh (10 s) this must stay under the laptop's ACK_TIMEOUT_S
  wait_busy(2000);
  send(0x12); // software reset
  wait_busy(2000);
  send1(0x11, 0x03); // data entry: x then y increasing
  set_rows(0, SCREEN_H - 1);
}

// laptop rows are 1 = black, panel RAM is 1 = white
void eink_write_rows(uint16_t first_row, uint8_t count, const uint8_t* rows, bool both) {
  if (!count || first_row >= SCREEN_H) return;
  if (first_row + count > SCREEN_H) count = SCREEN_H - first_row;
  set_rows(first_row, first_row + count - 1);
  send(RAM_NEW, rows, (uint16_t)count * ROW_BYTES, true);
  if (!both) return;
  set_rows(first_row, first_row + count - 1);
  send(RAM_OLD, rows, (uint16_t)count * ROW_BYTES, true);
}

bool eink_refresh(bool full) { return update_or_reset(full); }

bool eink_clear() {
  eink_begin(); // hardware reset: forget whatever state the last run left
  fill_ram(RAM_NEW, 0xFF);
  fill_ram(RAM_OLD, 0xFF);
  return update_or_reset(true);
}

bool eink_busy_seen() { return busy_seen; }

uint8_t eink_busy() { return digitalRead(PIN_EPD_BUSY); }
