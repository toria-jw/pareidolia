/*
checks the waveshare 4.2" e-paper wiring and panel version. serial monitor: 115200.

  V1 (UC8176 / IL0398): BUSY is LOW while busy
  V2 (SSD1683):         BUSY is HIGH while busy

expect: black square top-left, stripes on the top half, checkerboard below.
wiring: SCK 15, DIN 16, CS 10, DC A0, RST A1, BUSY 14
*/
#include <SPI.h>

#define PANEL 0 // 0 = auto-detect, 1 = V1, 2 = V2
#define PIN_CS 10
#define PIN_DC A0
#define PIN_RST A1
#define PIN_BUSY 14
#define W 400
#define H 300
#define ROW_BYTES (W / 8)

void cmd(uint8_t c) {
  digitalWrite(PIN_DC, LOW);
  digitalWrite(PIN_CS, LOW);
  SPI.transfer(c);
  digitalWrite(PIN_CS, HIGH);
}
void data(uint8_t d) {
  digitalWrite(PIN_DC, HIGH);
  digitalWrite(PIN_CS, LOW);
  SPI.transfer(d);
  digitalWrite(PIN_CS, HIGH);
}

// returns ms waited, or -1 on timeout
long waitIdle(int idleLevel, unsigned long timeoutMs) {
  unsigned long t = millis();
  while (digitalRead(PIN_BUSY) != idleLevel) {
    if (millis() - t > timeoutMs) return -1;
    delay(1);
  }
  return millis() - t;
}

void hwReset() {
  digitalWrite(PIN_RST, HIGH); delay(100);
  digitalWrite(PIN_RST, LOW); delay(2);
  digitalWrite(PIN_RST, HIGH); delay(100);
}

// 8 pixels per byte, 1 = white
uint8_t pattern(uint16_t xb, uint16_t y) {
  if (xb < 6 && y < 48) return 0x00;
  if (y < H / 2) return (xb / 3) % 2 ? 0x00 : 0xFF;
  return ((xb / 3) + (y / 24)) % 2 ? 0x00 : 0xFF;
}

void report(const char *step, long ms) {
  Serial.print(step);
  if (ms < 0) Serial.println(": TIMEOUT (BUSY never went idle)");
  else { Serial.print(": ok, "); Serial.print(ms); Serial.println(" ms"); }
}

// --- V1: UC8176 ---------------------------------------------------------------
void runV1() {
  hwReset();
  cmd(0x01); data(0x03); data(0x00); data(0x2B); data(0x2B); // power setting
  cmd(0x06); data(0x17); data(0x17); data(0x17); // booster soft start
  cmd(0x04); // power on
  report("V1 power on", waitIdle(HIGH, 3000));
  cmd(0x00); data(0x1F); // panel setting: black/white, OTP waveforms
  cmd(0x61); data(W >> 8); data(W & 0xFF); data(H >> 8); data(H & 0xFF); // resolution
  cmd(0x50); data(0x97); // vcom / data interval
  cmd(0x10); // old image
  for (uint32_t i = 0; i < (uint32_t)ROW_BYTES * H; i++) data(0xFF);
  cmd(0x13); // new image
  for (uint16_t y = 0; y < H; y++)
    for (uint16_t xb = 0; xb < ROW_BYTES; xb++) data(pattern(xb, y));
  cmd(0x12); delay(100);
  report("V1 refresh", waitIdle(HIGH, 30000));
  cmd(0x02); waitIdle(HIGH, 3000); // power off
  cmd(0x07); data(0xA5);
}

// --- V2: SSD1683 ----------------------------------------------------------------
void runV2() {
  hwReset();
  report("V2 reset", waitIdle(LOW, 3000));
  cmd(0x12); // software reset
  report("V2 sw reset", waitIdle(LOW, 3000));
  cmd(0x21); data(0x40); data(0x00); // display update control
  cmd(0x3C); data(0x05); // border waveform
  cmd(0x11); data(0x03); // data entry: x+, y+
  cmd(0x44); data(0x00); data(ROW_BYTES - 1); // ram x window
  cmd(0x45); data(0x00); data(0x00); data((H - 1) & 0xFF); data((H - 1) >> 8); // ram y window
  cmd(0x4E); data(0x00); // ram x counter
  cmd(0x4F); data(0x00); data(0x00); // ram y counter
  cmd(0x24); // new image
  for (uint16_t y = 0; y < H; y++)
    for (uint16_t xb = 0; xb < ROW_BYTES; xb++) data(pattern(xb, y));
  cmd(0x4E); data(0x00);
  cmd(0x4F); data(0x00); data(0x00);
  cmd(0x26); // old image
  for (uint32_t i = 0; i < (uint32_t)ROW_BYTES * H; i++) data(0xFF);
  cmd(0x22); data(0xF7); // full update sequence
  cmd(0x20);
  report("V2 refresh", waitIdle(LOW, 30000));
  cmd(0x10); data(0x01);
}

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 4000) {}
  pinMode(PIN_CS, OUTPUT); digitalWrite(PIN_CS, HIGH);
  pinMode(PIN_DC, OUTPUT);
  pinMode(PIN_RST, OUTPUT);
  pinMode(PIN_BUSY, INPUT);
  SPI.begin();
  SPI.beginTransaction(SPISettings(4000000, MSBFIRST, SPI_MODE0));

  Serial.println("eink_test");
  Serial.print("BUSY before reset: "); Serial.println(digitalRead(PIN_BUSY) ? "HIGH" : "LOW");
  hwReset();
  delay(200);
  int idle = digitalRead(PIN_BUSY);
  Serial.print("BUSY idle after reset: "); Serial.println(idle ? "HIGH" : "LOW");

  int panel = PANEL ? PANEL : (idle ? 1 : 2);
  Serial.print(PANEL ? "forced panel V" : "guessing panel V"); Serial.println(panel);
  unsigned long t = millis();
  if (panel == 1) runV1(); else runV2();
  Serial.print("done in "); Serial.print(millis() - t); Serial.println(" ms");
  Serial.println("expect: black square top-left, stripes on top half, checkerboard bottom half");
}

void loop() {}
