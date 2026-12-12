/*
every part reacting on its own, without the laptop app. also types keys that drive
faces.main --sim (window focused). serial monitor: 115200.

camera button -> shutter sound + click buzz + yellow led on for a moment, sends enter
encoder turn  -> a poke: head wiggle + squeak + buzz, sends p
encoder push  -> next face, sends f
shake (imu)   -> heart races + long buzz, sends s
movement      -> heart beats faster, buzzes along with the beat when excited

libraries: Keyboard, Servo, RotaryEncoder

wiring (5V = pro micro VCC, GND = pro micro GND):
  camera button   A0 <-> GND (diagonal legs of the button)
  shutter led     A1 -> 220 ohm -> yellow led long leg; short leg -> GND
  heart led       6 -> 220 ohm -> led long leg; short leg -> GND
  imu (gy-521)    VCC -> 5V, GND -> GND, SCL -> 3, SDA -> 2 (AD0, INT, XDA, XCL unconnected)
  servo           brown -> GND, red -> 5V, orange -> 7. 470 uF cap across red/brown (stripe to GND)
  vibration motor through the ULN2003 board (transistors + diodes built in): A2 -> IN1, board - -> GND,
                  board + -> 5V, jumper stays on. motor red -> 5V, motor black -> the white
                  socket's pin at the A end (OUT1). led A lights while the motor is on
  speaker         9 -> 150-220 ohm -> speaker red; black -> GND
  encoder         CLK -> 0, DT -> 1, + -> 5V, GND -> GND SW -> 14
  e-paper         SCK 15, DIN 16, CS 10, DC 8, RST 4, BUSY 5
pins must match firmware/face_terminal/config.h
*/
#include <Keyboard.h>
#include <RotaryEncoder.h>
#include <Servo.h>
#include <Wire.h>

#define PIN_CAMERA_BTN A0
#define PIN_SHUTTER_LED A1
#define PIN_MOTOR A2 // through the ULN2003 board, never direct
#define PIN_HEART 6 // needs pwm; servo takes 9/10's timer, tone takes 5's
#define PIN_SERVO 7
#define PIN_SPEAKER 9
#define PIN_ENC_A 0
#define PIN_ENC_B 1
#define PIN_ENC_SW 14 // MISO, free because the e-paper never talks back
#define IMU_ADDR 0x68 // AD0 low

#define SHUTTER_LED_MS 1500
#define SEND_KEYS 1 // 0 = don't type into the focused window

#define SHAKE_G 0.6 // acceleration this far from 1 g is a shake
#define SHAKE_COOLDOWN_MS 800
#define POKE_COOLDOWN_MS 800 // one spin = one poke
#define HEAD_CENTER 90 // servo degrees
#define CALM_BPM 60
#define EXCITED_BPM 160

Servo head;
RotaryEncoder encoder(PIN_ENC_A, PIN_ENC_B, RotaryEncoder::LatchMode::FOUR3);

// arduino inserts prototypes before the first function, so types go above it
struct Button {
  uint8_t pin;
  bool down;
  unsigned long changed;
};
struct Note { int hz; int ms; }; // hz 0 = rest; ms 0 ends the tune

// --- helpers ------------------------------------------------------------------
void sendKey(uint8_t k) {
  Serial.print("event: ");
  Serial.println(k == KEY_RETURN ? "camera" : k == 'p' ? "poke" : k == 's' ? "shake"
                 : "next face");
  if (SEND_KEYS) Keyboard.write(k);
}

Button cameraBtn = {PIN_CAMERA_BTN, false, 0};
Button encoderBtn = {PIN_ENC_SW, false, 0};

bool pressed(Button &b) { // true once per press, debounced
  bool now = digitalRead(b.pin) == LOW;
  if (now != b.down && millis() - b.changed > 20) {
    b.down = now;
    b.changed = millis();
    return now;
  }
  return false;
}

const Note SHUTTER[] = {{2400, 30}, {0, 30}, {1600, 60}, {0, 0}};
const Note SQUEAK[] = {{1200, 60}, {1800, 90}, {0, 0}};
const Note WHOA[] = {{600, 80}, {400, 80}, {300, 120}, {0, 0}};
const Note WAKE[] = {{400, 80}, {700, 80}, {1000, 120}, {0, 0}};
const Note *song = nullptr;
unsigned long noteEnds = 0;

void play(const Note *s) {
  song = s;
  noteEnds = 0;
}

void updateSound() {
  if (!song || millis() < noteEnds) return;
  if (song->ms == 0) { song = nullptr; noTone(PIN_SPEAKER); return; }
  if (song->hz) tone(PIN_SPEAKER, song->hz, song->ms);
  else noTone(PIN_SPEAKER);
  noteEnds = millis() + song->ms;
  song++;
}

unsigned long buzzUntil = 0;
void buzz(unsigned int ms) {
  buzzUntil = max(buzzUntil, millis() + ms);
}

bool imuOk = false;
float ax, ay, az, gyro; // g, deg/s

void imuBegin() {
  Wire.begin();
  Wire.beginTransmission(IMU_ADDR);
  Wire.write(0x6B); // power management: wake up
  Wire.write(0);
  imuOk = Wire.endTransmission() == 0;
}

void imuRead() {
  Wire.beginTransmission(IMU_ADDR);
  Wire.write(0x3B); // accel, temperature (v[3]), gyro; big-endian
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom(IMU_ADDR, 14) < 14) {
    imuOk = false;
    return;
  }
  int16_t v[7];
  for (int i = 0; i < 7; i++) {
    int hi = Wire.read();
    int lo = Wire.read();
    v[i] = (hi << 8) | lo;
  }
  ax = v[0] / 16384.0; ay = v[1] / 16384.0; az = v[2] / 16384.0;
  gyro = sqrt(sq(v[4] / 131.0) + sq(v[5] / 131.0) + sq(v[6] / 131.0));
  imuOk = true;
}

// --- state ----------------------------------------------------------------------
float excite = 0; // 0 calm .. 1 frantic
float headPos = HEAD_CENTER;
unsigned long wiggleStart = 0;
unsigned long lastShake = 0;
unsigned long beatStart = 0;

void setup() {
  Serial.begin(115200);
  pinMode(PIN_CAMERA_BTN, INPUT_PULLUP);
  pinMode(PIN_ENC_SW, INPUT_PULLUP);
  pinMode(PIN_SHUTTER_LED, OUTPUT);
  pinMode(PIN_MOTOR, OUTPUT);
  pinMode(PIN_HEART, OUTPUT);
  head.attach(PIN_SERVO);
  head.write(HEAD_CENTER);
  imuBegin();
  Keyboard.begin();
  play(WAKE);
}

void loop() {
  unsigned long now = millis();
  static unsigned long lastTick = 0;
  if (now - lastTick < 20) {
    encoder.tick();
    updateSound();
    return;
  }
  float dt = (now - lastTick) / 1000.0;
  lastTick = now;
  encoder.tick();

  static unsigned long shutterUntil = 0;
  if (pressed(cameraBtn)) {
    sendKey(KEY_RETURN);
    shutterUntil = now + SHUTTER_LED_MS;
    play(SHUTTER);
    buzz(40);
  }
  if (pressed(encoderBtn)) sendKey('f');
  digitalWrite(PIN_SHUTTER_LED, now < shutterUntil ? HIGH : LOW);

  static long encPos = 0;
  static unsigned long lastPoke = 0;
  long p = encoder.getPosition();
  if (p != encPos) {
    encPos = p;
    if (!lastPoke || now - lastPoke > POKE_COOLDOWN_MS) {
      lastPoke = now;
      sendKey('p');
      play(SQUEAK);
      buzz(80);
      wiggleStart = now;
      excite = min(1.0, excite + 0.3);
    }
  }

  if (!imuOk) imuBegin();
  if (imuOk) {
    imuRead();
    float jolt = fabs(sqrt(ax * ax + ay * ay + az * az) - 1.0);
    excite = max(excite, constrain(jolt * 1.2 + gyro / 400.0, 0, 1));
    if (jolt > SHAKE_G && now - lastShake > SHAKE_COOLDOWN_MS) {
      lastShake = now;
      sendKey('s');
      play(WHOA);
      buzz(300);
      excite = 1;
    }
  }
  excite = max(0.0, excite - dt * 0.15);

  float target = HEAD_CENTER;
  unsigned long w = now - wiggleStart;
  if (wiggleStart && w < 600) target += 25 * sin(w / 40.0) * (1 - w / 600.0);
  headPos += (target - headPos) * 0.2;
  static int written = HEAD_CENTER;
  if ((int)headPos != written) {
    written = (int)headPos;
    head.write(written);
  }

  float bpm = CALM_BPM + (EXCITED_BPM - CALM_BPM) * excite;
  unsigned long period = 60000.0 / bpm;
  if (now - beatStart >= period) {
    beatStart = now;
    if (excite > 0.6) buzz(25);
  }
  unsigned long t = now - beatStart;
  float glow = 0;
  if (t < 120) glow = 1.0 - t / 120.0;
  else if (t >= 200 && t < 300) glow = 0.6 * (1.0 - (t - 200) / 100.0);
  analogWrite(PIN_HEART, 10 + glow * 245);

  digitalWrite(PIN_MOTOR, now < buzzUntil ? HIGH : LOW);
  updateSound();

  static unsigned long lastPrint = 0;
  if (now - lastPrint > 500) {
    lastPrint = now;
    Serial.print("imu "); Serial.print(imuOk ? "ok" : "MISSING");
    Serial.print("  excite "); Serial.println(excite, 2);
  }
}
