#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <Wire.h>
#include <Adafruit_DRV2605.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Preferences.h>
#include <esp_sleep.h>
#include <new>

#include "battery.h"
#include "capture.h"
#include "emg_adc.h"
#include "fatigue_pipeline.h"
#include "rep_counter.h"
#include "warning_cues.h"

// 1 = binary USB capture for tools/record.py and pipeline.lab, 0 = normal text logs.
// Can be set at build time without editing: --build-property "compiler.cpp.extra_flags=-DCAPTURE_MODE=1"
// (not build.extra_flags: that replaces the board's own flags and breaks the Adafruit libraries)
#ifndef CAPTURE_MODE
#define CAPTURE_MODE 0
#endif
#define CAPTURE_BAUD 921600

#if CAPTURE_MODE
#define LOGF(...) do {} while (0)
#define LOGLN(...) do {} while (0)
#else
#define LOGF(...) Serial.printf(__VA_ARGS__)
#define LOGLN(...) Serial.println(__VA_ARGS__)
#endif

#define DEVICE_NAME        "Hercules Fatigue Monitor"
#define SERVICE_UUID       "7fc2f476-4996-49df-b915-54e84d61fedb"
#define IMU_CHAR_UUID      "beb5483e-36e1-4688-b7f5-ea07361b26a8"
#define EMG_CHAR_UUID      "53e27fb3-6de1-4f27-8303-d663c79b818b"
#define REP_CHAR_UUID      "65719722-b91f-43b3-adbc-7c455a80c50c"
#define CONTROL_CHAR_UUID  "6ea4a8f9-f607-48e5-9fee-31dd5c8f10e9"
#define LIFT_CHAR_UUID     "d1cb6c95-991f-4973-8bdf-d257c69b0c1c"
#define BATTERY_CHAR_UUID  "45355fed-a1e1-4bd6-b0ea-e630d8626fb2"

#ifndef EMG_PIN
#define EMG_PIN            1    // XIAO A0 / D0 (the dev kit used in sensor testing had RAW on GPIO 4)
#endif
#define IMU_SDA_PIN        5    // XIAO D4, shared with DRV2605L
#define IMU_SCL_PIN        6    // XIAO D5, shared with DRV2605L
#define BATTERY_PIN        2    // XIAO A1 / D1: the battery sense divider's midpoint (wire W15)
#define POWER_OFF_PIN      4    // XIAO D3: the Pololu switch's OFF input (wire W3); HIGH turns it all off
#define SNAPSHOT_PERIOD_MS 100  // EMG: 10 snapshots/s
#define IMU_PERIOD_MS      20   // IMU: 50 Hz

// Model v1 (fatigue_pipeline.h) predicts, per lift, the seconds until form breaks down (the stop
// point) and raises a 2-rep and a 1-rep warning. The haptic buzzes on the 2-rep warning.
// The rep counter (rep_counter.h) still runs: its gyro bias is removed from every IMU reading, as in
// the recordings model v1 was trained on, and the capture stream keeps its TURN / REP frames.

BLECharacteristic *imuChar;
BLECharacteristic *emgChar;
BLECharacteristic *repChar;
BLECharacteristic *controlChar;
BLECharacteristic *liftChar;
BLECharacteristic *batteryChar;
volatile bool connected = false;

// ---- Exercise state

// The board idles until the app starts an exercise: the app writes CONTROL_START (1) to the control
// characteristic when the user taps Start, and CONTROL_STOP (0) when the set ends (n / e on serial do
// the same). Idle means sensors off (ADC stopped, IMU asleep), no model, no streaming and the CPU at
// 80 MHz, while BLE stays up so the app can start it. It also idles after IDLE_AFTER_MS without a
// lift. The characteristic reads and notifies the state (1 exercising, 0 idle).
// Capture mode never idles: the lab kit needs the sensors running and sends SET / END itself.
constexpr uint8_t CONTROL_STOP = 0, CONTROL_START = 1;
constexpr uint32_t IDLE_AFTER_MS = 5 * 60 * 1000;
constexpr uint32_t IDLE_CPU_MHZ = 80, ACTIVE_CPU_MHZ = 240;
bool exercising = false;
volatile int pendingControl = -1;  // set by the BLE task, acted on in loop()
uint32_t lastActivityMs = 0;
uint32_t lastImuReadUs = 0;

Adafruit_MPU6050 mpu;
bool imuFound = false;
RepCounter repCounter;

EmgAdc emgAdc;
bool emgFound = false;
capture::Writer captureOut(Serial);
capture::EmgBlocks emgBlocks;

// ---- model v1

// What the board keeps of the pipeline's output: the latest lift and prediction.
struct BoardObserver : PipelineObserver {
  void angle(const angle_v1::AngleSample &s);
  void row(const features_v1::Row &r);
  void prediction(const features_v1::Row &r, const predict_v1::Output &o);
};
BoardObserver boardObserver;
FatiguePipeline<BoardObserver> *pipeline = nullptr;  // ~300 KB, in PSRAM (setup)
constexpr int BINS_BUDGET = 256;  // bins backlog per loop: keeps the loop short enough for the ADC

uint16_t liftsInSet = 0;
float lastTopDeg = NAN;
float lastSecondsLeft = NAN;  // NaN until the first prediction of the set
bool warn2 = false, warn1 = false;
cues::WarningCues warningCues;  // the haptic's 2-left / 1-left / stop cues (warning_cues.h)
float liveAngleDeg = NAN;       // the model's forearm angle from hanging, latest IMU sample
int8_t liveDirection = 0;       // +1 lifting, -1 lowering
Preferences prefs;

// Only notes the command: the BLE task mustn't touch the sensors or the model.
class ControlCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic *c) override {
    String v = c->getValue();
    if (v.length() >= 1) pendingControl = (uint8_t)v[0] == CONTROL_STOP ? CONTROL_STOP : CONTROL_START;
  }
};

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *server) override {
    connected = true;
    LOGLN("Central connected");
  }

  void onDisconnect(BLEServer *server) override {
    connected = false;
    LOGLN("Central disconnected, advertising again");
    BLEDevice::startAdvertising();
  }
};

void putU16(uint8_t *p, uint16_t v) {
  p[0] = v & 0xFF;
  p[1] = (v >> 8) & 0xFF;
}

void putI16(uint8_t *p, int16_t v) {
  putU16(p, (uint16_t)v);
}

void putU32(uint8_t *p, uint32_t v) {
  putU16(p, v & 0xFFFF);
  putU16(p + 2, v >> 16);
}

// ---- EMG ----

uint32_t count = 0;
uint32_t sum = 0;
uint64_t sumSq = 0;
uint16_t minMv = UINT16_MAX;
uint16_t maxMv = 0;

void addSample(uint16_t mv) {
  count++;
  sum += mv;
  sumSq += (uint32_t)mv * mv;
  if (mv < minMv) minMv = mv;
  if (mv > maxMv) maxMv = mv;
}

void sendSnapshot(uint32_t now) {
  if (count == 0) return;

  uint16_t mean = (sum + count / 2) / count;
  uint64_t n2Var = (uint64_t)count * sumSq - (uint64_t)sum * sum;
  uint16_t rms = lround(sqrt((double)n2Var) / count);

  // Timestamp, sample count, mean, RMS, min and max. Voltages are in mV.
  uint8_t pkt[14];
  putU32(pkt, now);
  putU16(pkt + 4, count);
  putU16(pkt + 6, mean);
  putU16(pkt + 8, rms);
  putU16(pkt + 10, minMv);
  putU16(pkt + 12, maxMv);

  emgChar->setValue(pkt, sizeof(pkt));
  if (connected) emgChar->notify();

  static uint32_t sent = 0;  // a uint8_t wrapped every 256 and logged twice
  if (++sent % (1000 / SNAPSHOT_PERIOD_MS) == 0) {
    LOGF("t=%lu emg: mean=%umV rms=%umV min=%umV max=%umV | ",
         now, mean, rms, minMv, maxMv);

    if (imuFound) {
      LOGF("imu: angle=%.0f reps=%u%s", repCounter.angleDeg(),
           repCounter.reps(), repCounter.isStill() ? " still" : "");
    } else {
      LOGF("imu: not found");
    }

    LOGLN(connected ? " [connected]" : "");
  }

  count = 0;
  sum = 0;
  sumSq = 0;
  minMv = UINT16_MAX;
  maxMv = 0;
}

void onEmgSample(float mv, uint8_t clipped) {
  addSample(lroundf(mv));
  // The model gets the EMG exactly as the capture frames carry it (0.1 mV, as it was trained on).
  if (pipeline) {
    const float v = mv * capture::EMG_PER_MV + 0.5f;
    const uint16_t q = v <= 0 ? 0 : v >= 65535 ? 65535 : (uint16_t)v;
    pipeline->addEmg(emgAdc.samples() - 1, (float)q / capture::EMG_PER_MV);
  }

#if CAPTURE_MODE
  if (emgBlocks.add(emgAdc.samples() - 1, mv, clipped)) {
    captureOut.send(capture::EMG, emgBlocks.payload, Serial.availableForWrite());
  }
#endif
}

// ---- USB capture frames ----

#if CAPTURE_MODE
void sendStatus(uint32_t now) {
  capture::Payload p;
  p.u8(capture::VERSION);
  p.u16(emgAdc.outHz());
  p.u16(emgAdc.adcHz());
  p.u16(1000 / IMU_PERIOD_MS);
  p.u16(capture::EMG_PER_MV);
  p.u32(emgAdc.samples());
  p.u32(now);
  p.u32(emgAdc.overflows());
  p.u32(captureOut.dropped);
  captureOut.send(capture::STATUS, p, Serial.availableForWrite());
}

void sendImuFrame(uint32_t stamp, Vec3 a, Vec3 wc) {
  capture::Payload p;
  p.u32(stamp);
  p.i16((int16_t)(a.x * 1000));
  p.i16((int16_t)(a.y * 1000));
  p.i16((int16_t)(a.z * 1000));
  p.i16((int16_t)(wc.x * 10));
  p.i16((int16_t)(wc.y * 10));
  p.i16((int16_t)(wc.z * 10));
  p.f32(repCounter.angleDeg());
  p.u8(repCounter.isStill());
  captureOut.send(capture::IMU, p, Serial.availableForWrite());
}

void sendTurnFrame(TurningPoint t) {
  capture::Payload p;
  p.u32(t.stamp);
  p.f32(t.angleDeg);
  p.i8(t.top);
  captureOut.send(capture::TURN, p, Serial.availableForWrite());
}

void sendRepFrame(uint32_t stamp) {
  capture::Payload p;
  p.u32(stamp);
  p.u16(repCounter.reps());
  p.u16(lroundf(repCounter.romDeg() * 10));
  captureOut.send(capture::REP, p, Serial.availableForWrite());
}

void sendLiftFrame(const features_v1::Row &r, const predict_v1::Output *o) {
  capture::Payload p;
  p.u32(emgAdc.samples());
  p.u16(liftsInSet);
  p.u8((r.isBaseline ? 1 : 0) | (r.emgOk == 1.0f ? 2 : 0) | (o ? 4 : 0) | (o && o->warn2 ? 8 : 0) |
       (o && o->warn1 ? 16 : 0) | (pipeline->calibrated() ? 32 : 0) | (pipeline->overflowed() ? 64 : 0));
  p.f32((float)r.tStart);
  p.f32((float)r.tKnown);
  p.f32(r.topDeg);
  p.f32(r.peakDps);
  p.f32(r.tremorDps);
  p.f32(r.rmsMv);
  p.f32(r.mdfRatio);
  p.f32(r.loudRatio);
  p.f32(r.speedLoss);
  p.f32(r.topChange);
  p.f32(r.tremorRatio);
  p.f32(o ? o->secondsLeft : NAN);
  captureOut.send(capture::LIFT, p, Serial.availableForWrite());
}

void sendCalFrame(bool ok) {
  capture::Payload p;
  p.u8(ok);
  p.u8(pipeline ? pipeline->calibration().nLines : 0);
  p.f32(pipeline ? pipeline->calibration().noiseMv : NAN);
  captureOut.send(capture::CAL, p, Serial.availableForWrite());
}
#endif

// ---- IMU and reps ----

bool startImu() {
  if (!mpu.begin(0x68, &Wire) && !mpu.begin(0x69, &Wire)) return false;

  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
  return true;
}

void sendReps(uint32_t now) {
  // Timestamp, lifts this set and the last lift's top angle in tenths of a degree (bytes 0-7, as
  // before), then model v1: seconds until the stop point in tenths (0xFFFF until it has a prediction),
  // a reserved byte (0xFF; was the old model's % through the set), and flags (bit 0: the 2-rep
  // warning, bit 1: the 1-rep warning, bit 2: calibrated, bit 3: stop, the lift after the 1-rep
  // warning; see warning_cues.h).
  uint16_t left10 = isnan(lastSecondsLeft) ? 0xFFFF : (uint16_t)lroundf(fminf(lastSecondsLeft, 6000) * 10);
  uint8_t pkt[12];
  putU32(pkt, now);
  putU16(pkt + 4, liftsInSet);
  putU16(pkt + 6, isnan(lastTopDeg) ? 0 : (uint16_t)lroundf(lastTopDeg * 10));
  putU16(pkt + 8, left10);
  pkt[10] = 0xFF;
  pkt[11] = (warn2 ? 1 : 0) | (warn1 ? 2 : 0) | (pipeline && pipeline->calibrated() ? 4 : 0) |
            (warningCues.stopped() ? 8 : 0);

  repChar->setValue(pkt, sizeof(pkt));
  if (connected) repChar->notify();
}

// Model v1's measurements of one lift, for the app (the rep packet has the prediction). 19 bytes, so
// it fits the default BLE packet. Little-endian; a missing value (NaN) is 0xFFFF / 0x8000:
//   [0..1]   u16 lift number in the set
//   [2]      flags: bit 0 baseline lift (one of the set's first 3), bit 1 EMG usable on this lift,
//            bit 2 EMG dead (no EMG features for the rest of the set), bit 3 hanging angle found,
//            bit 4 something in the pipeline ran out of room
//   [3..4]   i16 top angle (0.1 deg)
//   [5..6]   u16 peak turning speed (0.1 deg/s)
//   [7..8]   u16 EMG RMS (0.1 mV)
//   [9..10]  u16 EMG middle frequency vs the first 3 lifts (x1000)
//   [11..12] u16 EMG loudness vs the first 3 lifts (x1000)
//   [13..14] i16 speed loss vs the first 3 lifts (x1000)
//   [15..16] i16 top angle change vs the first 3 lifts (0.1 deg)
//   [17..18] u16 tremor vs the first 3 lifts (x1000)
void putScaledU16(uint8_t *p, float v, float scale) {
  putU16(p, isnan(v) ? 0xFFFF : (uint16_t)fminf(fmaxf(lroundf(v * scale), 0), 65534));
}

void putScaledI16(uint8_t *p, float v, float scale) {
  putI16(p, isnan(v) ? INT16_MIN : (int16_t)fminf(fmaxf(lroundf(v * scale), -32767), 32767));
}

void sendLift(const features_v1::Row &r) {
  uint8_t pkt[19];
  putU16(pkt, liftsInSet);
  pkt[2] = (r.isBaseline ? 1 : 0) | (r.emgOk == 1.0f ? 2 : 0) | (isnan(r.emgOk) ? 4 : 0) |
           (pipeline->hangKnown() ? 8 : 0) | (pipeline->overflowed() ? 16 : 0);
  putScaledI16(pkt + 3, r.topDeg, 10);
  putScaledU16(pkt + 5, r.peakDps, 10);
  putScaledU16(pkt + 7, r.rmsMv, 10);
  putScaledU16(pkt + 9, r.mdfRatio, 1000);
  putScaledU16(pkt + 11, r.loudRatio, 1000);
  putScaledI16(pkt + 13, r.speedLoss, 1000);
  putScaledI16(pkt + 15, r.topChange, 10);
  putScaledU16(pkt + 17, r.tremorRatio, 1000);
  liftChar->setValue(pkt, sizeof(pkt));
  if (connected) liftChar->notify();
}

void playCue(cues::Cue cue);

// A lift from model v1. Baseline lifts (the set's first 3) get no prediction: they're what the
// rest is compared with.
void BoardObserver::row(const features_v1::Row &r) {
  liftsInSet++;
  lastActivityMs = millis();
  lastTopDeg = r.topDeg;
  if (!r.isBaseline) return;  // the prediction() call that follows does the rest
  LOGF("Lift %u: baseline (%u of %d), top %.0f deg, peak %.0f deg/s, emg %.1f mV\n", liftsInSet, liftsInSet,
       model_v1::FEATURES_BASELINE_LIFTS, r.topDeg, r.peakDps, r.rmsMv);
#if CAPTURE_MODE
  sendLiftFrame(r, nullptr);
#endif
  sendLift(r);
  sendReps(millis());
}

void BoardObserver::angle(const angle_v1::AngleSample &s) {
  liveAngleDeg = s.angleDeg;
  liveDirection = s.direction;
}

void BoardObserver::prediction(const features_v1::Row &r, const predict_v1::Output &o) {
  lastSecondsLeft = o.secondsLeft;
  warn2 = o.warn2;
  warn1 = o.warn1;
  [[maybe_unused]] const cues::Cue cue = warningCues.onPrediction(o.warn2, o.warn1);
#if !CAPTURE_MODE
  // Data collection (capture mode) stays silent: a buzz would cue the participant and change when
  // they stop (the label), and the motor shakes the wrist IMU. The normal build still buzzes.
  playCue(cue);
#endif
  [[maybe_unused]] static const char *const cueNames[] = {"", "  ** 2 REPS LEFT **", "  ** 1 REP LEFT **", "  ** STOP **"};
  LOGF("Lift %u: %.1f s to the stop point%s | speed loss %.2f, top %+.0f deg, tremor x%.2f, emg mdf x%.3f, "
       "loud x%.2f\n", liftsInSet, o.secondsLeft, cueNames[cue], r.speedLoss, r.topChange, r.tremorRatio,
       r.mdfRatio, r.loudRatio);
#if CAPTURE_MODE
  sendLiftFrame(r, &o);
#endif
  sendLift(r);
  sendReps(millis());
}

void startSet() {
  if (!pipeline) return;
  if (pipeline->active()) pipeline->endSet();
  pipeline->newSet(emgFound ? emgAdc.samples() : millis() * 2, model_v1::EMG_FS, BINS_BUDGET);
  liftsInSet = 0;
  lastTopDeg = lastSecondsLeft = NAN;
  warn2 = warn1 = false;
  warningCues.reset();
  liveAngleDeg = NAN;
  liveDirection = 0;
  sendReps(millis());
}

void endSet() {
  if (pipeline) pipeline->endSet();
}

void sendState() {
  uint8_t state = exercising ? CONTROL_START : CONTROL_STOP;
  controlChar->setValue(&state, 1);
  if (connected) controlChar->notify();
}

// Wakes the sensors (if idle) and starts a new set.
void startExercise() {
#if !CAPTURE_MODE
  if (!exercising) {
    setCpuFrequencyMhz(ACTIVE_CPU_MHZ);
    if (imuFound) {
      mpu.enableSleep(false);
      delay(50);  // the gyro settles
    }
    if (emgFound) emgAdc.resume();
    lastImuReadUs = micros();  // the rep counter mustn't integrate across the idle time
    LOGLN("Exercise started: sensors on");
  }
#endif
  exercising = true;
  lastActivityMs = millis();
  startSet();
  sendState();
}

// Ends the set and, except in capture mode, idles.
void stopExercise(const char *why) {
  endSet();
#if !CAPTURE_MODE
  if (exercising) {
    exercising = false;
    if (emgFound) emgAdc.pause();
    if (imuFound) mpu.enableSleep(true);
    setCpuFrequencyMhz(IDLE_CPU_MHZ);
    LOGF("Idle (%s): sensors off until the app starts an exercise\n", why);
  }
#endif
  sendState();
}

void readImu(uint32_t now) {
  uint32_t nowUs = micros();
  float dt = (nowUs - lastImuReadUs) / 1e6f;
  lastImuReadUs = nowUs;

  sensors_event_t accel, gyro, temp;
  mpu.getEvent(&accel, &gyro, &temp);

  Vec3 a = {
    accel.acceleration.x / SENSORS_GRAVITY_STANDARD,
    accel.acceleration.y / SENSORS_GRAVITY_STANDARD,
    accel.acceleration.z / SENSORS_GRAVITY_STANDARD
  };

  const float degPerRad = RAD_TO_DEG;
  Vec3 w = {
    gyro.gyro.x * degPerRad,
    gyro.gyro.y * degPerRad,
    gyro.gyro.z * degPerRad
  };

  // EMG sample index, or 2 kHz from millis() if the ADC isn't running.
  uint32_t stamp = emgFound ? emgAdc.samples() : now * 2;
  uint32_t turnsBefore = repCounter.turnCount();
  bool rep = repCounter.update(a, w, dt, stamp);
  Vec3 wc = w - repCounter.gyroBias();

  // Model v1 gets the IMU exactly as the capture frames carry it (milli-g and 0.1 deg/s, truncated,
  // bias removed): that's what it was trained on.
  if (pipeline) {
    const float aq[3] = {(int16_t)(a.x * 1000) / 1000.0f, (int16_t)(a.y * 1000) / 1000.0f, (int16_t)(a.z * 1000) / 1000.0f};
    const float wq[3] = {(int16_t)(wc.x * 10) / 10.0f, (int16_t)(wc.y * 10) / 10.0f, (int16_t)(wc.z * 10) / 10.0f};
    pipeline->addImu(stamp, aq, wq);
  }

#if CAPTURE_MODE
  if (repCounter.turnCount() != turnsBefore) sendTurnFrame(repCounter.lastTurn());
  if (rep) sendRepFrame(stamp);
#else
  (void)turnsBefore;
  (void)rep;
#endif

#if CAPTURE_MODE
  sendImuFrame(stamp, a, wc);
#endif

  // Timestamp, acceleration in milli-g and gyro in tenths of a degree/s, then the model's forearm
  // angle from hanging in tenths of a degree (0x8000 until it has found the arm hanging) and which
  // way it's moving (+1 lifting, -1 lowering, 0 neither). Apps that read 16 bytes still work.
  uint8_t pkt[19];
  putU32(pkt, now);
  putI16(pkt + 4,  (int16_t)(a.x * 1000));
  putI16(pkt + 6,  (int16_t)(a.y * 1000));
  putI16(pkt + 8,  (int16_t)(a.z * 1000));
  putI16(pkt + 10, (int16_t)(wc.x * 10));
  putI16(pkt + 12, (int16_t)(wc.y * 10));
  putI16(pkt + 14, (int16_t)(wc.z * 10));
  const bool angleKnown = pipeline && pipeline->hangKnown() && !isnan(liveAngleDeg);
  putI16(pkt + 16, angleKnown ? (int16_t)lroundf(fminf(fmaxf(liveAngleDeg, -3000), 3000) * 10) : INT16_MIN);
  pkt[18] = (uint8_t)(angleKnown ? liveDirection : 0);

  imuChar->setValue(pkt, sizeof(pkt));
  if (connected) imuChar->notify();
}

// ---- DRV2605L haptic ----

// Plays the buzz patterns in warning_cues.h, a step at a time, without blocking the loop.
constexpr uint8_t HAPTIC_TEST_STRENGTH = 60;  // of 127: 60 / 127 x 2.50 Vrms = 1.18 Vrms (see below)

// The LRA (Vybronics VLV101040A) is wide-band, and its datasheet says drivers that track resonance
// ("auto-resonance") can't be used with it. The DRV2605L's LRA mode does that unless LRA_OPEN_LOOP is
// set, and a chip left active in that mode picks up the LRA's own motion (a knock) and keeps it
// buzzing. So: open loop at a fixed frequency near the LRA's strongest response (~170 Hz), full
// scale held to the LRA's 2.5 Vrms rating, and the chip in standby between buzzes.
// Numbers from the DRV2605L datasheet (SLOS854D): equation 2 (frequency), equation 7 (RMS voltage).
constexpr uint8_t DRV_REG_OL_LRA_PERIOD = 0x20;  // not in the Adafruit library's names
constexpr uint8_t DRV_STANDBY = 0x40;            // mode register (0x01) bit 6
constexpr uint8_t DRV_LRA_OPEN_LOOP = 0x01;      // control3 (0x1D) bit 0
constexpr uint8_t HAPTIC_OL_PERIOD = 60;         // 1 / (60 x 98.49 us) = 169 Hz
constexpr uint8_t HAPTIC_OD_CLAMP = 126;         // 21.32 mV x 126 x sqrt(1 - 169 x 800e-6) = 2.50 Vrms
                                                 // at full scale (the chip's default, 140, is 2.78)

Adafruit_DRV2605 haptic;
bool hapticFound = false;
const cues::Step *hapticSteps = nullptr;  // the pattern playing, null when quiet
uint8_t hapticCount = 0, hapticStep = 0;
bool hapticOn = false;
uint32_t hapticSinceMs = 0;

template <size_t N>
void playPattern(const cues::Step (&steps)[N]) {
  if (!hapticFound) return;
  hapticSteps = steps;
  hapticCount = N;
  hapticStep = 0;
  hapticOn = true;
  hapticSinceMs = millis();
  haptic.setRealtimeValue(HAPTIC_TEST_STRENGTH);
  haptic.setMode(DRV2605_MODE_REALTIME);  // out of standby: plays the value above
}

// Starts one buzz; updateHaptic() ends it without blocking the loop.
void startHapticPulse() { playPattern(cues::PULSE_PATTERN); }

void playCue(cues::Cue cue) {
  switch (cue) {
    case cues::TWO_LEFT: playPattern(cues::TWO_LEFT_PATTERN); break;
    case cues::ONE_LEFT: playPattern(cues::ONE_LEFT_PATTERN); break;
    case cues::STOP: playPattern(cues::STOP_PATTERN); break;
    case cues::NONE: break;
  }
}

void updateHaptic(uint32_t now) {
  if (!hapticSteps) return;
  const cues::Step &step = hapticSteps[hapticStep];
  if (hapticOn && now - hapticSinceMs >= step.onMs) {
    haptic.setRealtimeValue(0);
    haptic.setMode(DRV2605_MODE_REALTIME | DRV_STANDBY);  // standby until the next buzz
    hapticOn = false;
    hapticSinceMs = now;
  } else if (!hapticOn && now - hapticSinceMs >= step.offMs) {
    if (++hapticStep >= hapticCount) {
      hapticSteps = nullptr;  // done
      return;
    }
    haptic.setRealtimeValue(HAPTIC_TEST_STRENGTH);
    haptic.setMode(DRV2605_MODE_REALTIME);  // out of standby
    hapticOn = true;
    hapticSinceMs = now;
  }
}

// ---- Battery and power off ----

// The battery is read on A1 (battery.h has the circuit, the thresholds and the % curve), but only
// while the board idles. A1 is on ADC1, as the EMG is, and while the EMG's DMA samples it holds ADC1:
// a one-shot read fails then, and pausing the DMA for one would put a gap in the EMG the model sees.
// Idle readings are also the better ones, with the battery lightly loaded. Between sets the board
// idles (the app's End set, or 5 minutes without a lift), so the level is never older than a set.
// Capture mode never idles: it reads once, at boot (the lab kit runs it from a laptop's USB anyway).
constexpr uint32_t BATTERY_PERIOD_MS = 5000;
constexpr int BATTERY_SAMPLES = 32;               // averaged per reading
constexpr uint32_t OFF_COMMAND_DELAY_MS = 10000;  // the off command waits this long: time to unplug USB
constexpr uint64_t OFF_RETRY_S = 60;              // still on after the switch turned off: sleep this long

battery::Monitor batteryMonitor;
uint32_t batteryReadMs = 0;  // when the last good reading was taken
uint32_t lastBatteryTryMs = 0;
bool poweringOff = false;
bool offPending = false;
uint32_t offRequestedMs = 0;

// A computer on the USB port (it sends USB frames; a charger or power bank doesn't). The board runs
// from USB then, so it never turns itself off for a low battery.
bool usbHost() {
#if ARDUINO_USB_MODE && ARDUINO_USB_CDC_ON_BOOT
  return Serial.isPlugged();
#else
  return false;
#endif
}

// Battery mV from the divider on A1, BATTERY_SAMPLES one-shot readings averaged (C3 on the midpoint
// keeps them steady). Reads ~0 if the EMG's DMA holds the ADC: battery::Monitor ignores that.
float readBatteryMv() {
  uint32_t sum = 0;
  for (int i = 0; i < BATTERY_SAMPLES; i++) sum += analogReadMilliVolts(BATTERY_PIN);
  return (float)sum / BATTERY_SAMPLES * battery::DIVIDER;
}

// The battery for the app, 8 bytes, little-endian:
//   [0..3] u32 when it was read (ms since boot; only while idle, so it can be a set old)
//   [4..5] u16 battery voltage, smoothed (mV), 0 until the first reading
//   [6]    u8  charge estimate 0-100 % (battery.h), 0xFF until the first reading
//   [7]    u8  flags: bit 0 low (10 % or under), bit 1 a computer is on USB (the level reads the
//              charger, and the board won't turn itself off), bit 2 turning the power off now (the
//              last packet before the board goes quiet)
void sendBattery() {
  uint8_t pkt[8];
  putU32(pkt, batteryReadMs);
  putU16(pkt + 4, batteryMonitor.mv());
  pkt[6] = batteryMonitor.percent();
  pkt[7] = batteryMonitor.flags() | (poweringOff ? battery::FLAG_OFF : 0);
  batteryChar->setValue(pkt, sizeof(pkt));
  if (connected) batteryChar->notify();
}

void readBattery() {
  if (batteryMonitor.add(readBatteryMv(), usbHost())) batteryReadMs = millis();
}

// Turns the whole wearable off: D3 drives the Pololu switch's OFF input, which cuts the battery from
// everything. Returns only if the board is still running from a computer's USB port.
void powerOff(const char *why) {
  LOGF("Turning the power off: %s\n", why);
  stopExercise(why);
  poweringOff = true;
  sendBattery();  // tells the app why the board is about to go quiet
  delay(500);     // for the notification to go out
  digitalWrite(POWER_OFF_PIN, HIGH);
  delay(1000);

  // Still running: USB is powering the board, which the switch doesn't feed.
  digitalWrite(POWER_OFF_PIN, LOW);
  poweringOff = false;
  if (usbHost()) {
    LOGLN("Still on: USB powers the board. The switch is off now (its button turns it back on); "
          "unplug USB to see the board go off");
    sendBattery();
    return;
  }
  // No computer: a USB charger, or the switch didn't turn off (check the D3 -> OFF wire, W3). Sleep
  // rather than keep running the battery down, and look again in a while (waking restarts the board).
  LOGF("Still on with no computer on USB (a charger, or the D3 -> OFF wire): sleeping %u s\n", (unsigned)OFF_RETRY_S);
  esp_sleep_enable_timer_wakeup(OFF_RETRY_S * 1000000ULL);
  esp_deep_sleep_start();
}

// A reading every BATTERY_PERIOD_MS while idle (not during a buzz: the motor pulls the battery down),
// and the power off once battery.h says so.
void updateBattery(uint32_t now) {
  if (offPending && now - offRequestedMs >= OFF_COMMAND_DELAY_MS) {
    offPending = false;
    powerOff("the off command");
  }
  if (now - lastBatteryTryMs < BATTERY_PERIOD_MS || (emgFound && !emgAdc.isPaused()) || hapticSteps) return;
  lastBatteryTryMs = now;
  const bool wasLow = batteryMonitor.low();
  readBattery();
  if (batteryMonitor.low() && !wasLow) {
    LOGF("Battery low: %.2f V, about %u%%. Charge it soon\n", batteryMonitor.mv() / 1000.0f, batteryMonitor.percent());
  }
  sendBattery();
  if (batteryMonitor.shutdownDue()) powerOff("battery low");
}

// ---- Info and serial commands ----

void printInfo() {
  LOGLN("Fatigue model v1: core-v1 features -> Kalman filters -> straight line -> seconds to the stop point");
  LOGF("  warnings: 2-rep and 1-rep at <= %.1f / %.1f s for %d / %d lifts in a row; haptic on both, then stop on the next lift\n",
       model_v1::WARN_THRESHOLD_S[0], model_v1::WARN_THRESHOLD_S[1], model_v1::WARN_PERSIST[0], model_v1::WARN_PERSIST[1]);
  if (!pipeline) {
    LOGLN("  NOT RUNNING: no PSRAM. Build with the XIAO_ESP32S3 PSRAM option set to OPI PSRAM.");
  } else {
    const features_v1::Calibration &c = pipeline->calibration();
    LOGF("  calibration: %s", pipeline->calibrated() ? "" : "none yet (send the lab kit's CAL1 line)\n");
    if (pipeline->calibrated()) {
      LOGF("%d lines (", c.nLines);
      for (int k = 0; k < c.nLines; k++) LOGF(k ? ", %.1f" : "%.1f", c.linesHz[k]);
      LOGF(" Hz), resting noise %.2f mV\n", c.noiseMv);
    }
    LOGF("  this set: %s, %u lifts, hanging %s%s\n", pipeline->active() ? "running" : "not started", liftsInSet,
         pipeline->hangKnown() ? "found" : "not found yet", pipeline->overflowed() ? ", SOMETHING OVERFLOWED" : "");
  }
  LOGF("  state: %s\n", exercising ? "exercising" : "idle (the app's Start, or n, wakes it)");
  if (batteryMonitor.known()) {
    LOGF("  battery: %.2f V, about %u%%%s%s, read %lu s ago (only while idle). Turns the power off under %.2f V\n",
         batteryMonitor.mv() / 1000.0f, batteryMonitor.percent(), batteryMonitor.low() ? ", LOW" : "",
         usbHost() ? ", on USB (reads the charger; never turns off)" : "", (unsigned long)((millis() - batteryReadMs) / 1000),
         battery::SHUTDOWN_MV / 1000.0f);
  } else {
    LOGF("  battery: no reading in %.1f-%.1f V on A1 x2 (check the A1 wire, R1 and R2, and the switch)\n",
         battery::MIN_VALID_MV / 1000.0f, battery::MAX_VALID_MV / 1000.0f);
  }
  LOGF("  sensors: EMG %s, IMU %s, haptic %s. Free: %u KB RAM, %u KB PSRAM\n", emgFound ? "ok" : "missing",
       imuFound ? "ok" : "missing", hapticFound ? "ok" : "missing", (unsigned)(ESP.getFreeHeap() / 1024),
       (unsigned)(ESP.getFreePsram() / 1024));
  LOGLN("  serial commands (then Enter): i = this info, h = play the three haptic cues, n = start exercising (a new set),");
  LOGLN("                                e = end the set and idle, off = turn the power off in 10 s (unplug USB to see it),");
  LOGLN("                                CAL1 ... = the lab kit's calibration line");
}

// The person's rest calibration, from the lab kit (one CAL1 line), kept across reboots.
void calibrate(const char *line, size_t len) {
  const bool ok = pipeline && pipeline->setCalibration(line, len);
  if (ok) {
    prefs.putBytes("cal", &pipeline->calibration(), sizeof(features_v1::Calibration));
    prefs.putUChar("calv", 1);
  }
  LOGF("Calibration %s\n", ok ? "received and saved" : "line refused (garbled or wrong format)");
#if CAPTURE_MODE
  sendCalFrame(ok);
#endif
}

void loadCalibration() {
  features_v1::Calibration c;
  if (pipeline && prefs.getUChar("calv", 0) == 1 && prefs.getBytesLength("cal") == sizeof(c) &&
      prefs.getBytes("cal", &c, sizeof(c)) == sizeof(c)) {
    pipeline->setCalibration(c);
  }
}

// Commands come as text lines (the calibration line is ~3.7 KB). Capture mode: "RATE <hz>", "SET",
// "END", "CAL1 ...". Otherwise also i / h / n / e / off.
void handleLine(const char *line, size_t n) {
  if (n > 5 && strncmp(line, "CAL1 ", 5) == 0) {
    calibrate(line, n);
#if CAPTURE_MODE
  } else if (n > 5 && strncmp(line, "RATE ", 5) == 0) {
    emgAdc.setRate((uint32_t)atol(line + 5));
#endif
  } else if (strcmp(line, "SET") == 0 || strcmp(line, "n") == 0) {
    startExercise();
    LOGLN("New set");
  } else if (strcmp(line, "END") == 0 || strcmp(line, "e") == 0) {
    stopExercise("set ended");
    LOGLN("Set ended");
  } else if (strcmp(line, "off") == 0) {
    offPending = true;
    offRequestedMs = millis();
    LOGF("Turning the power off in %u s: unplug USB now to see the board go off\n", (unsigned)(OFF_COMMAND_DELAY_MS / 1000));
  } else if (strcmp(line, "i") == 0) {
    printInfo();
  } else if (strcmp(line, "h") == 0) {
    LOGLN(hapticFound ? "Haptic test: 2 reps left (two short), 1 rep left (one long), stop (three firm)"
                      : "Haptic test: no DRV2605L found, nothing to buzz");
    playPattern(cues::TEST_PATTERN);
  }
}

void readCommands() {
  static char line[4096];
  static size_t n = 0;
  static bool tooLong = false;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      line[n] = 0;
      if (n && !tooLong) handleLine(line, n);
      n = 0;
      tooLong = false;
    } else if (n < sizeof(line) - 1) {
      line[n++] = c;
    } else {
      tooLong = true;  // not a command we know: drop the whole line
    }
  }
}

// ---- Setup and main loop ----

uint32_t lastSendMs;
uint32_t lastImuMs;
uint32_t lastStatusMs;

void setup() {
#if CAPTURE_MODE
  Serial.setTxBufferSize(4096);
  Serial.begin(CAPTURE_BAUD);
#else
#if ARDUINO_USB_MODE && ARDUINO_USB_CDC_ON_BOOT
  // Over native USB, a print waits for the computer to read it. With USB
  // plugged in but no serial monitor open, the default wait held up every
  // loop. No wait at all lost lines even with the monitor open, since a
  // rep's log is bigger than the default 256-byte buffer.
  Serial.setTxBufferSize(2048);
  Serial.setTxTimeoutMs(5);
#endif
  Serial.begin(115200);
#endif

  // The Pololu switch's OFF input: low keeps the power on (the switch's own pull-down holds it there
  // until now).
  pinMode(POWER_OFF_PIN, OUTPUT);
  digitalWrite(POWER_OFF_PIN, LOW);
  readBattery();  // now, while ADC1 is free: the EMG's DMA takes it next

  emgFound = emgAdc.begin(EMG_PIN);
  if (!emgFound) LOGLN("EMG ADC failed to start. Is EMG_PIN an ADC pin?");

  // Both the MPU6050 and DRV2605L use this bus.
  Wire.begin(IMU_SDA_PIN, IMU_SCL_PIN);
  Wire.setClock(100000);

  imuFound = startImu();
  if (!imuFound) {
    LOGLN("MPU6050 not found. Check power, wiring and solder joints.");
  }

  hapticFound = haptic.begin(&Wire);
  if (hapticFound) {
    // LRA, open loop at HAPTIC_OL_PERIOD, full scale HAPTIC_OD_CLAMP (see the haptic section).
    haptic.useLRA();
    haptic.writeRegister8(DRV2605_REG_CLAMPV, HAPTIC_OD_CLAMP);
    haptic.writeRegister8(DRV_REG_OL_LRA_PERIOD, HAPTIC_OL_PERIOD);
    haptic.writeRegister8(DRV2605_REG_CONTROL3, haptic.readRegister8(DRV2605_REG_CONTROL3) | DRV_LRA_OPEN_LOOP);
    haptic.setRealtimeValue(0);
    haptic.setMode(DRV2605_MODE_REALTIME | DRV_STANDBY);  // standby until a buzz
    LOGLN("DRV2605L ready.");
  } else {
    LOGLN("DRV2605L not found at 0x5A. Haptic test disabled.");
  }

  BLEDevice::init(DEVICE_NAME);
  BLEServer *server = BLEDevice::createServer();
  server->setCallbacks(new ServerCallbacks());

  // 6 characteristics at up to 3 handles each, plus the service: more than the library's default 15.
  BLEService *service = server->createService(BLEUUID(SERVICE_UUID), 32);
  imuChar = service->createCharacteristic(
      IMU_CHAR_UUID, BLECharacteristic::PROPERTY_NOTIFY);
  emgChar = service->createCharacteristic(
      EMG_CHAR_UUID,
      BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);
  repChar = service->createCharacteristic(
      REP_CHAR_UUID,
      BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);
  controlChar = service->createCharacteristic(
      CONTROL_CHAR_UUID,
      BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_WRITE |
          BLECharacteristic::PROPERTY_NOTIFY);
  controlChar->setCallbacks(new ControlCallbacks());
  liftChar = service->createCharacteristic(
      LIFT_CHAR_UUID,
      BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);
  batteryChar = service->createCharacteristic(
      BATTERY_CHAR_UUID,
      BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);

  service->start();

  // Model v1: ~300 KB, in PSRAM (built with PSRAM = OPI).
  if (psramFound()) {
    void *mem = ps_malloc(sizeof(FatiguePipeline<BoardObserver>));
    if (mem) pipeline = new (mem) FatiguePipeline<BoardObserver>(boardObserver);
  }
  prefs.begin("fatigue", false);
  loadCalibration();
  lastImuReadUs = micros();
#if CAPTURE_MODE
  exercising = true;  // the lab kit sends SET / END; the sensors stay on
#else
  // Normal use: idle until the app starts an exercise. The sensors started above, so turn them off.
  exercising = true;
  stopExercise("waiting for the app");
#endif
  sendState();
  sendReps(millis());
  sendBattery();

  BLEAdvertising *adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(SERVICE_UUID);
  adv->setScanResponse(true);
  BLEDevice::startAdvertising();

  printInfo();
  LOGLN("Advertising as " DEVICE_NAME);
  lastSendMs = lastImuMs = lastStatusMs = lastBatteryTryMs = millis();
  startHapticPulse();  // one buzz: powered on and advertising
}

void loop() {
  int control = pendingControl;
  if (control >= 0) {
    pendingControl = -1;
    if (control == CONTROL_START) {
      startExercise();
      LOGLN("App: start exercise");
    } else {
      stopExercise("the app ended the set");
    }
  }
  readCommands();
  updateHaptic(millis());
  updateBattery(millis());  // reads only while idle

  if (!exercising) {
    // Idle: nothing to sample. Sleeping in delay() lets the CPU halt between BLE events.
    static uint32_t lastIdleLogMs = 0;
    if (millis() - lastIdleLogMs >= 10000) {
      lastIdleLogMs = millis();
      LOGF("t=%lu idle, battery ", millis());
      if (batteryMonitor.known()) {
        LOGF("%.2f V (about %u%%)", batteryMonitor.mv() / 1000.0f, batteryMonitor.percent());
      } else {
        LOGF("not read");
      }
      LOGF(", waiting for the app's Start%s\n", connected ? " [connected]" : "");
    }
    delay(20);
    return;
  }

#if !CAPTURE_MODE
  if (millis() - lastActivityMs >= IDLE_AFTER_MS) {
    stopExercise("no lifts for 5 minutes");
    return;
  }
#endif

  emgAdc.poll(onEmgSample);

  uint32_t now = millis();

  // After a hold-up, skip ahead rather than run back to back to catch up.
  if (imuFound && now - lastImuMs >= IMU_PERIOD_MS) {
    lastImuMs = now - lastImuMs >= 5 * IMU_PERIOD_MS ? now : lastImuMs + IMU_PERIOD_MS;
    readImu(now);
  }

  if (now - lastSendMs >= SNAPSHOT_PERIOD_MS) {
    lastSendMs = now - lastSendMs >= 5 * SNAPSHOT_PERIOD_MS ? now : lastSendMs + SNAPSHOT_PERIOD_MS;
    sendSnapshot(now);
  }

  if (pipeline) pipeline->pump();  // the bins stage's backlog, a slice per loop

#if CAPTURE_MODE
  if (now - lastStatusMs >= 1000) {
    lastStatusMs += 1000;
    sendStatus(now);
  }
#endif
}