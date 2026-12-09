// The battery: its level for the app, and when to turn the wearable off before it runs flat.
//
// Hardware (perfboard v2): the switched battery (VBAT, after the Pololu switch) goes through
// R1 = R2 = 100 kOhm to A1, with C3 (0.1 uF) on the midpoint, so A1 sees half the battery: 4.2 V full
// is 2.1 V at the pin. D3 drives the Pololu switch's OFF input (wire W3): HIGH turns the switch off,
// which cuts the battery from everything, the XIAO included.
//
// The battery is a 1-cell LiPo (PKCell LP503035, 500 mAh, with a protection board): 4.2 V charged,
// 3.0 V at the end of discharge (datasheet). Its protection board only cuts it off well below that,
// which wears the cell, so the firmware turns the power off itself at SHUTDOWN_MV, after
// SHUTDOWN_READINGS readings in a row under it (a single low reading, from a buzz or a BLE burst,
// doesn't count). It never does with a computer on the USB port: the board runs from USB then, and
// the XIAO's charger holds the battery side up.
//
// The percentage is an estimate from a typical LiPo voltage curve with the cell lightly loaded, which
// is how the board reads it (see fatigue_sensor.ino: only while idle). 0 % is the shutdown point,
// so it counts down what the wearable can still use. Over USB it reads the charger, so it reads high.
//
// No Arduino code in here, so it can be tested on a computer (tools/host_test/battery_check).

#pragma once

#include <stdint.h>

namespace battery {

constexpr float DIVIDER = 2.0f;  // (R1 + R2) / R2: battery mV per mV at A1

constexpr uint16_t SHUTDOWN_MV = 3300;  // 0.3 V above the datasheet's end of discharge: margin for
                                        // ADC and resistor error and sag under load, and the XIAO's
                                        // 3.3 V regulator still holds the ESP32 up here
constexpr uint8_t SHUTDOWN_READINGS = 3;
constexpr uint8_t LOW_PERCENT = 10;        // the packet's low flag comes on at this or under...
constexpr uint8_t LOW_CLEAR_PERCENT = 15;  // ...and goes off at this or over (charged)

// Readings outside this aren't a battery: the A1 wire or a resistor is off, or there's no battery and
// the charger's output is wandering. They're ignored, and never a reason to turn the power off.
constexpr uint16_t MIN_VALID_MV = 2500, MAX_VALID_MV = 4500;

// Each reading moves the reported level this far toward it: readings come every few seconds, so the
// level settles in ~30 s and doesn't flicker a percent either way on ADC noise.
constexpr float SMOOTHING = 0.2f;

// Charge left against battery mV, lightly loaded (a common LiPo resting curve), with 0 % moved up
// from ~3.27 V to SHUTDOWN_MV.
struct CurvePoint {
  uint16_t mv;
  uint8_t percent;
};
constexpr CurvePoint CURVE[] = {
    {SHUTDOWN_MV, 0}, {3610, 5},  {3690, 10}, {3710, 15}, {3730, 20}, {3750, 25}, {3770, 30},
    {3790, 35},       {3800, 40}, {3820, 45}, {3840, 50}, {3850, 55}, {3870, 60}, {3910, 65},
    {3950, 70},       {3980, 75}, {4020, 80}, {4080, 85}, {4110, 90}, {4150, 95}, {4200, 100}};
constexpr int CURVE_POINTS = sizeof(CURVE) / sizeof(CURVE[0]);

// Linear between the curve's points, 0-100.
inline uint8_t percentFromMv(float mv) {
  if (mv <= CURVE[0].mv) return 0;
  for (int i = 1; i < CURVE_POINTS; i++) {
    if (mv < CURVE[i].mv) {
      const CurvePoint &a = CURVE[i - 1], &b = CURVE[i];
      return (uint8_t)(a.percent + (mv - a.mv) * (b.percent - a.percent) / (b.mv - a.mv) + 0.5f);
    }
  }
  return 100;
}

// The BLE battery packet's flags.
constexpr uint8_t FLAG_LOW = 1;   // charge at LOW_PERCENT or under: tell the user to charge it
constexpr uint8_t FLAG_USB = 2;   // a computer is on the USB port: the level is the charger's
constexpr uint8_t FLAG_OFF = 4;   // turning the power off now: the last packet

class Monitor {
 public:
  // One reading: the battery in mV, and whether a computer is on the USB port. False if the reading
  // isn't a battery (ignored).
  bool add(float mv, bool usb) {
    usb_ = usb;
    if (!(mv >= MIN_VALID_MV && mv <= MAX_VALID_MV)) {  // also NaN
      lowRun_ = 0;  // only valid readings in a row turn the power off
      return false;
    }
    level_ = level_ > 0 ? level_ + (mv - level_) * SMOOTHING : mv;
    percent_ = percentFromMv(level_);
    low_ = low_ ? percent_ < LOW_CLEAR_PERCENT : percent_ <= LOW_PERCENT;
    lowRun_ = mv < SHUTDOWN_MV && !usb ? lowRun_ + 1 : 0;
    return true;
  }

  // Time to turn the power off: SHUTDOWN_READINGS readings in a row under SHUTDOWN_MV, on battery.
  bool shutdownDue() const { return lowRun_ >= SHUTDOWN_READINGS; }

  bool known() const { return level_ > 0; }
  // Smoothed battery mV, 0 until the first valid reading.
  uint16_t mv() const { return (uint16_t)(level_ + 0.5f); }
  // Charge estimate 0-100, 0xFF until the first valid reading.
  uint8_t percent() const { return known() ? percent_ : 0xFF; }
  bool low() const { return known() && low_; }
  uint8_t flags() const { return (low() ? FLAG_LOW : 0) | (usb_ ? FLAG_USB : 0); }

 private:
  float level_ = 0;
  uint8_t percent_ = 0;
  bool low_ = false, usb_ = false;
  uint8_t lowRun_ = 0;
};

}  // namespace battery
