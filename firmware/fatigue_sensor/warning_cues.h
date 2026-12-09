// What the haptic tells the lifter as model v1's warnings come in, one cue per step of the set:
//
//   TWO_LEFT  the model's 2-rep warning fires            two short buzzes
//   ONE_LEFT  its 1-rep warning fires                    one long buzz
//   STOP      the lift after the 1-rep warning: the      three firm buzzes
//             last rep is done, rack the weight
//
// The model itself raises the 2-rep and 1-rep warnings (predictor.h); STOP is the lift after the
// 1-rep one, because that warning means "one rep left". Each cue plays once per set, and the BLE rep
// packet carries the same steps so the app's banner matches the buzz.
//
// No Arduino code in here, so it can be tested on a computer (tools/host_test/warning_cues_check).

#pragma once

#include <stdint.h>

namespace cues {

enum Cue : uint8_t { NONE = 0, TWO_LEFT, ONE_LEFT, STOP };

// A buzz pattern: on for onMs, then off for offMs, step by step.
struct Step {
  uint16_t onMs, offMs;
};
constexpr Step TWO_LEFT_PATTERN[] = {{200, 150}, {200, 0}};
constexpr Step ONE_LEFT_PATTERN[] = {{700, 0}};
constexpr Step STOP_PATTERN[] = {{400, 200}, {400, 200}, {400, 0}};
constexpr Step PULSE_PATTERN[] = {{300, 0}};  // power-on and other one-off buzzes
// All three warnings in order, 1.5 s apart (the serial test command).
constexpr Step TEST_PATTERN[] = {{200, 150}, {200, 1500}, {700, 1500},
                                 {400, 200}, {400, 200}, {400, 0}};

class WarningCues {
 public:
  void reset() { had2_ = had1_ = stopped_ = false; }

  // After each of the model's predictions (one per lift from the 4th), with its warnings: the cue to
  // play now, if any.
  Cue onPrediction(bool warn2, bool warn1) {
    if (had1_ && !stopped_) {  // a lift after the 1-rep warning: that was the last rep
      stopped_ = true;
      return STOP;
    }
    if (warn1 && !had1_) {  // the 1-rep warning (it supersedes a 2-rep one on the same lift)
      had1_ = had2_ = true;
      return ONE_LEFT;
    }
    if (warn2 && !had2_) {
      had2_ = true;
      return TWO_LEFT;
    }
    return NONE;
  }

  bool stopped() const { return stopped_; }

 private:
  bool had2_ = false, had1_ = false, stopped_ = false;
};

}  // namespace cues
