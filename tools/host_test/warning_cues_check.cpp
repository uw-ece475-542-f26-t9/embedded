// Checks the haptic cues (firmware/fatigue_sensor/warning_cues.h) against model v1's warnings.
//
//   clang++ -std=c++17 -o /tmp/warning_cues_check tools/host_test/warning_cues_check.cpp && /tmp/warning_cues_check
//
// Each case is a set's predictions (seconds to the stop point, one per lift from the 4th). The
// warnings follow predictor.h's rule with the exported thresholds: a warning fires once the
// prediction has been at or under WARN_THRESHOLD_S for WARN_PERSIST lifts in a row, then stays on.
// The check is which cue plays on which lift.

#include <stdio.h>

#include <string>
#include <vector>

#include "../../firmware/fatigue_sensor/model_v1_data.h"
#include "../../firmware/fatigue_sensor/warning_cues.h"

using cues::Cue;

struct Case {
  const char *name;
  std::vector<float> secondsLeft;
  std::vector<Cue> expected;
};

static const char *name(Cue c) {
  switch (c) {
    case cues::TWO_LEFT: return "2 LEFT";
    case cues::ONE_LEFT: return "1 LEFT";
    case cues::STOP: return "STOP";
    default: return "-";
  }
}

int main() {
  using cues::NONE, cues::TWO_LEFT, cues::ONE_LEFT, cues::STOP;
  const float t = model_v1::WARN_THRESHOLD_S[0];
  const std::vector<Case> cases = {
      {"steady decline", {20, 14, 9, 5, 3, 1, 0}, {NONE, NONE, NONE, TWO_LEFT, ONE_LEFT, STOP, NONE}},
      // The 1-rep warning needs 2 low lifts in a row again after the bounce: lifts 8 and 9.
      {"dips once, then recovers, then falls",
       {12, 5, 8, 7, 5, 4, 2},
       {NONE, TWO_LEFT, NONE, NONE, NONE, ONE_LEFT, STOP}},
      {"never gets close", {30, 28, 25, 24, 22}, {NONE, NONE, NONE, NONE, NONE}},
      {"stops right after the first warning", {9, 5}, {NONE, TWO_LEFT}},
      {"right at the threshold", {t + 0.1f, t, t, 1}, {NONE, TWO_LEFT, ONE_LEFT, STOP}},
  };

  int failures = 0;
  cues::WarningCues c;
  for (const Case &k : cases) {
    c.reset();
    int run[2] = {0, 0};
    bool on[2] = {false, false};
    printf("\n%s\n  lift  s left  2-rep  1-rep  cue\n", k.name);
    bool ok = true;
    for (size_t i = 0; i < k.secondsLeft.size(); i++) {
      for (int w = 0; w < 2; w++) {  // predictor.h's warning rule
        run[w] = k.secondsLeft[i] <= model_v1::WARN_THRESHOLD_S[w] + 1e-9f ? run[w] + 1 : 0;
        on[w] = on[w] || run[w] >= model_v1::WARN_PERSIST[w];
      }
      const Cue cue = c.onPrediction(on[0], on[1]);
      const bool match = cue == k.expected[i];
      ok &= match;
      printf("  %4zu  %6.1f  %5s  %5s  %-7s%s\n", i + 4, k.secondsLeft[i], on[0] ? "on" : "", on[1] ? "on" : "",
             name(cue), match ? "" : (std::string("  FAIL: expected ") + name(k.expected[i])).c_str());
    }
    printf("  [%s]\n", ok ? "pass" : "FAIL");
    failures += !ok;
  }
  printf("\n%s\n", failures ? "Some cases failed." : "All cases passed.");
  return failures ? 1 : 0;
}
