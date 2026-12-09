// Checks the battery level and power-off rule (firmware/fatigue_sensor/battery.h).
//
//   clang++ -std=c++17 -Wall -Wextra -o /tmp/battery_check tools/host_test/battery_check.cpp && /tmp/battery_check
//
// The % curve at and between its points, and the Monitor fed series of readings (mV, USB or not): when
// it says to turn the power off, the low flag, smoothing, and readings that aren't a battery.

#include <math.h>
#include <stdio.h>

#include <vector>

#include "../../firmware/fatigue_sensor/battery.h"

static int failures = 0;

static void expect(bool ok, const char *what) {
  printf("  [%s] %s\n", ok ? "pass" : "FAIL", what);
  failures += !ok;
}

struct Reading {
  float mv;
  bool usb;
};

// Feeds the readings; the index of the one after which the power goes off, or -1.
static int offAfter(battery::Monitor &m, const std::vector<Reading> &rs) {
  for (size_t i = 0; i < rs.size(); i++) {
    m.add(rs[i].mv, rs[i].usb);
    if (m.shutdownDue()) return (int)i;
  }
  return -1;
}

int main() {
  using namespace battery;

  printf("percent curve\n");
  expect(percentFromMv(4300) == 100 && percentFromMv(4200) == 100, "full at 4.2 V and over");
  expect(percentFromMv(SHUTDOWN_MV) == 0 && percentFromMv(3000) == 0, "0 % at the shutdown point and under");
  bool atPoints = true, monotonic = true;
  for (int i = 0; i < CURVE_POINTS; i++) atPoints &= percentFromMv(CURVE[i].mv) == CURVE[i].percent;
  for (int mv = 3000, last = 0; mv <= 4300; mv++) {
    const int p = percentFromMv((float)mv);
    monotonic &= p >= last;
    last = p;
  }
  expect(atPoints, "every curve point gives its own %");
  expect(monotonic, "never goes down as the voltage goes up (3.0-4.3 V, 1 mV steps)");
  expect(percentFromMv(3840) == 50 && percentFromMv(3455) == 3, "between points: 3.84 V 50 %, 3.455 V 3 %");
  for (int i = 1; i < CURVE_POINTS; i++) {
    if (CURVE[i].mv <= CURVE[i - 1].mv || CURVE[i].percent <= CURVE[i - 1].percent) {
      expect(false, "curve points rise in both mV and %");
      break;
    }
  }

  printf("\nbefore any reading\n");
  {
    Monitor m;
    expect(!m.known() && m.mv() == 0 && m.percent() == 0xFF && m.flags() == 0, "unknown: 0 mV, 0xFF %, no flags");
  }

  printf("\npower off\n");
  {
    Monitor m;
    expect(offAfter(m, {{3900, false}, {3290, false}, {3280, false}, {3250, false}, {3240, false}}) == 3,
           "3 low readings in a row on battery: off after the third");
  }
  {
    Monitor m;
    expect(offAfter(m, {{3290, false}, {3290, false}, {3310, false}, {3290, false}, {3290, false}}) == -1,
           "a reading at or over 3.3 V starts the count again");
  }
  {
    Monitor m;
    expect(offAfter(m, {{3100, true}, {3100, true}, {3100, true}, {3100, true}}) == -1,
           "never with a computer on USB");
  }
  {
    Monitor m;
    expect(offAfter(m, {{3200, false}, {3200, false}, {3200, true}, {3200, false}, {3200, false}}) == -1,
           "USB in the middle starts the count again");
  }
  {
    Monitor m;
    expect(offAfter(m, {{0, false}, {0, false}, {0, false}, {0, false}, {1200, false}, {NAN, false}}) == -1 &&
               !m.known() && m.percent() == 0xFF,
           "no battery reading (0 V: ADC busy or wire off, 1.2 V, NaN): ignored, never off");
  }
  {
    Monitor m;
    expect(offAfter(m, {{3250, false}, {3250, false}, {0, false}, {3250, false}, {3250, false}}) == -1,
           "a bad reading among low ones starts the count again");
  }
  {
    Monitor m;
    expect(offAfter(m, {{4800, false}, {4800, false}}) == -1 && !m.known(), "over 4.5 V: not a battery, ignored");
  }
  {
    // The smoothed level is still well over 3.3 V when the raw readings fall under it: the rule
    // counts raw readings, so the smoothing doesn't hold the power on.
    Monitor m;
    for (int i = 0; i < 20; i++) m.add(3700, false);
    const int at = offAfter(m, {{3280, false}, {3280, false}, {3280, false}});
    expect(at == 2 && m.mv() > SHUTDOWN_MV, "off on the raw readings even while the smoothed level lags");
  }

  printf("\nlevel and flags\n");
  {
    Monitor m;
    m.add(4000, false);
    expect(m.known() && m.mv() == 4000 && m.percent() == percentFromMv(4000), "the first reading sets the level");
    m.add(3900, false);
    expect(m.mv() == 3980, "each reading moves it a fifth of the way (4000 -> 3980 toward 3900)");
    m.add(4000, true);
    expect(m.flags() & FLAG_USB, "USB flag from the last reading");
  }
  {
    Monitor m;
    for (int i = 0; i < 60; i++) m.add(3690, false);  // 10 %
    const bool lowAt10 = m.low() && (m.flags() & FLAG_LOW);
    for (int i = 0; i < 60; i++) m.add(3705, false);  // ~14 %
    const bool stillLow = m.low();
    for (int i = 0; i < 60; i++) m.add(3720, false);  // ~18 %
    const bool cleared = !m.low();
    expect(lowAt10, "low at 10 %");
    expect(stillLow && cleared, "stays low until 15 % (no flicker), then clears");
  }
  {
    Monitor m;
    for (int i = 0; i < 60; i++) m.add(3750, false);  // 25 %
    expect(!m.low() && m.flags() == 0, "25 %: no flags");
  }

  printf("\n%s\n", failures ? "Some checks failed." : "All checks passed.");
  return failures ? 1 : 0;
}
