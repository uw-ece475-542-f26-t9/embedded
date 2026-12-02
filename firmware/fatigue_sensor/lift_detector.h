// Finds lifts in the forearm-angle stream and measures each one: the pipeline's find_lifts
// (pipeline/features.py, model v1), ported sample for sample. tools/host_test/port_check compares it
// with the pipeline's own output on recorded sets.
//
// Like drawing a box around each rising stretch of the angle curve:
//   1. A box opens on a "lifting" sample (angle rising faster than MOVE_DPS) and closes on the
//      first sample that isn't.
//   2. If lifting starts again within LIFT_MERGE_N samples with no lowering in between (a stall
//      mid-curl), it's the same box.
//   3. A box is a lift if its highest angle is at least MIN_LIFT_DEG above the lowest angle in the
//      LIFT_RISE_BACK_N samples before it.
//   4. The top is final when lowering starts, or LIFT_TOP_WAIT_N samples after the box closed
//      (holding at the top counts toward it). The lift comes out then: at most ~1.5 s after its rise.
//   5. Measured: top angle (start .. top final), peak speed and tremor (RMS of the angle stage's
//      tremor-band shake) over the box. Those are what model v1 uses (#17, #15, #22); the pipeline's
//      bottom angle, sticking dip and wobble aren't (not ported).
//
// No Arduino code in here, so it can be tested on a computer.

#pragma once

#include <math.h>
#include <stdint.h>

#include "forearm_angle.h"
#include "model_v1_data.h"

namespace lift_v1 {

struct Lift {
  uint32_t i0, i1;   // IMU sample numbers: first lifting sample, one past the last
  double tStart;     // s, first lifting sample
  double tEnd;       // s, last lifting sample
  double tTopKnown;  // s, when the top was final (the lift comes out then)
  float topDeg;      // highest angle from the start until the top was final
  float peakDps;     // fastest rise during the lift
  float tremorDps;   // RMS tremor-band shake during the lift
};

class LiftDetector {
 public:
  static constexpr int BUF = 1024;  // angle samples kept (~25 s): a lift and its top wait must fit
  static constexpr int MAX_PENDING = 8;

  void begin() {
    have_ = open_ = overflowed_ = false;
    nPending_ = 0;
  }

  // The next angle sample, in order. emit(const Lift &) for every lift whose top became final.
  template <class Emit>
  int add(const angle_v1::AngleSample &s, Emit &&emit) {
    const uint32_t n = s.index;
    if (!have_) {
      first_ = n;
      have_ = true;
    }
    last_ = n;
    buf_[n % BUF] = s;
    if (s.direction == 1) {
      if (!open_) {
        Run *prev = nPending_ ? &pending_[nPending_ - 1] : nullptr;
        if (prev && !prev->lowered && n - prev->j <= (uint32_t)model_v1::LIFT_MERGE_N) {
          openStart_ = prev->i;  // a stall, not a new lift: reopen the box
          nPending_--;
        } else {
          openStart_ = n;
        }
        open_ = true;
      }
    } else if (open_) {
      close(n);
    }
    if (s.direction == -1) {
      for (int r = 0; r < nPending_; r++) {
        pending_[r].lowered = true;
        if (!pending_[r].kKnown) {
          pending_[r].k = n;
          pending_[r].kKnown = true;
        }
      }
    }
    int out = 0;
    while (nPending_) {
      Run &r = pending_[0];
      const bool last = nPending_ == 1;
      const bool canMerge = last && !open_ && !r.lowered && n < r.j + model_v1::LIFT_MERGE_N;
      uint32_t k;
      if (r.kKnown && r.k < r.j + model_v1::LIFT_TOP_WAIT_N) {
        k = r.k;
      } else if (n >= r.j + model_v1::LIFT_TOP_WAIT_N) {
        k = r.j + model_v1::LIFT_TOP_WAIT_N;
      } else {
        break;
      }
      if (canMerge || n < k) break;
      out += measure(r, k, emit);
      pop();
    }
    return out;
  }

  // The end of the recording: finish what's open, with the samples there are.
  template <class Emit>
  int flush(Emit &&emit) {
    if (!have_) return 0;
    const uint32_t len = last_ + 1;
    if (open_) close(len);
    int out = 0;
    while (nPending_) {
      const Run &r = pending_[0];
      const uint32_t bound = r.j + model_v1::LIFT_TOP_WAIT_N < len ? r.j + model_v1::LIFT_TOP_WAIT_N : len;
      uint32_t k = (r.kKnown && r.k < bound) ? r.k : bound;
      if (k > len - 1) k = len - 1;
      out += measure(r, k, emit);
      pop();
    }
    return out;
  }

  bool overflowed() const { return overflowed_; }

 private:
  struct Run {
    uint32_t i, j;      // first lifting sample, one past the last
    bool lowered;       // lowering seen since j: can't be merged into any more
    bool kKnown;
    uint32_t k;         // first lowering sample at or after j
  };

  void close(uint32_t j) {
    if (nPending_ == MAX_PENDING) {  // can't happen with real curls; keep the newest
      pop();
      overflowed_ = true;
    }
    pending_[nPending_++] = Run{openStart_, j, false, false, 0};
    open_ = false;
  }

  void pop() {
    for (int r = 1; r < nPending_; r++) pending_[r - 1] = pending_[r];
    nPending_--;
  }

  bool held(uint32_t idx) const { return have_ && idx >= first_ && idx <= last_ && last_ - idx < (uint32_t)BUF; }

  template <class Emit>
  int measure(const Run &r, uint32_t known, Emit &&emit) {
    if (!held(r.i) || !held(known)) {
      overflowed_ = true;
      return 0;
    }
    float hi = -INFINITY, peak = -INFINITY;
    double shake2 = 0;
    for (uint32_t x = r.i; x < r.j; x++) {
      const angle_v1::AngleSample &s = buf_[x % BUF];
      hi = fmaxf(hi, s.angleDeg);
      peak = fmaxf(peak, s.rateDps);
      shake2 += (double)s.shakeDps * s.shakeDps;
    }
    float lo = INFINITY;  // the lowest angle just before the rise (samples before the angle was known don't count)
    const uint32_t from = r.i >= (uint32_t)model_v1::LIFT_RISE_BACK_N ? r.i - model_v1::LIFT_RISE_BACK_N : 0;
    for (uint32_t x = from; x <= r.i; x++)
      if (held(x)) lo = fminf(lo, buf_[x % BUF].angleDeg);
    if (!(hi - lo >= model_v1::FEATURES_MIN_LIFT_DEG)) return 0;
    float top = -INFINITY;
    for (uint32_t x = r.i; x <= known; x++) top = fmaxf(top, buf_[x % BUF].angleDeg);
    Lift lf{r.i, r.j, buf_[r.i % BUF].t, buf_[(r.j - 1) % BUF].t, buf_[known % BUF].t, top, peak,
            (float)sqrt(shake2 / (r.j - r.i))};
    emit(lf);
    return 1;
  }

  angle_v1::AngleSample buf_[BUF];
  bool have_ = false, open_ = false, overflowed_ = false;
  uint32_t first_ = 0, last_ = 0, openStart_ = 0;
  Run pending_[MAX_PENDING];
  int nPending_ = 0;
};

}  // namespace lift_v1
