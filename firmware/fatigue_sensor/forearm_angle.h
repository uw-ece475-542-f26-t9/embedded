// The forearm's angle from hanging, from the wrist IMU: the pipeline's angle stage
// (pipeline/angle.py, model v1), ported sample for sample. tools/host_test/port_check compares it
// with the pipeline's own output on recorded sets.
//
// Like a bubble level strapped to the wrist:
//   1. "Down" as the sensor sees it: each IMU sample, turn the estimate by the gyro, then nudge it
//      toward the accelerometer by dt / (tau + dt) (tau 1 s: the 98% gyro / 2% accelerometer
//      blend). The gyro follows fast moves; the accelerometer stops drift. No gyro bias is learned:
//      the pipeline doesn't, and the 2% pull already holds drift down.
//   2. "Hanging" = the component-wise median of "down" over the stillest ANGLE_HANG_N samples so far
//      (stillness = turning speed + SHOVE x |accel - 1 g|). It is fixed once the forearm turns
//      FREEZE_DEG away from it, i.e. on the first lift.
//   3. Then the angles from that still moment up to now are filled in (that's why "down" is kept
//      from the stillest moment on), and from then on every sample gives one angle at once.
//   4. Angle = between "hanging" and the current "down": 0 hanging, ~135 at the top of a curl.
//      Twisting the forearm (the sync flicks) turns about "hanging", so it doesn't change the angle.
//   5. Rate = backward difference (past samples only); lifting / lowering beyond +-MOVE_DPS.
//   6. Shake = the gyro through the tremor band-pass (TREMOR_SOS, each axis), its magnitude. Run from
//      the very first sample (the filter's memory carries over), kept with "down" so the backfilled
//      samples carry it too. The lift detector averages it over each lift (#22 tremor).
//
// Samples come out through a callback, in order: none until hanging is fixed, then the backfill in
// one burst, then one per update.
//
// No Arduino code in here, so it can be tested on a computer.

#pragma once

#include <math.h>
#include <stdint.h>

#include "model_v1_data.h"

namespace angle_v1 {

struct AngleSample {
  uint32_t index;    // IMU sample number since begin(), from 0
  double t;          // s, the caller's clock (EMG sample index / the EMG rate): double, so dt stays exact
  float angleDeg;    // forearm angle from hanging
  float rateDps;     // how fast it changes, + = rising
  int8_t direction;  // +1 lifting, -1 lowering, 0 neither
  float shakeDps;    // gyro magnitude in the tremor band
};

class ForearmAngle {
 public:
  // "Down" is kept from the stillest moment until hanging is fixed: up to 60 s at 50 Hz (~96 KB; make
  // the object static or global, not a local).
  // If hanging still isn't fixed by then, the oldest samples go and overflowed() says so (the
  // pipeline would have kept them all, so the two could then differ).
  static constexpr int HISTORY = 3000;
  static constexpr int N = model_v1::ANGLE_HANG_N;

  // Start a new set (the history buffer itself needn't be cleared).
  void begin() {
    n_ = 0;
    tPrev_ = 0;
    best_ = -1;
    bestMean_ = 0;
    known_ = overflowed_ = haveLast_ = false;
    knownT_ = NAN;
    histStart_ = histCount_ = 0;
    for (int k = 0; k < 3; k++) down_[k] = up_[k] = 0;
    for (int j = 0; j < N; j++) score_[j] = 0;
    for (int k = 0; k < model_v1::TREMOR_SECTIONS; k++)
      for (int ax = 0; ax < 3; ax++) z_[k][ax][0] = z_[k][ax][1] = 0;
  }

  // One IMU sample: t in s, a in g, w in deg/s. emit(const AngleSample &) is called for every
  // sample whose angle became known. Returns how many were emitted.
  template <class Emit>
  int update(double t, const float a[3], const float w[3], Emit &&emit) {
    const uint32_t i = n_++;
    float felt[3] = {-a[0], -a[1], -a[2]};  // at rest the accelerometer reads "up"
    normalize(felt);
    if (i == 0) {
      for (int k = 0; k < 3; k++) down_[k] = felt[k];
    } else {
      const float dt = (float)(t - tPrev_);
      const float r[3] = {w[0] * DEG2RAD, w[1] * DEG2RAD, w[2] * DEG2RAD};
      const float c[3] = {r[1] * down_[2] - r[2] * down_[1], r[2] * down_[0] - r[0] * down_[2],
                          r[0] * down_[1] - r[1] * down_[0]};
      const float pull = dt / (model_v1::ANGLE_TRACK_TAU_S + dt);
      for (int k = 0; k < 3; k++) down_[k] = (1 - pull) * (down_[k] - c[k] * dt) + pull * felt[k];  // the room turns the other way
      normalize(down_);
    }
    tPrev_ = t;
    const float shake = tremor(w);
    if (known_) return emitOne(i, t, down_, shake, emit);

    // Still searching for "hanging": keep "down" and the stillness score.
    push(i, t, down_, shake);
    const float amag = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    score_[i % N] = sqrt((double)w[0] * w[0] + (double)w[1] * w[1] + (double)w[2] * w[2]) +
                    model_v1::ANGLE_SHOVE_DPS_PER_G * fabs((double)amag - 1.0);
    if (i + 1 < (uint32_t)N) return 0;
    const uint32_t k = i + 1 - N;  // the window k..i
    double mean = 0;
    for (int j = 0; j < N; j++) mean += score_[j] * (1.0 / N);
    if (best_ < 0 || mean < bestMean_) {
      best_ = k;
      bestMean_ = mean;
      medianDown(k, up_);
      for (int j = 0; j < 3; j++) up_[j] = -up_[j];
      normalize(up_);
      dropBefore(k);  // nothing before the stillest moment is needed any more
    }
    if (angleTo(down_) > model_v1::ANGLE_FREEZE_DEG) {
      known_ = true;
      knownT_ = t;
      int out = 0;
      for (uint32_t j = 0; j < histCount_; j++) {
        const Hist &h = hist_[(histStart_ + j) % HISTORY];
        out += emitOne(h.index, h.t, h.d, h.shake, emit);
      }
      histCount_ = 0;
      return out;
    }
    return 0;
  }

  bool hangKnown() const { return known_; }
  double hangKnownT() const { return knownT_; }       // when hanging was fixed (s)
  int32_t hangIndex() const { return best_; }        // first sample of the stillest window
  bool overflowed() const { return overflowed_; }

 private:
  static constexpr float DEG2RAD = (float)(M_PI / 180.0);
  struct Hist {
    double t;
    uint32_t index;
    float d[3];
    float shake;
  };

  // The tremor band-pass on each gyro axis (scipy sosfilt: direct form II transposed, state in
  // double), then the magnitude over the three axes.
  float tremor(const float w[3]) {
    double m2 = 0;
    for (int ax = 0; ax < 3; ax++) {
      double x = w[ax];
      for (int k = 0; k < model_v1::TREMOR_SECTIONS; k++) {
        const float *c = model_v1::TREMOR_SOS[k];  // b0 b1 b2 a0 a1 a2 (a0 = 1)
        double *z = z_[k][ax];
        const double y = c[0] * x + z[0];
        z[0] = c[1] * x - c[4] * y + z[1];
        z[1] = c[2] * x - c[5] * y;
        x = y;
      }
      m2 += x * x;
    }
    return (float)sqrt(m2);
  }

  static void normalize(float v[3]) {
    const float m = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    for (int k = 0; k < 3; k++) v[k] /= m;
  }

  // Angle between "hanging" and the forearm direction -down, in degrees. atan2 instead of the
  // pipeline's arccos: the same value, but well-conditioned near 0 deg in float.
  float angleTo(const float d[3]) const {
    const float f[3] = {-d[0], -d[1], -d[2]};
    const float c[3] = {up_[1] * f[2] - up_[2] * f[1], up_[2] * f[0] - up_[0] * f[2], up_[0] * f[1] - up_[1] * f[0]};
    const float s = sqrtf(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    return atan2f(s, up_[0] * f[0] + up_[1] * f[1] + up_[2] * f[2]) / DEG2RAD;
  }

  template <class Emit>
  int emitOne(uint32_t index, double t, const float d[3], float shake, Emit &&emit) {
    AngleSample s{index, t, angleTo(d), 0.0f, 0, shake};
    if (haveLast_) {
      const double dt = t - lastT_;
      s.rateDps = dt > 0 ? (float)((s.angleDeg - lastAngle_) / dt) : lastRate_;  // same IMU stamp twice: keep the speed
    }
    s.direction = s.rateDps > model_v1::ANGLE_MOVE_DPS ? 1 : (s.rateDps < -model_v1::ANGLE_MOVE_DPS ? -1 : 0);
    haveLast_ = true;
    lastT_ = t;
    lastAngle_ = s.angleDeg;
    lastRate_ = s.rateDps;
    emit(s);
    return 1;
  }

  void push(uint32_t index, double t, const float d[3], float shake) {
    if (histCount_ == HISTORY) {  // full: drop the oldest
      histStart_ = (histStart_ + 1) % HISTORY;
      histCount_--;
      overflowed_ = true;
    }
    Hist &h = hist_[(histStart_ + histCount_) % HISTORY];
    h.index = index;
    h.t = t;
    for (int k = 0; k < 3; k++) h.d[k] = d[k];
    h.shake = shake;
    histCount_++;
  }

  void dropBefore(uint32_t index) {
    while (histCount_ && hist_[histStart_].index < index) {
      histStart_ = (histStart_ + 1) % HISTORY;
      histCount_--;
    }
  }

  // Component-wise median of "down" over samples first..first+N-1 (the newest N in the history).
  void medianDown(uint32_t first, float out[3]) const {  // first: for reading; the window is the newest N
    const uint32_t off = histCount_ - N;
    for (int k = 0; k < 3; k++) {
      float v[N];
      for (int j = 0; j < N; j++) v[j] = hist_[(histStart_ + off + j) % HISTORY].d[k];
      for (int a = 1; a < N; a++)  // insertion sort: N is 13
        for (int b = a; b > 0 && v[b - 1] > v[b]; b--) {
          const float x = v[b];
          v[b] = v[b - 1];
          v[b - 1] = x;
        }
      out[k] = (N % 2) ? v[N / 2] : 0.5f * (v[N / 2 - 1] + v[N / 2]);
    }
    (void)first;
  }

  uint32_t n_ = 0;
  float down_[3] = {0, 0, 0};
  double tPrev_ = 0;
  double score_[N] = {};
  double z_[model_v1::TREMOR_SECTIONS][3][2] = {};
  int32_t best_ = -1;
  double bestMean_ = 0;
  float up_[3] = {0, 0, 0};
  bool known_ = false, overflowed_ = false;
  double knownT_ = NAN;
  Hist hist_[HISTORY];
  uint32_t histStart_ = 0, histCount_ = 0;
  bool haveLast_ = false;
  double lastT_ = 0;
  float lastAngle_ = 0, lastRate_ = 0;
};

}  // namespace angle_v1
