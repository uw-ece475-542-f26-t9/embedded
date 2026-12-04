// Per lift: Kalman filters -> model v1 -> seconds until the stop point -> 2-rep / 1-rep warnings.
// The pipeline's filter_rows (pipeline/kalman.py), FatigueModel.predict (pipeline/model.py) and
// Policy.fire_times (pipeline/warn.py), model v1. tools/host_test/port_check compares it with the
// pipeline's own output on recorded sets.
//
//   1. One small Kalman filter per feature (model_v1::KALMAN): "trend" keeps a level and a slope per
//      second, "level" just a level. Each starts after the baseline lifts, at its fixed start value,
//      timed from the baseline lifts' mean known time; each lift predicts forward by the time since
//      the last, then corrects toward the measurement (a missing measurement, e.g. dead EMG, only
//      predicts). The q and r were fitted on the training people.
//   2. Model inputs (model_v1::INPUTS): filter levels and slopes, and the raw top-angle change.
//      model_v1::seconds_left() (missing -> training mean, standardise, straight line, clip).
//   3. Warnings: each fires once the prediction has been at or below its threshold for WARN_PERSIST
//      lifts in a row, and stays on for the set.
//
// Rows in: features_v1::Row, in lift order. The baseline lifts only time the filters' start.
//
// No Arduino code in here, so it can be tested on a computer.

#pragma once

#include <math.h>
#include <stdint.h>

#include "lift_features.h"
#include "model_v1_data.h"

namespace predict_v1 {

struct Output {
  double tStart, tKnown;               // the lift, and when the board knows this prediction
  float level[model_v1::N_FILTERS];    // each filter's level
  float slope[model_v1::N_FILTERS];    // each trend filter's slope per second (NAN for "level" filters)
  float x[model_v1::N_IN];             // model inputs (NAN = missing, filled inside the model)
  float secondsLeft;                   // until the stop point, 0..MAX_SECONDS
  bool warn2, warn1;                   // the 2-rep and 1-rep warnings (on from when they fire)
};

class Predictor {
 public:
  void begin() {
    nBase_ = 0;
    tBaseSum_ = 0;
    started_ = false;
    for (int w = 0; w < 2; w++) {
      run_[w] = 0;
      on_[w] = false;
    }
  }

  // The next lift's features. Baseline lifts return false (no prediction); others fill out.
  bool add(const features_v1::Row &r, Output &out) {
    if (r.isBaseline) {
      nBase_++;
      tBaseSum_ += r.tKnown;
      return false;
    }
    if (!started_) start();
    for (int f = 0; f < model_v1::N_FILTERS; f++) step(f, r.tKnown, measurement(model_v1::KALMAN[f].feature, r));
    out.tStart = r.tStart;
    out.tKnown = r.tKnown;
    for (int f = 0; f < model_v1::N_FILTERS; f++) {
      out.level[f] = (float)x_[f][0];
      out.slope[f] = model_v1::KALMAN[f].trend ? (float)x_[f][1] : NAN;
    }
    for (int i = 0; i < model_v1::N_IN; i++) {
      const model_v1::Input &in = model_v1::INPUTS[i];
      out.x[i] = in.filter >= 0 ? (in.slope ? out.slope[in.filter] : out.level[in.filter]) : raw(in.column, r);
    }
    out.secondsLeft = model_v1::seconds_left(out.x);
    for (int w = 0; w < 2; w++) {
      run_[w] = out.secondsLeft <= model_v1::WARN_THRESHOLD_S[w] + 1e-9f ? run_[w] + 1 : 0;
      on_[w] = on_[w] || run_[w] >= model_v1::WARN_PERSIST[w];
    }
    out.warn2 = on_[0];
    out.warn1 = on_[1];
    return true;
  }

 private:
  static bool same(const char *a, const char *b) {
    while (*a && *a == *b) a++, b++;
    return *a == *b;
  }

  // The per-lift value a filter measures (the Row's names are the pipeline's columns).
  static float measurement(const char *feature, const features_v1::Row &r) {
    if (same(feature, "mdf_ratio")) return r.mdfRatio;
    if (same(feature, "loud_ratio")) return r.loudRatio;
    if (same(feature, "speed_loss")) return r.speedLoss;
    if (same(feature, "tremor_ratio")) return r.tremorRatio;
    return NAN;  // a feature this port doesn't compute: the filter only predicts
  }
  static float raw(const char *column, const features_v1::Row &r) {
    if (same(column, "top_change")) return r.topChange;
    return NAN;
  }

  // Every filter starts at its fixed value, timed from the baseline lifts' mean known time.
  void start() {
    started_ = true;
    const bool haveBase = nBase_ > 0;
    for (int f = 0; f < model_v1::N_FILTERS; f++) {
      const model_v1::KalmanSpec &k = model_v1::KALMAN[f];
      x_[f][0] = k.level0;
      x_[f][1] = 0;
      P_[f][0][0] = (double)k.level_sd0 * k.level_sd0;
      P_[f][1][1] = (double)k.slope_sd0 * k.slope_sd0;
      P_[f][0][1] = P_[f][1][0] = 0;
      haveT_[f] = haveBase;
      tPrev_[f] = haveBase ? tBaseSum_ / nBase_ : 0;
    }
  }

  void step(int f, double t, float z) {
    const model_v1::KalmanSpec &k = model_v1::KALMAN[f];
    const double dt = fmax(0.0, t - (haveT_[f] ? tPrev_[f] : t));
    tPrev_[f] = t;
    haveT_[f] = true;
    double(&x)[2] = x_[f];
    double(&P)[2][2] = P_[f];
    if (k.trend) {
      // x = F x, P = F P F' + Q, F = [[1, dt], [0, 1]], Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]]
      x[0] += dt * x[1];
      const double p00 = P[0][0] + dt * (P[1][0] + P[0][1]) + dt * dt * P[1][1];
      const double p01 = P[0][1] + dt * P[1][1], p10 = P[1][0] + dt * P[1][1];
      P[0][0] = p00 + k.q * dt * dt * dt / 3;
      P[0][1] = p01 + k.q * dt * dt / 2;
      P[1][0] = p10 + k.q * dt * dt / 2;
      P[1][1] += k.q * dt;
      if (!isnan(z)) {
        const double S = P[0][0] + k.r, v = z - x[0];
        const double K0 = P[0][0] / S, K1 = P[1][0] / S;
        const double r0 = P[0][0], r1 = P[0][1];
        x[0] += K0 * v;
        x[1] += K1 * v;
        P[0][0] -= K0 * r0;
        P[0][1] -= K0 * r1;
        P[1][0] -= K1 * r0;
        P[1][1] -= K1 * r1;
      }
    } else {
      P[0][0] += k.q * dt;
      if (!isnan(z)) {
        const double S = P[0][0] + k.r, K = P[0][0] / S;
        x[0] += K * (z - x[0]);
        P[0][0] -= K * P[0][0];
      }
    }
  }

  int nBase_ = 0;
  double tBaseSum_ = 0;
  bool started_ = false;
  double x_[model_v1::N_FILTERS][2], P_[model_v1::N_FILTERS][2][2], tPrev_[model_v1::N_FILTERS];
  bool haveT_[model_v1::N_FILTERS];
  int run_[2];
  bool on_[2];
};

}  // namespace predict_v1
