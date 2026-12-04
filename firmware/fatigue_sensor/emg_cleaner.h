// Cleans the raw EMG for the features: the pipeline's clean_emg (pipeline/clean.py, model v1),
// ported sample for sample. tools/host_test/port_check compares it with the pipeline's own output.
//
//   1. Centre: subtract a running mid-rail level (one-pole, tau CLEAN_BASELINE_TAU_S), started at
//      the first valid reading. Missing readings count as that first reading and centre to 0.
//   2. Band-pass: the 401-tap linear-phase FIR (model_v1::FIR). Its output lags by D = 200 samples
//      (100 ms); sample p of the cleaned EMG is the filter's output D samples later, so the cleaned
//      EMG sits on the original clock.
//   3. Skip (cleaned value set to 0, skip = true):
//      - gaps: within D samples of a missing or clipped reading (the filter spans them);
//      - warm-up: the first FIR_N samples (and, at the end of a recording, the last D);
//      - jolts: where the low-frequency swing (2nd-order low-pass at CLEAN_JOLT_HZ on the centred
//        EMG) has an RMS over JOLT_RMS_N samples, centred, above CLEAN_JOLT_MV and above
//        CLEAN_JOLT_RATIO x the cleaned EMG's RMS over the same samples; plus JOLT_PAD_N either side.
//
// Every window is centred, so a cleaned sample is final LAG = D + JOLT_RMS_N/2 - 1 + JOLT_PAD_N
// samples (~0.2 s) after it came in: add() returns it then. flush() finishes the end of a recording.
// About 32 KB of state (rings of 1024); 401 multiply-adds per sample.
//
// No Arduino code in here, so it can be tested on a computer.

#pragma once

#include <math.h>
#include <stdint.h>

#include "model_v1_data.h"

namespace clean_v1 {

struct CleanSample {
  uint32_t index;  // EMG sample number since begin()
  float emgMv;     // band-passed EMG, 0 where skipped
  bool skip;       // don't use this sample
};

class EmgCleaner {
 public:
  static constexpr int TAPS = model_v1::FIR_N;
  static constexpr int D = (TAPS - 1) / 2;
  static constexpr int W = model_v1::JOLT_RMS_N;
  static constexpr int PAD = model_v1::JOLT_PAD_N;
  static constexpr int LAG = D + (W - 1) / 2 + PAD;  // input n makes sample n - LAG final
  static constexpr int GAP_WIN = 2 * D + 1, JOLT_WIN = 2 * PAD + 1;
  static constexpr int RING = 1024;                    // >= LAG + D + 1 and every window below
  static_assert(RING >= LAG + D + 1 && RING >= GAP_WIN + D && RING >= W + 1, "ring too small");

  void begin() {
    n_ = end_ = 0;
    started_ = false;
    base_ = start_ = 0;
    lowSum_ = emgSum_ = 0;
    gapCount_ = joltCount_ = 0;
    for (int k = 0; k < JOLT_SECTIONS_; k++) z_[k][0] = z_[k][1] = 0;
    for (int i = 0; i < RING; i++) {
      c_[i] = y_[i] = 0;
      low2_[i] = emg2_[i] = 0;
      bad_[i] = jolt_[i] = 0;
    }
  }

  // The next raw reading (mV at the pin; NAN if missing). emit(const CleanSample &) for the sample
  // that became final. Returns how many were emitted (1 once LAG samples are in, else 0).
  template <class Emit>
  int add(float mv, Emit &&emit) {
    const uint32_t n = n_++;
    const bool missing = isnan(mv);
    const bool bad = !missing && (mv <= model_v1::CLIP_LOW_MV || mv >= model_v1::CLIP_HIGH_MV);
    bad_[n % RING] = missing || bad;
    // 1. centre
    if (!started_ && !missing) {
      started_ = true;
      start_ = base_ = mv;
    }
    if (started_) {
      const double x = missing ? start_ : (double)mv;
      base_ += A * (x - base_);
    }
    const float c = missing ? 0.0f : (float)((double)mv - base_);
    c_[n % RING] = c;
    // 2. band-pass: output n is the cleaned sample n - D
    float acc = 0;
    for (int k = 0; k < TAPS; k++) acc += model_v1::FIR[k] * (n >= (uint32_t)k ? c_[(n - k) % RING] : 0.0f);
    // 3a. jolt low-pass on the centred EMG
    double v = c;
    for (int k = 0; k < JOLT_SECTIONS_; k++) {
      const float *s = model_v1::JOLT_SOS[k];
      const double out = s[0] * v + z_[k][0];
      z_[k][0] = s[1] * v - s[4] * out + z_[k][1];
      z_[k][1] = s[2] * v - s[5] * out;
      v = out;
    }
    return step(n, acc, v * v, emit);
  }

  // The end of the recording: the windows run on past it with zeros, and the last D cleaned
  // samples are skipped (they'd need readings that never came).
  template <class Emit>
  int flush(Emit &&emit) {
    end_ = n_;
    int out = 0;
    for (uint32_t k = 0; k < (uint32_t)LAG; k++) {
      const uint32_t v = end_ + k;
      bad_[v % RING] = 0;
      out += step(v, 0.0f, 0.0, emit, true);
    }
    return out;
  }

 private:
  static constexpr int JOLT_SECTIONS_ = model_v1::JOLT_SECTIONS;
  static constexpr double A = 1.0 / (model_v1::CLEAN_BASELINE_TAU_S * model_v1::EMG_FS);

  // Input (or virtual input past the end) v: the FIR output for cleaned sample v - D, the jolt
  // low-pass squared at v. Emits cleaned sample v - LAG.
  template <class Emit>
  int step(uint32_t v, float firOut, double low2, Emit &&emit, bool pastEnd = false) {
    // cleaned value at e = v - D (zero past the end: it would need future readings)
    const int64_t e = (int64_t)v - D;
    if (e >= 0) {
      const float ye = (pastEnd || atEnd(e)) ? 0.0f : firOut;
      y_[e % RING] = ye;
      emg2_[e % RING] = (double)ye * ye;
      emgSum_ += emg2_[e % RING] - (e >= W ? emg2_[(e - W) % RING] : 0.0);
    }
    low2_[v % RING] = low2;
    lowSum_ += low2 - (v >= (uint32_t)W ? low2_[(v - W) % RING] : 0.0);
    // jolt at m = e - (W-1)/2: both windows (m - W/2 .. m + (W-1)/2) are complete
    const int64_t m = e - (W - 1) / 2;
    if (m >= 0) {
      // Both windows are the W samples ending at e = m + (W-1)/2. The cleaned-EMG sum is current
      // (it ends at e); the low-pass one ended at e D samples ago, so it was kept per sample.
      const double lowRms = sqrt(fmax(lowHist_[e % RING], 0.0) / W), emgRms = sqrt(fmax(emgSum_, 0.0) / W);
      const bool j = lowRms > model_v1::CLEAN_JOLT_MV && lowRms > model_v1::CLEAN_JOLT_RATIO * emgRms;
      jolt_[m % RING] = j;
      joltCount_ += j - (m >= JOLT_WIN ? jolt_[(m - JOLT_WIN) % RING] : 0);
    }
    lowHist_[v % RING] = lowSum_;
    // gap window for p = v - LAG: readings p - D .. p + D (p + D <= v)
    const int64_t p = (int64_t)v - LAG;
    const int64_t q = p + D;  // newest reading in p's gap window
    if (q >= 0) gapCount_ += bad_[q % RING] - (q >= GAP_WIN ? bad_[(q - GAP_WIN) % RING] : 0);
    if (p < 0) return 0;
    // jolt window for p: m = p - PAD .. p + PAD, and p + PAD = m_newest above
    const bool skip = gapCount_ > 0 || p < TAPS || atEnd(p) || joltCount_ > 0;
    emit(CleanSample{(uint32_t)p, skip ? 0.0f : y_[p % RING], skip});
    return 1;
  }

  // The last D cleaned samples of a recording (known once flush() has set the end).
  bool atEnd(int64_t i) const { return end_ && i >= (int64_t)end_ - D; }

  uint32_t n_ = 0, end_ = 0;
  bool started_ = false;
  double base_ = 0, start_ = 0;
  double z_[model_v1::JOLT_SECTIONS][2] = {};
  float c_[RING] = {}, y_[RING] = {};
  double low2_[RING] = {}, emg2_[RING] = {}, lowHist_[RING] = {};  // ~24 KB
  double lowSum_ = 0, emgSum_ = 0;
  uint8_t bad_[RING] = {}, jolt_[RING] = {};
  int gapCount_ = 0, joltCount_ = 0;
};

}  // namespace clean_v1
