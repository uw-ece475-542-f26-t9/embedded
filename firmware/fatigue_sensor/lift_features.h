// One row of features per lift: the pipeline's lift_features and model_rows (pipeline/features.py,
// pipeline/model.py, model v1), ported for what model v1 uses. tools/host_test/port_check compares
// it with the pipeline's own output on recorded sets.
//
//   1. Each lifting pass gets a spectrum: FEATURES_FIXED_WINDOW cleaned samples (Hann, skipped samples
//      weighted 0) centred on the pass's weighted centre, mean removed, zero-padded to CLEAN_NFFT,
//      as power density. Then cleaned with the rest calibration: bins within CLEAN_HUM_HALFWIDTH_HZ
//      of a hum / interference line are redrawn as a straight line between their neighbours, and the
//      resting noise spectrum is subtracted (never below 0). Only the 20-450 Hz bins are kept.
//   2. A lift's passes: lifting passes whose centre is within 0.1 s of the lift. Per angle bin, the
//      mean of their spectra.
//   3. Baseline: the set's first FEATURES_BASELINE_LIFTS lifts. Per angle bin with at least
//      FEATURES_MIN_BASELINE_PASSES passes, the mean spectrum and its band power.
//   4. Per lift after the baseline, over the bins it shares with the baseline (at least
//      FEATURES_MIN_BINS, else no EMG features):
//        mdf_ratio  (#1) middle frequency of the pooled spectrum (each bin / its baseline power,
//                        added) over the same for the baseline;
//        loud_ratio (#8) mean over the bins of sqrt(band power / baseline power);
//        rms_mv          sqrt(mean band power), for every lift (the dead-EMG check);
//      and from the lift detector, relative to the baseline lifts' medians:
//        speed_loss (#15) 1 - peak speed / median; top_change (#17) top - median;
//        tremor_ratio (#22) tremor / median.
//   5. Dead EMG: from the first lift with rms_mv under DEAD_EMG_RATIO x the resting noise, the EMG
//      values are missing (NaN). The IMU ones stay.
//   6. When known: the pipeline's t_known (the lift's top, and every pass's window, cleaned).
//
// The rest calibration (lines, noise spectrum, resting noise) comes from the laptop: the lab kit
// computes it from the rest recording and sends one CAL1 line (parseCalibration).
// Rows come out in lift order: the baseline lifts' together once the baseline is complete.
// About 140 KB of state (80 KB cleaned-EMG ring, 35 KB pass spectra): on the board, in PSRAM. A
// 512-point FFT per pass (~20 per lift).
//
// No Arduino code in here, so it can be tested on a computer.

#pragma once

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "angle_bins.h"
#include "emg_cleaner.h"
#include "lift_detector.h"
#include "model_v1_data.h"

namespace features_v1 {

constexpr int NFFT = model_v1::CLEAN_NFFT;
constexpr int NHALF = NFFT / 2 + 1;
constexpr int WIN = model_v1::FEATURES_FIXED_WINDOW;
constexpr int NB = bins_v1::N_BINS;
constexpr int MAX_BAND = 128;  // band bins kept per spectrum: 20-450 Hz is 110 bins at ~2 kHz
static_assert(model_v1::FEATURES_BASELINE_LIFTS == 3, "median3() assumes a 3-lift baseline");

// From the person's rest recording (pipeline/clean.py rest_check, .cleaner()).
struct Calibration {
  int nLines = 0;
  float linesHz[16] = {};   // hum and interference lines to redraw
  float noise[NHALF] = {};  // resting noise power density on the NFFT bins, lines already dropped
  float noiseMv = NAN;      // resting noise RMS in the band (the dead-EMG floor); NAN: no rest recording
};

// Same CRC-16 as capture::crc16 (capture.h needs Arduino's Print; this header doesn't).
inline uint16_t calCrc16(const char *p, size_t n) {
  uint16_t crc = 0xFFFF;
  while (n--) {
    crc ^= (uint16_t)(uint8_t)(*p++) << 8;
    for (int i = 0; i < 8; i++) crc = crc & 0x8000 ? (crc << 1) ^ 0x1021 : crc << 1;
  }
  return crc;
}

// The lab kit's calibration line (pipeline/clean.py calibration_line):
//   CAL1 <noise_mv> <n lines> <lines Hz...> <n psd> <psd...> <crc16 hex>
// The CRC covers everything before its space. Returns false (cal untouched) for a garbled line, a
// wrong count, or more lines than Calibration holds.
inline bool parseCalibration(const char *line, size_t len, Calibration &cal) {
  while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) len--;
  size_t sp = len;
  while (sp && line[sp - 1] != ' ') sp--;
  if (sp < 6 || strncmp(line, "CAL1 ", 5) != 0) return false;
  char hex[8] = {};
  if (len - sp >= sizeof hex) return false;
  memcpy(hex, line + sp, len - sp);
  if ((uint16_t)strtoul(hex, nullptr, 16) != calCrc16(line, sp - 1)) return false;
  Calibration c;
  const char *p = line + 5, *end = line + sp - 1;
  char *q;
  auto next = [&](double &v) {
    if (p >= end) return false;
    v = strtod(p, &q);
    if (q == p || q > end) return false;
    p = q;
    return true;
  };
  double v, n;
  if (!next(v)) return false;
  c.noiseMv = (float)v;
  if (!next(n) || n < 0 || n > 16 || n != (int)n) return false;
  c.nLines = (int)n;
  for (int k = 0; k < c.nLines; k++) {
    if (!next(v)) return false;
    c.linesHz[k] = (float)v;
  }
  if (!next(n) || n != NHALF) return false;
  for (int k = 0; k < NHALF; k++) {
    if (!next(v)) return false;
    c.noise[k] = (float)v;
  }
  while (p < end && *p == ' ') p++;
  if (p != end) return false;  // anything left over: not the format
  cal = c;
  return true;
}

struct Row {
  double tStart, tEnd, tKnown;
  bool isBaseline;
  float topDeg, peakDps, tremorDps;
  int nPasses;
  float weight;
  float speedLoss, topChange, tremorRatio;  // NAN for the baseline lifts
  float nBins;                              // NAN once the EMG is dead
  float emgOk;                              // 1 / 0, NAN once the EMG is dead
  float rmsMv, mdfRatio, loudRatio;         // NAN where unknown or dead
};

// 512-point FFT (radix 2, in place), float. Precomputed twiddles and bit reversal.
class Fft {
 public:
  Fft() {
    for (int k = 0; k < NFFT / 2; k++) {
      cos_[k] = (float)cos(2 * M_PI * k / NFFT);
      sin_[k] = (float)-sin(2 * M_PI * k / NFFT);
    }
    int bits = 0;
    while ((1 << bits) < NFFT) bits++;
    for (int i = 0; i < NFFT; i++) {
      int r = 0;
      for (int b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      rev_[i] = (uint16_t)r;
    }
  }
  void run(float re[NFFT], float im[NFFT]) const {
    for (int i = 0; i < NFFT; i++)
      if (rev_[i] > i) {
        float t = re[i];
        re[i] = re[rev_[i]];
        re[rev_[i]] = t;
        t = im[i];
        im[i] = im[rev_[i]];
        im[rev_[i]] = t;
      }
    for (int len = 2; len <= NFFT; len <<= 1) {
      const int step = NFFT / len;
      for (int i = 0; i < NFFT; i += len)
        for (int k = 0; k < len / 2; k++) {
          const float wr = cos_[k * step], wi = sin_[k * step];
          const int a = i + k, b = a + len / 2;
          const float xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - xr;
          im[b] = im[a] - xi;
          re[a] += xr;
          im[a] += xi;
        }
    }
  }

 private:
  float cos_[NFFT / 2], sin_[NFFT / 2];
  uint16_t rev_[NFFT];
};

class LiftFeatures {
 public:
  // Cleaned EMG kept for pass windows: as long as the bins stage can hold samples back while hanging
  // isn't fixed (its backlog of passes comes out at once then), so every pass it emits has its EMG.
  static constexpr int RING = bins_v1::AngleBins::WAIT;  // ~8 s: 64 KB of EMG + 16 KB of skip flags
  static constexpr int MAX_PASSES = 64;  // lifting-pass spectra waiting for their lift
  static constexpr int MAX_LOWER = 32;   // lowering passes (only their times count)
  static constexpr int MAX_LIFTS = 16;   // lifts waiting for their passes

  void begin(const Calibration &cal, double fs = model_v1::EMG_FS) {
    cal_ = cal;
    fs_ = fs;
    df_ = fs / NFFT;
    k0_ = -1;
    nBand_ = 0;
    for (int k = 0; k < NHALF; k++) {
      const double f = k * df_;
      if (f >= model_v1::CLEAN_BAND_HZ[0] && f <= model_v1::CLEAN_BAND_HZ[1]) {
        if (k0_ < 0) k0_ = k;
        nBand_++;
      }
    }
    if (nBand_ > MAX_BAND) {  // only at a much higher EMG rate
      nBand_ = MAX_BAND;
      overflowed_ |= 8;
    }
    for (int i = 0; i < WIN; i++) hann_[i] = (float)(0.5 - 0.5 * cos(2 * M_PI * i / (WIN - 1)));  // np.hanning
    for (int k = 0; k < NHALF; k++) {
      bad_[k] = false;
      for (int l = 0; l < cal_.nLines; l++)
        if (fabs(k * df_ - cal_.linesHz[l]) <= model_v1::CLEAN_HUM_HALFWIDTH_HZ) bad_[k] = true;
    }
    nClean_ = 0;
    nPass_ = nLower_ = nLift_ = 0;
    overflowed_ = 0;
    nLifts_ = 0;
    haveRef_ = dead_ = ended_ = false;
    for (int b = 0; b < NB; b++) {
      baseCount_[b] = 0;
      for (int k = 0; k < MAX_BAND; k++) baseSum_[b][k] = 0;
    }
    nBaseRows_ = 0;
    nBasePeak_ = 0;
  }

  // ---- inputs, as the stages produce them

  void addClean(const clean_v1::CleanSample &c) {
    emg_[c.index % RING] = c.emgMv;
    skip_[c.index % RING] = c.skip;
    nClean_ = c.index + 1;
    spectraDue();
  }

  void addPass(const bins_v1::Pass &p) {
    if (p.direction == -1) {
      if (nLower_ == MAX_LOWER) dropLower();
      lower_[nLower_++] = Lower{p.tMid, p.tKnown};
      return;
    }
    if (nPass_ == MAX_PASSES) {  // can't happen with real curls: drop the oldest
      dropPass(0);
      overflowed_ |= 1;
    }
    PassSpec &s = pass_[nPass_++];
    s.bin = binIndex(p.binDeg);
    s.tMid = p.tMid;
    s.tKnown = p.tKnown;
    s.weight = p.weightSum;
    s.centre = (int64_t)nearbyint(p.midIndex);  // Python round(): half to even
    s.state = WAITING;
    spectraDue();
  }

  void addLift(const lift_v1::Lift &lf) {
    if (nLift_ == MAX_LIFTS) {
      overflowed_ |= 2;
      return;
    }
    lift_[nLift_++] = lf;
  }

  // processed: how many cleaned samples the bins stage has finished (AngleBins::processed()).
  template <class Emit>
  int progress(uint32_t processed, Emit &&emit) {
    int out = 0;
    while (nLift_) {
      const lift_v1::Lift &lf = lift_[0];
      // every lifting pass centred within 0.1 s of the lift has come out of the bins stage by then
      const double done = (lf.tEnd + 0.1) * fs_ + model_v1::BINS_MERGE_N + WIN + 1;
      if (!ended_ && processed < done) break;
      spectraDue();
      if (!ended_ && anyWaitingBefore(lf.tEnd + 0.1)) break;
      out += finishLift(emit);
    }
    return out;
  }

  // The end of the recording: everything left, with what there is.
  template <class Emit>
  int flush(Emit &&emit) {
    ended_ = true;
    spectraDue();
    int out = progress(0, emit);
    if (!haveRef_) out += emitBaseline(emit);  // fewer lifts than the baseline needs
    return out;
  }

  // What filled up (0 = nothing): 1 pass spectra, 2 lifts waiting, 4 cleaned-EMG ring, 8 band bins.
  bool overflowed() const { return overflowed_ != 0; }
  int overflowWhat() const { return overflowed_; }

 private:
  enum State : uint8_t { WAITING, READY, EMPTY };
  struct PassSpec {
    int bin;
    double tMid, tKnown;
    float weight;
    int64_t centre;
    State state;
    float band[MAX_BAND];  // cleaned power density, band bins only
  };
  struct Lower {
    double tMid, tKnown;
  };
  struct BaseRow {
    Row row;
    float power[NB];  // band power of the lift's mean spectrum per bin (NAN: no pass there)
  };

  static int binIndex(float deg) {
    for (int b = 0; b < NB; b++)
      if (model_v1::BINS_CENTRES_DEG[b] == deg) return b;
    return 0;
  }

  // ---- 1. pass spectra

  void spectraDue() {
    for (int i = 0; i < nPass_; i++) {
      PassSpec &s = pass_[i];
      if (s.state != WAITING) continue;
      const int64_t a = s.centre - WIN / 2, b = a + WIN;
      if (a < 0 || (ended_ && b > (int64_t)nClean_)) {
        s.state = EMPTY;  // the window runs off the recording: the pipeline skips the pass
        continue;
      }
      if (b > (int64_t)nClean_) continue;  // not cleaned that far yet
      if (b > (int64_t)nClean_ || (int64_t)nClean_ - a > RING) {
        s.state = EMPTY;
        overflowed_ |= 4;
        continue;
      }
      s.state = spectrum(a, s.band) ? READY : EMPTY;
    }
  }

  bool spectrum(int64_t a, float band[MAX_BAND]) {
    // static, not on the stack: the board's loop task has 8 KB of stack, and this runs deep in it
    static float re[NFFT], im[NFFT], w[WIN], p[NHALF], q[NHALF];
    double sw = 0, swx = 0, sw2 = 0;
    for (int i = 0; i < WIN; i++) {
      w[i] = skip_[(a + i) % RING] ? 0.0f : hann_[i];
      sw += w[i];
      swx += w[i] * (double)emg_[(a + i) % RING];
      sw2 += (double)w[i] * w[i];
    }
    if (sw <= 0) return false;
    const double mean = swx / sw;
    for (int i = 0; i < NFFT; i++) {
      re[i] = i < WIN ? (float)((emg_[(a + i) % RING] - mean) * w[i]) : 0.0f;
      im[i] = 0;
    }
    fft_.run(re, im);
    const double scale = 1.0 / (fs_ * sw2);
    for (int k = 0; k < NHALF; k++) {
      p[k] = (float)(((double)re[k] * re[k] + (double)im[k] * im[k]) * scale);
      if (k > 0 && k < NHALF - 1) p[k] *= 2;
    }
    // redraw the line bins between their good neighbours (np.interp over the good bins)
    for (int k = 0; k < NHALF; k++) {
      if (!bad_[k]) {
        q[k] = p[k];
        continue;
      }
      int lo = k - 1, hi = k + 1;
      while (lo >= 0 && bad_[lo]) lo--;
      while (hi < NHALF && bad_[hi]) hi++;
      if (lo < 0 && hi >= NHALF) q[k] = p[k];
      else if (lo < 0) q[k] = p[hi];
      else if (hi >= NHALF) q[k] = p[lo];
      else q[k] = p[lo] + (p[hi] - p[lo]) * (float)(k - lo) / (float)(hi - lo);
    }
    for (int k = 0; k < nBand_; k++)
      band[k] = fmaxf(q[k0_ + k] - model_v1::CLEAN_NOISE_SUBTRACT * cal_.noise[k0_ + k], 0.0f);
    return true;
  }

  // ---- 2-6. rows

  bool inLift(const PassSpec &s, const lift_v1::Lift &lf) const { return lf.tStart - 0.1 <= s.tMid && s.tMid <= lf.tEnd + 0.1; }

  bool anyWaitingBefore(double t) const {
    for (int i = 0; i < nPass_; i++)
      if (pass_[i].state == WAITING && pass_[i].tMid <= t) return true;
    return false;
  }

  double bandPower(const float *p) const {
    double s = 0;
    for (int k = 0; k < nBand_; k++) s += p[k];
    return s * df_;
  }

  double middleFreq(const double *p) const {  // middle_pitch: the frequency splitting the band power in half
    static double total[MAX_BAND];
    double run = 0;
    for (int k = 0; k < nBand_; k++) total[k] = (run += p[k]);
    const double half = total[nBand_ - 1] / 2;
    if (total[nBand_ - 1] <= 0) return NAN;
    if (half <= total[0]) return k0_ * df_;
    int j = 0;
    while (j + 1 < nBand_ && total[j + 1] <= half) j++;
    if (j + 1 >= nBand_) return (k0_ + nBand_ - 1) * df_;
    const double f0 = (k0_ + j) * df_, f1 = (k0_ + j + 1) * df_;
    return f0 + (f1 - f0) * (half - total[j]) / (total[j + 1] - total[j]);
  }

  template <class Emit>
  int finishLift(Emit &&emit) {
    const lift_v1::Lift lf = lift_[0];
    for (int i = 1; i < nLift_; i++) lift_[i - 1] = lift_[i];
    nLift_--;
    const int k = nLifts_++;
    const double latency = (clean_v1::EmgCleaner::D + model_v1::JOLT_RMS_N / 2 + model_v1::JOLT_PAD_N) / fs_;
    const double half = WIN / 2 / fs_;

    Row r;
    r.tStart = lf.tStart;
    r.tEnd = lf.tEnd;
    r.isBaseline = k < model_v1::FEATURES_BASELINE_LIFTS;
    r.topDeg = lf.topDeg;
    r.peakDps = lf.peakDps;
    r.tremorDps = lf.tremorDps;
    r.tKnown = lf.tTopKnown + latency;
    r.nPasses = 0;
    double weight = 0;
    // per-bin mean spectrum of the lift's passes
    static float mean[NB][MAX_BAND];
    int count[NB] = {};
    for (int b = 0; b < NB; b++)
      for (int j = 0; j < nBand_; j++) mean[b][j] = 0;
    for (int i = 0; i < nPass_; i++) {
      const PassSpec &s = pass_[i];
      if (!inLift(s, lf)) continue;
      r.nPasses++;
      weight += s.weight;
      r.tKnown = fmax(r.tKnown, fmax(s.tKnown, s.tMid + half + latency));
      if (s.state != READY) continue;
      count[s.bin]++;
      for (int j = 0; j < nBand_; j++) mean[s.bin][j] += s.band[j];
      if (r.isBaseline) {  // the baseline: every pass of the baseline lifts, per bin
        baseCount_[s.bin]++;
        for (int j = 0; j < nBand_; j++) baseSum_[s.bin][j] += s.band[j];
      }
    }
    for (int i = 0; i < nLower_; i++)  // the lowering before this lift (only its timing counts)
      if (k >= 1 && prevEnd_ <= lower_[i].tMid && lower_[i].tMid <= lf.tStart)
        r.tKnown = fmax(r.tKnown, fmax(lower_[i].tKnown, lower_[i].tMid + half + latency));
    r.weight = (float)weight;
    for (int b = 0; b < NB; b++)
      if (count[b])
        for (int j = 0; j < nBand_; j++) mean[b][j] /= count[b];
    prevEnd_ = lf.tEnd;

    // drop what no later lift can use (a later lift starts after this one ends)
    for (int i = nPass_ - 1; i >= 0; i--)
      if (pass_[i].tMid < lf.tEnd - 0.1 && pass_[i].state != WAITING) dropPass(i);
    for (int i = nLower_ - 1; i >= 0; i--)
      if (lower_[i].tMid < lf.tStart) dropLowerAt(i);

    if (r.isBaseline) {
      BaseRow &br = baseRows_[nBaseRows_++];
      br.row = r;
      for (int b = 0; b < NB; b++) br.power[b] = count[b] ? (float)bandPower(mean[b]) : NAN;
      basePeak_[nBasePeak_] = lf.peakDps;
      baseTop_[nBasePeak_] = lf.topDeg;
      baseTremor_[nBasePeak_++] = lf.tremorDps;
      if (nBaseRows_ == model_v1::FEATURES_BASELINE_LIFTS) return emitBaseline(emit);
      return 0;
    }
    if (!haveRef_) return 0;  // can't happen: the baseline lifts come first
    // IMU features against the baseline lifts' medians
    const bool haveBase = nBasePeak_ == model_v1::FEATURES_BASELINE_LIFTS;
    const float bPeak = median3(basePeak_), bTop = median3(baseTop_), bTremor = median3(baseTremor_);
    r.speedLoss = haveBase && bPeak > 0 ? 1 - lf.peakDps / bPeak : NAN;
    r.topChange = haveBase ? lf.topDeg - bTop : NAN;
    r.tremorRatio = haveBase && bTremor > 0 ? lf.tremorDps / bTremor : NAN;
    // EMG features over the bins shared with the baseline
    int nb = 0;
    double sumPow = 0, loud = 0;
    static double pooled[MAX_BAND];
    for (int j = 0; j < nBand_; j++) pooled[j] = 0;
    for (int b = 0; b < NB; b++) {
      if (!count[b] || !refHas_[b]) continue;
      nb++;
      const double pw = bandPower(mean[b]);
      sumPow += pw;
      loud += sqrt(pw / refPower_[b]);
      for (int j = 0; j < nBand_; j++) pooled[j] += mean[b][j] / refPower_[b];
    }
    r.nBins = (float)nb;
    const bool emgOk = haveBase && nb >= model_v1::FEATURES_MIN_BINS;
    r.emgOk = emgOk ? 1.0f : 0.0f;
    r.rmsMv = nb ? (float)sqrt(sumPow / nb) : NAN;
    r.mdfRatio = r.loudRatio = NAN;
    if (emgOk) {
      static double base[MAX_BAND];
      for (int j = 0; j < nBand_; j++) base[j] = 0;
      for (int b = 0; b < NB; b++)
        if (count[b] && refHas_[b])
          for (int j = 0; j < nBand_; j++) base[j] += refSpec_[b][j] / refPower_[b];
      r.mdfRatio = (float)(middleFreq(pooled) / middleFreq(base));
      r.loudRatio = (float)(loud / nb);
    }
    deadCheck(r);
    emit(r);
    return 1;
  }

  // The baseline is complete (or the recording ended first): the reference, then the baseline rows.
  template <class Emit>
  int emitBaseline(Emit &&emit) {
    if (haveRef_) return 0;
    haveRef_ = true;
    for (int b = 0; b < NB; b++) {
      refHas_[b] = false;
      if (baseCount_[b] < model_v1::FEATURES_MIN_BASELINE_PASSES) continue;
      for (int j = 0; j < nBand_; j++) refSpec_[b][j] = (float)(baseSum_[b][j] / baseCount_[b]);
      refPower_[b] = bandPower(refSpec_[b]);
      refHas_[b] = refPower_[b] > 0;
    }
    for (int i = 0; i < nBaseRows_; i++) {
      Row r = baseRows_[i].row;
      r.speedLoss = r.topChange = r.tremorRatio = NAN;
      int nb = 0;
      double sumPow = 0;
      for (int b = 0; b < NB; b++)
        if (!isnan(baseRows_[i].power[b]) && refHas_[b]) {
          nb++;
          sumPow += baseRows_[i].power[b];
        }
      r.nBins = (float)nb;
      r.emgOk = 0.0f;
      r.rmsMv = nb ? (float)sqrt(sumPow / nb) : NAN;
      r.mdfRatio = r.loudRatio = NAN;
      deadCheck(r);
      emit(r);
    }
    return nBaseRows_;
  }

  // From the first lift with no muscle signal on, the EMG values are missing.
  void deadCheck(Row &r) {
    if (!dead_ && !isnan(cal_.noiseMv) && r.rmsMv < model_v1::DEAD_EMG_RATIO * cal_.noiseMv) dead_ = true;
    if (dead_) r.nBins = r.emgOk = r.rmsMv = r.mdfRatio = r.loudRatio = NAN;
  }

  static float median3(const float v[3]) {
    const float a = v[0], b = v[1], c = v[2];
    return fmaxf(fminf(a, b), fminf(fmaxf(a, b), c));
  }

  void dropPass(int i) {
    for (int j = i + 1; j < nPass_; j++) pass_[j - 1] = pass_[j];
    nPass_--;
  }
  void dropLower() { dropLowerAt(0); }
  void dropLowerAt(int i) {
    for (int j = i + 1; j < nLower_; j++) lower_[j - 1] = lower_[j];
    nLower_--;
  }

  Calibration cal_;
  double fs_ = model_v1::EMG_FS, df_ = 0;
  int k0_ = 0, nBand_ = 0;
  bool bad_[NHALF];
  float hann_[WIN];
  Fft fft_;
  float emg_[RING];
  uint8_t skip_[RING];
  uint32_t nClean_ = 0;
  PassSpec pass_[MAX_PASSES];
  int nPass_ = 0;
  Lower lower_[MAX_LOWER];
  int nLower_ = 0;
  lift_v1::Lift lift_[MAX_LIFTS];
  int nLift_ = 0, nLifts_ = 0;
  double prevEnd_ = 0;
  // baseline
  double baseSum_[NB][MAX_BAND];
  int baseCount_[NB];
  BaseRow baseRows_[model_v1::FEATURES_BASELINE_LIFTS];
  int nBaseRows_ = 0;
  float basePeak_[3], baseTop_[3], baseTremor_[3];
  int nBasePeak_ = 0;
  bool haveRef_ = false, dead_ = false, ended_ = false;
  int overflowed_ = 0;
  float refSpec_[NB][MAX_BAND];
  double refPower_[NB];
  bool refHas_[NB];
};

}  // namespace features_v1
