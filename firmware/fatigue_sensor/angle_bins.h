// Pairs the cleaned EMG with the forearm angle and cuts it into passes through 15 deg angle bins:
// the pipeline's find_passes (pipeline/bins.py, model v1), ported sample for sample.
// tools/host_test/port_check compares it with the pipeline's own output on recorded sets.
//
//   1. Each cleaned EMG sample gets the angle and its rate, interpolated between the IMU samples
//      either side (in EMG-index space: IMU readings are stamped with the EMG index). No angle
//      before "hanging" was fixed, after the last IMU sample, or across an IMU gap over
//      ANGLE_MAX_IMU_GAP_S. Direction from the rate: lifting / lowering beyond +-ANGLE_MOVE_DPS.
//   2. Bins: centres every 15 deg (BINS_CENTRES_DEG), each reaching BINS_HALFWIDTH_DEG either side
//      with a weight fading from 1 at the centre to 0 at the edge, separately for lifting and
//      lowering: 18 bins, each drawing boxes around its runs of "inside and moving the right way".
//   3. A stall that stays inside the bin without reversing, for at most BINS_MERGE_N samples, joins
//      two runs into one pass. A pass's weight per sample = bin weight, 0 where the sample is skipped
//      (cleaning) or not moving the right way. Kept if its weights add to BINS_MIN_WEIGHT and it
//      spans BINS_MIN_SPAN samples.
//   4. Out: where it is (start, stop), its weighted centre (the features centre their spectrum
//      window there), weight total, mean speed, and when the pipeline says the board knows it.
//
// Angles only exist once hanging is fixed (the angle stage then sends the backlog at once), so
// cleaned samples wait here until their angle can be known: up to WAIT samples (~8 s). Older ones
// are let go with no angle (counted in letGo()). That can't change a pass: hanging is fixed during
// the first lift, so 8 s before it the arm is hanging still, and no pass is moving there.
//
// No Arduino code in here, so it can be tested on a computer.

#pragma once

#include <math.h>
#include <stdint.h>

#include "emg_cleaner.h"
#include "model_v1_data.h"

namespace bins_v1 {

constexpr int N_BINS = sizeof(model_v1::BINS_CENTRES_DEG) / sizeof(model_v1::BINS_CENTRES_DEG[0]);
constexpr int N_DIRS = model_v1::BINS_LOWERING ? 2 : 1;

struct Pass {
  float binDeg;      // bin centre
  int8_t direction;  // +1 lifting, -1 lowering
  uint32_t start;    // first EMG sample
  uint32_t stop;     // one past the last
  double midIndex;   // weighted centre, in EMG samples
  double tMid;       // the same in s
  double tKnown;     // s: when the pipeline counts it as known (end + cleaning and IMU latency)
  float weightSum;   // weighted samples
  float speedDps;    // mean |rate| over the pass
};

class AngleBins {
 public:
  static constexpr int WAIT = 16384;  // cleaned samples held while hanging isn't fixed yet (~8 s, 16 KB)
  // IMU samples kept: enough to cover the whole WAIT backlog (WAIT / IMU_STEP_N = 341) when the work
  // budget lets it be processed a slice at a time.
  static constexpr int IMU = 512;

  // fs: the EMG rate times are measured in (the board: EMG_FS; the host check: each recording's).
  void begin(double fs = model_v1::EMG_FS) {
    fs_ = fs;
    next_ = 0;
    nClean_ = nImu_ = imuHead_ = 0;
    haveFirst_ = flushing_ = overflowed_ = false;
    budget_ = 0;
    letGo_ = 0;
    hangKnownT_ = NAN;
    for (auto &d : m_)
      for (auto &b : d) b = Machine();
  }

  void setHangKnown(double t) { hangKnownT_ = t; }

  // At most this many cleaned samples are processed per call (0: all that can be). On the board the
  // backlog released when hanging is fixed (up to WAIT samples) would otherwise run in one go and hold
  // up the ADC; the sketch calls pump() every loop to work through it. Same results either way.
  void setBudget(int samples) { budget_ = samples; }

  // Process what's waiting, within the budget.
  template <class Emit>
  int pump(Emit &&emit) { return drain(emit); }

  // IMU samples with a known angle, in order (from the angle stage), t = EMG index / fs.
  template <class Emit>
  int addAngle(double t, float angleDeg, float rateDps, Emit &&emit) {
    const uint32_t stamp = (uint32_t)llround(t * fs_);
    if (!haveFirst_) {
      haveFirst_ = true;
      firstStamp_ = stamp;
    }
    if (nImu_ == IMU) {  // oldest not needed any more if drain() has passed it; else note it
      imuHead_ = (imuHead_ + 1) % IMU;
      nImu_--;
      overflowed_ = true;
    }
    imu_[(imuHead_ + nImu_++) % IMU] = Imu{stamp, angleDeg, rateDps};
    return drain(emit);
  }

  // Cleaned EMG samples, in order (from the cleaner).
  template <class Emit>
  int addClean(const clean_v1::CleanSample &c, Emit &&emit) {
    int out = 0;
    if (nClean_ == WAIT) {  // waited WAIT samples for an angle: let the oldest go with none
      letGo_++;
      out += process(next_, false, emit);
      next_++;
      nClean_--;
    }
    skip_[c.index % WAIT] = c.skip;
    nClean_++;
    return out + drain(emit);
  }

  // The end of the recording: what's left has no IMU sample after it.
  template <class Emit>
  int flush(Emit &&emit) {
    flushing_ = true;
    int out = drain(emit);
    for (int d = 0; d < N_DIRS; d++)
      for (int b = 0; b < N_BINS; b++) {
        Machine &k = m_[d][b];
        if (k.open) closeRun(k, next_);
        if (k.pending) out += finish(k, d, b, emit);
      }
    return out;
  }

  bool overflowed() const { return overflowed_; }  // the IMU ring filled: angles may be wrong
  uint32_t letGo() const { return letGo_; }         // samples let go with no angle while waiting
  uint32_t processed() const { return next_; }      // cleaned samples finished (the features wait on it)

 private:
  struct Imu {
    uint32_t stamp;
    float angle, rate;
  };
  struct Sums {
    double w = 0, wn = 0, rate = 0;
    uint32_t n = 0;
    void add(const Sums &o) {
      w += o.w;
      wn += o.wn;
      rate += o.rate;
      n += o.n;
    }
  };
  struct Machine {
    bool open = false, pending = false, gapOk = false;
    uint32_t i = 0, j = 0;
    Sums run, gap;  // the pass so far (start .. now or .. j), and the stall after j
  };

  // Process every waiting cleaned sample whose angle can be known now.
  template <class Emit>
  int drain(Emit &&emit) {
    int out = 0, done = 0;
    while (nClean_ && (!budget_ || done < budget_ || flushing_)) {
      const uint32_t n = next_;
      bool ready;
      if (!haveFirst_) ready = false;                     // hanging not fixed: wait
      else if (n < firstStamp_) ready = true;             // before it: no angle
      else ready = flushing_ || (nImu_ && imu_[(imuHead_ + nImu_ - 1) % IMU].stamp > n);
      if (!ready) break;
      out += process(n, true, emit);
      next_++;
      nClean_--;
      done++;
    }
    return out;
  }

  // Angle and rate at EMG sample n, as np.interp (and the gap test) in find_passes do.
  bool angleAt(uint32_t n, double &angle, double &rate) {
    // drop IMU samples that no later sample needs (keep the last one at or before n, and the one before it for the gap)
    while (nImu_ >= 3 && imu_[(imuHead_ + 2) % IMU].stamp <= n) {
      imuHead_ = (imuHead_ + 1) % IMU;
      nImu_--;
    }
    int a = -1;  // last sample with stamp <= n
    for (int k = 0; k < nImu_; k++)
      if (imu_[(imuHead_ + k) % IMU].stamp <= n) a = k;
      else break;
    if (a < 0 || a + 1 >= nImu_) {
      // at the very last sample: its own value; past it (or before the first): none
      if (a >= 0 && a + 1 == nImu_ && imu_[(imuHead_ + a) % IMU].stamp == n && flushing_) {
        const Imu &s = imu_[(imuHead_ + a) % IMU];
        angle = s.angle;
        rate = s.rate;
        return gapOkAt(n);
      }
      return false;
    }
    const Imu &s0 = imu_[(imuHead_ + a) % IMU], &s1 = imu_[(imuHead_ + a + 1) % IMU];
    const double f = (double)(n - s0.stamp) / (double)(s1.stamp - s0.stamp);
    angle = s0.angle + (s1.angle - s0.angle) * f;
    rate = s0.rate + (s1.rate - s0.rate) * f;
    return gapOkAt(n);
  }

  // find_passes' gap test: the IMU interval ending at the first sample at or after n.
  bool gapOkAt(uint32_t n) const {
    int b = -1;
    for (int k = 0; k < nImu_; k++)
      if (imu_[(imuHead_ + k) % IMU].stamp >= n) {
        b = k;
        break;
      }
    if (b < 0) b = nImu_ - 1;  // past the end: the last interval
    if (b < 1) return true;    // its predecessor is before hanging was fixed: not kept (spacing is normal there)
    const uint32_t gap = imu_[(imuHead_ + b) % IMU].stamp - imu_[(imuHead_ + b - 1) % IMU].stamp;
    return gap / fs_ <= model_v1::ANGLE_MAX_IMU_GAP_S;
  }

  template <class Emit>
  int process(uint32_t n, bool withAngle, Emit &&emit) {
    double angle = NAN, rate = NAN;
    if (!withAngle || n < firstStamp_ || !angleAt(n, angle, rate)) angle = rate = NAN;
    const bool usable = !skip_[n % WAIT] && !isnan(angle);
    const int dir = rate > model_v1::ANGLE_MOVE_DPS ? 1 : (rate < -model_v1::ANGLE_MOVE_DPS ? -1 : 0);
    int out = 0;
    for (int di = 0; di < N_DIRS; di++) {
      const int d = di == 0 ? 1 : -1;
      const bool moving = dir == d, reversed = dir == -d;
      for (int b = 0; b < N_BINS; b++) {
        Machine &k = m_[di][b];
        double w = 0;
        if (!isnan(angle)) w = fmax(0.0, 1.0 - fabs(angle - model_v1::BINS_CENTRES_DEG[b]) / model_v1::BINS_HALFWIDTH_DEG);
        const bool inside = w > 0, cand = inside && moving;
        Sums here;
        here.w = w * usable * moving;
        here.wn = here.w * n;
        here.rate = isnan(rate) ? 0 : fabs(rate);
        here.n = 1;
        if (k.open) {
          if (cand) {
            k.run.add(here);
            continue;
          }
          closeRun(k, n);
        } else if (cand) {
          if (k.pending && k.gapOk && n - k.j <= (uint32_t)model_v1::BINS_MERGE_N) {
            k.run.add(k.gap);  // a stall: one pass
          } else {
            if (k.pending) out += finish(k, di, b, emit);
            k.i = n;
            k.run = Sums();
          }
          k.pending = false;
          k.open = true;
          k.run.add(here);
          continue;
        }
        if (k.pending) {  // a sample in the stall after a run
          k.gapOk = k.gapOk && inside && !reversed;
          k.gap.add(here);
          if (!k.gapOk || n - k.j + 1 > (uint32_t)model_v1::BINS_MERGE_N) out += finish(k, di, b, emit);
        }
      }
    }
    return out;
  }

  void closeRun(Machine &k, uint32_t j) {
    k.open = false;
    k.pending = true;
    k.gapOk = true;
    k.j = j;
    k.gap = Sums();
  }

  template <class Emit>
  int finish(Machine &k, int di, int b, Emit &&emit) {
    k.pending = false;
    const uint32_t span = k.j - k.i;
    if (k.run.w < model_v1::BINS_MIN_WEIGHT || span < (uint32_t)model_v1::BINS_MIN_SPAN) return 0;
    constexpr int latency = clean_v1::EmgCleaner::D + model_v1::JOLT_RMS_N / 2 + model_v1::JOLT_PAD_N + model_v1::IMU_STEP_N;
    const double end = (k.j - 1) / fs_;
    Pass p;
    p.binDeg = model_v1::BINS_CENTRES_DEG[b];
    p.direction = di == 0 ? 1 : -1;
    p.start = k.i;
    p.stop = k.j;
    p.midIndex = k.run.wn / k.run.w;
    p.tMid = p.midIndex / fs_;
    p.tKnown = fmax(end, isnan(hangKnownT_) ? end : hangKnownT_) + latency / fs_;
    p.weightSum = (float)k.run.w;
    p.speedDps = (float)(k.run.rate / span);
    emit(p);
    return 1;
  }

  double fs_ = model_v1::EMG_FS, hangKnownT_ = NAN;
  uint32_t next_ = 0, firstStamp_ = 0, letGo_ = 0;
  int nClean_ = 0, nImu_ = 0, imuHead_ = 0, budget_ = 0;
  bool haveFirst_ = false, flushing_ = false, overflowed_ = false;
  uint8_t skip_[WAIT] = {};
  Imu imu_[IMU];
  Machine m_[N_DIRS][N_BINS];
};

}  // namespace bins_v1
