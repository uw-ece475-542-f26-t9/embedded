// The whole model v1 pipeline on the board: IMU + EMG samples in, a prediction per lift out.
//
//   IMU  -> forearm_angle.h -> lift_detector.h ----------------------\
//                           \-> angle_bins.h -> passes -> lift_features.h -> predictor.h -> seconds left, warnings
//   EMG  -> emg_cleaner.h --/------------------------------/
//
// Each stage is a port of the Python pipeline (model v1), checked stage by stage on recorded sets by
// tools/host_test/port_check, which drives this same class. The stages are wired here exactly as
// that check runs them, so what passes there is what runs on the board.
//
// Use:
//   setCalibration(line)  the lab kit's CAL1 line (the person's rest calibration)
//   newSet(index)         at the start of a set: samples from EMG index `index` on
//   addEmg / addImu       every sample, in time order, stamped with the EMG sample index
//   pump()                every loop: works through the bins stage's backlog a slice at a time
//   endSet()              at the end of a set: finishes the last lift
// An Observer gets each stage's output (the board: only predictions; the host check: everything).
//
// About 300 KB: on the board, allocate it in PSRAM.
//
// No Arduino code in here, so it can be tested on a computer.

#pragma once

#include <math.h>
#include <stdint.h>

#include "angle_bins.h"
#include "emg_cleaner.h"
#include "forearm_angle.h"
#include "lift_detector.h"
#include "lift_features.h"
#include "model_v1_data.h"
#include "predictor.h"

// Gets every stage's output; override what you need.
struct PipelineObserver {
  void angle(const angle_v1::AngleSample &) {}
  void lift(const lift_v1::Lift &) {}
  void clean(const clean_v1::CleanSample &) {}
  void pass(const bins_v1::Pass &) {}
  void row(const features_v1::Row &) {}
  void prediction(const features_v1::Row &, const predict_v1::Output &) {}
};

template <class Observer = PipelineObserver>
class FatiguePipeline {
 public:
  explicit FatiguePipeline(Observer &obs) : obs_(obs) {}

  // The lab kit's CAL1 line. False (calibration unchanged) if it doesn't parse.
  bool setCalibration(const char *line, size_t len) {
    features_v1::Calibration c;
    if (!features_v1::parseCalibration(line, len, c)) return false;
    cal_ = c;
    calibrated_ = true;
    return true;
  }
  void setCalibration(const features_v1::Calibration &c) {
    cal_ = c;
    calibrated_ = true;
  }
  bool calibrated() const { return calibrated_; }
  const features_v1::Calibration &calibration() const { return cal_; }

  // A new set from EMG sample `base` on (earlier samples are ignored). fs: the EMG rate times are
  // measured in (the board: EMG_FS; the host check: the recording's). budget: bins samples per pump
  // (0: no limit).
  void newSet(uint32_t base, double fs = model_v1::EMG_FS, int budget = 0) {
    base_ = base;
    fs_ = fs;
    nextEmg_ = 0;
    active_ = true;
    lifts_ = 0;
    angle_.begin();
    lift_.begin();
    clean_.begin();
    bins_.begin(fs);
    bins_.setBudget(budget);
    features_.begin(cal_, fs);
    predict_.begin();
  }

  // Every EMG sample (mV at the pin, as the capture frames carry it), in order.
  void addEmg(uint32_t index, float mv) {
    if (!active_ || index < base_) return;
    const uint32_t i = index - base_;
    while (nextEmg_ < i) {  // samples that never came are missing
      clean_.add(NAN, onClean_);
      nextEmg_++;
    }
    if (i < nextEmg_) return;  // already had it
    clean_.add(mv, onClean_);
    nextEmg_++;
  }

  // Every IMU sample: stamp = the EMG sample index it was read at; a in g, w in deg/s (bias removed).
  void addImu(uint32_t stamp, const float a[3], const float w[3]) {
    if (!active_ || stamp < base_) return;
    angle_.update((stamp - base_) / fs_, a, w, onAngle_);
  }

  void pump() {
    if (active_) bins_.pump(onPass_);
    if (active_) features_.progress(bins_.processed(), onRow_);
  }

  // The end of the set: what's left, with the samples there are.
  void endSet() {
    if (!active_) return;
    lift_.flush(onLift_);
    clean_.flush(onClean_);
    bins_.flush(onPass_);
    features_.flush(onRow_);
    active_ = false;
  }

  bool active() const { return active_; }
  uint32_t lifts() const { return lifts_; }
  bool hangKnown() const { return angle_.hangKnown(); }
  // Anything that ran out of room (results may then differ from the pipeline's).
  bool overflowed() const {
    return angle_.overflowed() || lift_.overflowed() || bins_.overflowed() || features_.overflowed();
  }
  uint32_t letGo() const { return bins_.letGo(); }

  // For the host check: the stages themselves.
  const angle_v1::ForearmAngle &angleStage() const { return angle_; }
  const lift_v1::LiftDetector &liftStage() const { return lift_; }
  const bins_v1::AngleBins &binStage() const { return bins_; }
  const features_v1::LiftFeatures &featureStage() const { return features_; }

 private:
  // Each stage's output goes on to the next, in the order the host check verified.
  struct OnRow {
    FatiguePipeline *p;
    void operator()(const features_v1::Row &r) const {
      p->obs_.row(r);
      predict_v1::Output o;
      if (p->predict_.add(r, o)) p->obs_.prediction(r, o);
    }
  };
  struct OnPass {
    FatiguePipeline *p;
    void operator()(const bins_v1::Pass &x) const {
      p->obs_.pass(x);
      p->features_.addPass(x);
    }
  };
  struct OnLift {
    FatiguePipeline *p;
    void operator()(const lift_v1::Lift &lf) const {
      p->lifts_++;
      p->obs_.lift(lf);
      p->features_.addLift(lf);
    }
  };
  struct OnClean {
    FatiguePipeline *p;
    void operator()(const clean_v1::CleanSample &c) const {
      p->obs_.clean(c);
      p->features_.addClean(c);
      p->bins_.addClean(c, p->onPass_);
      p->features_.progress(p->bins_.processed(), p->onRow_);
    }
  };
  struct OnAngle {
    FatiguePipeline *p;
    void operator()(const angle_v1::AngleSample &s) const {
      p->obs_.angle(s);
      p->lift_.add(s, p->onLift_);
      p->bins_.setHangKnown(p->angle_.hangKnownT());
      p->bins_.addAngle(s.t, s.angleDeg, s.rateDps, p->onPass_);
    }
  };

  Observer &obs_;
  features_v1::Calibration cal_;
  bool calibrated_ = false, active_ = false;
  uint32_t base_ = 0, nextEmg_ = 0, lifts_ = 0;
  double fs_ = model_v1::EMG_FS;
  angle_v1::ForearmAngle angle_;
  lift_v1::LiftDetector lift_;
  clean_v1::EmgCleaner clean_;
  bins_v1::AngleBins bins_;
  features_v1::LiftFeatures features_;
  predict_v1::Predictor predict_;
  OnRow onRow_{this};
  OnPass onPass_{this};
  OnLift onLift_{this};
  OnClean onClean_{this};
  OnAngle onAngle_{this};
};
