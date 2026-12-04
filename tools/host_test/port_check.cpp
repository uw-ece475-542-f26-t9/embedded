// Checks the firmware's port of the model v1 pipeline against the pipeline itself, stage by stage,
// on recorded sets (the reference values from `python -m pipeline.export`, in the private data repo).
//
//   tools/host_test/port_check.sh [../fatigue-data/reference/model-v1]
//
// Each stage reads the INPUTS the pipeline decoded (0_imu.csv, 0_emg_raw.csv), runs the firmware's
// code, and compares with that stage's reference file. One line per stage and set: the worst
// difference and PASS / FAIL. Fix the first stage that fails before looking at later ones.
//
// Stages: angle, lifts, EMG cleaning, angle bins, per-lift features, Kalman -> model -> warnings. The firmware run replays a set in time order,
// as the board sees it: IMU readings go in when their EMG stamp comes up, every stage passes its
// output on as it appears. Plus synthetic lift cases (tools/host_test/cases, from the same export)
// for paths real sets hardly reach: a hold at the top, stalls, a recording ending mid-hold.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../../firmware/fatigue_sensor/fatigue_pipeline.h"

using Table = std::map<std::string, std::vector<double>>;

// A CSV with a header row; empty cells are NaN.
static Table readCsv(const std::string &path) {
  Table t;
  std::ifstream f(path);
  if (!f) {
    fprintf(stderr, "can't read %s\n", path.c_str());
    exit(2);
  }
  std::string line, cell;
  std::getline(f, line);
  std::vector<std::string> cols;
  for (std::stringstream ss(line); std::getline(ss, cell, ',');) cols.push_back(cell);
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    for (size_t k = 0; k < cols.size(); k++) {
      if (!std::getline(ss, cell, ',')) cell.clear();
      t[cols[k]].push_back(cell.empty() ? NAN : cell == "True" ? 1.0 : cell == "False" ? 0.0 : strtod(cell.c_str(), nullptr));
    }
  }
  return t;
}

// A number from a small flat JSON file ("key": value); NaN for null or missing.
static double jsonNumber(const std::string &path, const std::string &key) {
  std::ifstream f(path);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  const size_t at = s.find("\"" + key + "\"");
  if (at == std::string::npos) return NAN;
  const size_t colon = s.find(':', at);
  const std::string rest = s.substr(colon + 1);
  if (rest.find_first_not_of(" \n") != std::string::npos && rest.compare(rest.find_first_not_of(" \n"), 4, "null") == 0) return NAN;
  return strtod(rest.c_str(), nullptr);
}

// Numbers of a JSON array ("key": [a, b, ...]).
static std::vector<double> jsonArray(const std::string &path, const std::string &key) {
  std::ifstream f(path);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  std::vector<double> out;
  const size_t at = s.find("\"" + key + "\"");
  if (at == std::string::npos) return out;
  size_t i = s.find('[', at), end = s.find(']', i);
  if (i == std::string::npos || end == std::string::npos) return out;
  const char *p = s.c_str() + i + 1;
  while (p < s.c_str() + end) {
    char *q;
    const double v = strtod(p, &q);
    if (q == p) {
      p++;
      continue;
    }
    out.push_back(v);
    p = q;
  }
  return out;
}

// The firmware's stages run on one set's inputs, in order, as on the board.
struct Run {
  std::vector<angle_v1::AngleSample> angle;
  std::vector<bool> have;
  std::vector<lift_v1::Lift> lifts;
  std::vector<clean_v1::CleanSample> clean;
  std::vector<bins_v1::Pass> passes;
  std::vector<features_v1::Row> rows;
  std::vector<predict_v1::Output> out;
  std::vector<double> outAt;  // when the board had each prediction (s on the recording's clock)
};

// Collects every stage's output from the pipeline (the board's observer only takes predictions).
struct Collector : PipelineObserver {
  Run *r = nullptr;
  double now = 0;  // the replay's clock: the newest EMG sample in
  void angle(const angle_v1::AngleSample &s) {
    if (s.index >= r->angle.size()) return;
    r->angle[s.index] = s;
    r->have[s.index] = true;
  }
  void lift(const lift_v1::Lift &lf) { r->lifts.push_back(lf); }
  void clean(const clean_v1::CleanSample &c) { r->clean.push_back(c); }
  void pass(const bins_v1::Pass &p) { r->passes.push_back(p); }
  void row(const features_v1::Row &x) { r->rows.push_back(x); }
  void prediction(const features_v1::Row &, const predict_v1::Output &o) {
    r->out.push_back(o);
    r->outAt.push_back(now);
  }
};

static Collector collector;
static FatiguePipeline<Collector> pipe(collector);  // ~300 KB: static, as on the board (there in PSRAM)
static lift_v1::LiftDetector caseLift;              // the synthetic lift cases run this stage alone

// One recorded set through the firmware pipeline (fatigue_pipeline.h), in time order as the board sees
// it: IMU readings go in when their EMG stamp comes up. budget: the bins stage's work per call, as on
// the board (0: no limit); pump() is called after every sample, as the sketch's loop does.
static Run runFirmware(const std::string &dir, int budget = 0) {
  Table in = readCsv(dir + "/0_imu.csv"), emg = readCsv(dir + "/0_emg_raw.csv");
  const double fs = jsonNumber(dir + "/2_angle_info.json", "emg_hz");  // this recording's rate (the board: EMG_FS)
  const size_t n = in["t_s"].size(), nEmg = emg["emg_mv"].size();
  Run r{std::vector<angle_v1::AngleSample>(n), std::vector<bool>(n, false), {}, {}, {}, {}, {}, {}};
  collector.r = &r;
  collector.now = 0;
  // The person's rest calibration, exactly as the lab kit sends it to the board: one CAL1 line.
  std::ifstream calFile(dir + "/0_calibration_line.txt");
  std::string calLine;
  std::getline(calFile, calLine);
  if (!pipe.setCalibration(calLine.c_str(), calLine.size())) {
    fprintf(stderr, "%s: calibration line didn't parse\n", dir.c_str());
    exit(2);
  }
  pipe.newSet(0, fs, budget);
  size_t i = 0;
  for (size_t e = 0; e < nEmg; e++) {  // each EMG sample, and the IMU readings stamped up to it
    for (; i < n && in["emg_index"][i] <= (double)e; i++) {
      const float a[3] = {(float)in["ax_g"][i], (float)in["ay_g"][i], (float)in["az_g"][i]};
      const float w[3] = {(float)in["gx_dps"][i], (float)in["gy_dps"][i], (float)in["gz_dps"][i]};
      pipe.addImu((uint32_t)in["emg_index"][i], a, w);
    }
    collector.now = e / fs;
    pipe.addEmg((uint32_t)e, (float)emg["emg_mv"][e]);
    pipe.pump();
  }
  for (; i < n; i++) {
    const float a[3] = {(float)in["ax_g"][i], (float)in["ay_g"][i], (float)in["az_g"][i]};
    const float w[3] = {(float)in["gx_dps"][i], (float)in["gy_dps"][i], (float)in["gz_dps"][i]};
    pipe.addImu((uint32_t)in["emg_index"][i], a, w);
  }
  collector.now = nEmg / fs;  // the end of the recording
  pipe.endSet();
  return r;
}

// ---- stage 1: forearm angle
static bool checkAngle(const std::string &dir, const std::string &name, const Run &run) {
  Table ref = readCsv(dir + "/2_angle.csv");
  const size_t n = run.angle.size();
  const std::vector<angle_v1::AngleSample> &got = run.angle;
  const std::vector<bool> &have = run.have;
  double worstAngle = 0, worstRate = 0;
  size_t compared = 0, dirMismatch = 0, presence = 0;
  for (size_t i = 0; i < n; i++) {
    const bool refHas = !isnan(ref["angle_deg"][i]);
    if (refHas != have[i]) {
      presence++;
      continue;
    }
    if (!refHas) continue;
    compared++;
    worstAngle = fmax(worstAngle, fabs(got[i].angleDeg - ref["angle_deg"][i]));
    worstRate = fmax(worstRate, fabs(got[i].rateDps - ref["rate_dps"][i]));
    dirMismatch += got[i].direction != (int)ref["direction"][i];
  }
  const double refKnown = jsonNumber(dir + "/2_angle_info.json", "hang_known_s");
  const double refIndex = jsonNumber(dir + "/2_angle_info.json", "hang_index");
  const bool sameHang = isnan(refKnown) ? !pipe.angleStage().hangKnown()
                                        : pipe.angleStage().hangKnown() && fabs(pipe.angleStage().hangKnownT() - refKnown) < 1e-6 &&
                                              pipe.angleStage().hangIndex() == (int32_t)refIndex;
  const double dirAgree = compared ? 1.0 - (double)dirMismatch / compared : 1.0;
  const bool pass = presence == 0 && sameHang && worstAngle <= 0.1 && dirAgree >= 0.999 && !pipe.angleStage().overflowed();
  printf("angle  %-20s %5zu samples | angle max |diff| %.4f deg | rate max |diff| %.3f deg/s | direction agree %.2f%% | "
         "hanging fixed at %.3f s (pipeline %.3f s, window from sample %d vs %.0f)%s%s | %s\n",
         name.c_str(), compared, worstAngle, worstRate, 100 * dirAgree, pipe.angleStage().hangKnownT(), refKnown,
         pipe.angleStage().hangIndex(), refIndex, presence ? " | samples known in one but not the other: " : "",
         presence ? std::to_string(presence).c_str() : "", pass ? "PASS" : "FAIL");
  return pass;
}

// ---- stage 2: lifts (what model v1 uses: timing, top angle, peak speed, tremor)
static bool checkLifts(const std::string &dir, const std::string &name, const Run &run) {
  Table ref = readCsv(dir + "/3_lifts.csv");
  const size_t nRef = ref["i0"].size(), nGot = run.lifts.size();
  size_t sameSpan = 0;
  double worstTop = 0, worstPeak = 0, worstTremor = 0, worstKnown = 0;
  for (size_t k = 0; k < nRef && k < nGot; k++) {
    const lift_v1::Lift &g = run.lifts[k];
    sameSpan += g.i0 == (uint32_t)ref["i0"][k] && g.i1 == (uint32_t)ref["i1"][k];
    worstKnown = fmax(worstKnown, fabs(g.tTopKnown - ref["t_top_known"][k]));
    worstTop = fmax(worstTop, fabs(g.topDeg - ref["top_deg"][k]));
    worstPeak = fmax(worstPeak, fabs(g.peakDps - ref["peak_dps"][k]));
    worstTremor = fmax(worstTremor, ref["tremor_dps"][k] > 0 ? fabs(g.tremorDps - ref["tremor_dps"][k]) / ref["tremor_dps"][k]
                                                               : fabs(g.tremorDps));
  }
  const bool pass = nRef == nGot && sameSpan == nRef && worstKnown < 1e-6 && worstTop <= 0.1 && worstPeak <= 0.1 &&
                    worstTremor <= 0.01 && !pipe.liftStage().overflowed() && !caseLift.overflowed();
  printf("lifts  %-20s %2zu lifts (pipeline %zu) | same start/end %zu/%zu | top final max |diff| %.1e s | top %.4f deg | "
         "peak speed %.4f deg/s | tremor %.3f%% | %s\n",
         name.c_str(), nGot, nRef, sameSpan, nRef, worstKnown, worstTop, worstPeak, 100 * worstTremor, pass ? "PASS" : "FAIL");
  return pass;
}

// A synthetic case: an angle stream straight into the lift detector.
static Run runCase(const std::string &dir) {
  Table in = readCsv(dir + "/angle_in.csv");
  Run r;
  caseLift.begin();
  auto onLift = [&](const lift_v1::Lift &lf) { r.lifts.push_back(lf); };
  for (size_t i = 0; i < in["t_s"].size(); i++) {
    const angle_v1::AngleSample s{(uint32_t)i, in["t_s"][i], (float)in["angle_deg"][i], (float)in["rate_dps"][i],
                                  (int8_t)in["direction"][i], 0.0f};
    caseLift.add(s, onLift);
  }
  caseLift.flush(onLift);
  return r;
}

// ---- stage 3: EMG cleaning (band-pass, centring, skipped samples)
static bool checkClean(const std::string &dir, const std::string &name, const Run &run) {
  Table ref = readCsv(dir + "/1_emg_clean.csv");
  const size_t n = ref["emg_mv"].size();
  size_t skipMismatch = 0, inOrder = run.clean.size() == n, compared = 0;
  double worst = 0, ss = 0;
  for (size_t i = 0; i < n && i < run.clean.size(); i++) {
    const clean_v1::CleanSample &c = run.clean[i];
    inOrder &= c.index == i;
    const bool refSkip = ref["skip"][i] != 0;
    if (refSkip != c.skip) {
      skipMismatch++;
      continue;
    }
    if (refSkip) continue;
    compared++;
    worst = fmax(worst, fabs(c.emgMv - ref["emg_mv"][i]));
    ss += ref["emg_mv"][i] * ref["emg_mv"][i];
  }
  const double rms = compared ? sqrt(ss / compared) : 0;
  // The band-pass is designed at the median EMG rate, the pipeline's at each recording's own (+-0.003%),
  // so allow 0.01% of the signal's RMS.
  const bool pass = inOrder && skipMismatch <= n / 10000 && worst <= 1e-4 * rms;
  printf("clean  %-20s %6zu samples (pipeline %zu) | skipped differ %zu | EMG max |diff| %.2e mV (signal RMS %.2f mV) | %s\n",
         name.c_str(), run.clean.size(), n, skipMismatch, worst, rms, pass ? "PASS" : "FAIL");
  return pass;
}

// ---- stage 4: angle bins (passes)
static bool checkPasses(const std::string &dir, const std::string &name, const Run &run) {
  Table ref = readCsv(dir + "/4_passes.csv");
  const size_t nRef = ref["start"].size();
  std::map<std::string, const bins_v1::Pass *> got;
  auto key = [](double bin, double dir, double start, double stop) {
    char k[64];
    snprintf(k, sizeof k, "%.0f/%.0f/%.0f/%.0f", bin, dir, start, stop);
    return std::string(k);
  };
  for (const auto &p : run.passes) got[key(p.binDeg, p.direction, p.start, p.stop)] = &p;
  size_t matched = 0;
  double tMid = 0, tKnown = 0, weight = 0, speed = 0;
  for (size_t k = 0; k < nRef; k++) {
    auto it = got.find(key(ref["bin_deg"][k], ref["direction"][k], ref["start"][k], ref["stop"][k]));
    if (it == got.end()) continue;
    const bins_v1::Pass &p = *it->second;
    matched++;
    tMid = fmax(tMid, fabs(p.tMid - ref["t_mid_s"][k]));
    tKnown = fmax(tKnown, fabs(p.tKnown - ref["t_known_s"][k]));
    weight = fmax(weight, fabs(p.weightSum - ref["weight_sum"][k]) / ref["weight_sum"][k]);
    speed = fmax(speed, fabs(p.speedDps - ref["speed_dps"][k]) / ref["speed_dps"][k]);
  }
  const size_t onlyRef = nRef - matched, onlyGot = run.passes.size() - matched;
  // Exact start/stop for almost all: the angle stage differs from the pipeline by ~0.0005 deg, so a
  // bin edge crossed right at a sample boundary can move a pass by one sample now and then.
  const bool pass = (onlyRef + onlyGot) <= nRef / 100 && tMid <= 1e-4 && tKnown <= 1e-6 && weight <= 1e-3 &&
                    speed <= 1e-3 && !pipe.binStage().overflowed();
  printf("passes %-20s %4zu passes (pipeline %zu) | identical span %zu, only pipeline %zu, only firmware %zu | "
         "centre %.1e s | known %.1e s | weight %.4f%% | speed %.4f%% | let go waiting %u | %s\n",
         name.c_str(), run.passes.size(), nRef, matched, onlyRef, onlyGot, tMid, tKnown, 100 * weight, 100 * speed,
         pipe.binStage().letGo(), pass ? "PASS" : "FAIL");
  return pass;
}

// ---- stage 5: per-lift features (what model v1 uses), after dead-EMG blanking
static bool checkFeatures(const std::string &dir, const std::string &name, const Run &run) {
  Table ref = readCsv(dir + "/6_features.csv");
  const size_t nRef = ref["t_start"].size(), nGot = run.rows.size();
  double tKnown = 0, imu = 0, emg = 0;
  size_t countsDiffer = 0, nanDiffer = 0;
  auto rel = [](double a, double b) { return fabs(a - b) / fmax(fabs(b), 1e-9); };
  auto cmp = [&](double got, double want, double &worst, bool relative) {
    if (isnan(got) != isnan(want)) {
      nanDiffer++;
      return;
    }
    if (!isnan(got)) worst = fmax(worst, relative ? rel(got, want) : fabs(got - want));
  };
  for (size_t k = 0; k < nRef && k < nGot; k++) {
    const features_v1::Row &g = run.rows[k];
    tKnown = fmax(tKnown, fabs(g.tKnown - ref["t_known"][k]));
    countsDiffer += g.nPasses != (int)ref["n_passes"][k] || g.isBaseline != (ref["is_baseline"][k] != 0);
    double nb = 0, ok = 0;
    cmp(g.nBins, ref["n_bins"][k], nb, false);
    cmp(g.emgOk, ref["emg_ok"][k], ok, false);
    countsDiffer += nb > 0 || ok > 0;
    cmp(g.speedLoss, ref["speed_loss"][k], imu, false);
    cmp(g.topChange, ref["top_change"][k], imu, false);
    cmp(g.tremorRatio, ref["tremor_ratio"][k], imu, true);
    cmp(g.rmsMv, ref["rms_mv"][k], emg, true);
    cmp(g.mdfRatio, ref["mdf_ratio"][k], emg, true);
    cmp(g.loudRatio, ref["loud_ratio"][k], emg, true);
  }
  // The cleaned EMG differs from the pipeline's by ~0.003% (filters at the median EMG rate) and the
  // FFT is float; averaging spectra over passes and bins shrinks that to ~0.00005%. Allow 0.01%.
  const bool pass = nRef == nGot && countsDiffer == 0 && nanDiffer == 0 && tKnown <= 1e-5 && imu <= 1e-4 &&
                    emg <= 1e-4 && !pipe.featureStage().overflowed();
  printf("feats  %-20s %2zu lifts (pipeline %zu) | counts differ %zu | missing differ %zu | known %.1e s | "
         "IMU features %.1e | EMG features %.4f%% | overflow %d | %s\n",
         name.c_str(), nGot, nRef, countsDiffer, nanDiffer, tKnown, imu, 100 * emg, pipe.featureStage().overflowWhat(),
         pass ? "PASS" : "FAIL");
  return pass;
}

// ---- stage 6: Kalman filters -> model -> seconds left -> warnings
static bool checkModel(const std::string &dir, const std::string &name, const Run &run) {
  Table ref = readCsv(dir + "/7_model.csv");
  const size_t nRef = ref["t_start"].size();
  double state = 0, inputs = 0, seconds = 0;
  size_t matched = 0, warnDiffer = 0, nanDiffer = 0;
  std::vector<double> late;  // how long after the pipeline's known time the board had it
  for (size_t k = 0; k < nRef; k++) {
    const predict_v1::Output *o = nullptr;  // the pipeline drops lifts after the operator's "end": match by start
    for (const auto &c : run.out)
      if (fabs(c.tStart - ref["t_start"][k]) < 1e-4) o = &c;
    if (!o) continue;
    matched++;
    late.push_back(run.outAt[o - run.out.data()] - o->tKnown);
    for (int f = 0; f < model_v1::N_FILTERS; f++) {
      const std::string feat = model_v1::KALMAN[f].feature;
      state = fmax(state, fabs(o->level[f] - ref[feat + "_level"][k]));
      if (model_v1::KALMAN[f].trend) state = fmax(state, fabs(o->slope[f] - ref[feat + "_slope"][k]));
    }
    for (int i = 0; i < model_v1::N_IN; i++) {
      char col[32];
      snprintf(col, sizeof col, "x%d_%s", i, model_v1::INPUTS[i].id);
      const double want = ref[col][k];
      if (isnan(o->x[i]) != isnan(want)) nanDiffer++;
      else if (!isnan(want)) inputs = fmax(inputs, fabs(o->x[i] - want));
    }
    seconds = fmax(seconds, fabs(o->secondsLeft - ref["seconds_left"][k]));
    warnDiffer += o->warn2 != (ref["warn_2rep"][k] != 0) || o->warn1 != (ref["warn_1rep"][k] != 0);
  }
  const bool pass = matched == nRef && nanDiffer == 0 && warnDiffer == 0 && state <= 1e-4 && inputs <= 1e-4 &&
                    seconds <= 1e-3;
  std::sort(late.begin(), late.end());
  printf("model  %-20s %2zu predictions (pipeline %zu) | filters max |diff| %.1e | inputs %.1e | seconds left %.1e s | "
         "warnings differ %zu | board has it %.2f s (median) / %.2f s (max) after the pipeline's known time | %s\n",
         name.c_str(), matched, nRef, state, inputs, seconds, warnDiffer, late.empty() ? 0 : late[late.size() / 2],
         late.empty() ? 0 : late.back(), pass ? "PASS" : "FAIL");
  return pass;
}

// The calibration line: parsed numbers match the laptop's JSON; a garbled line is refused.
static bool checkCalibration(const std::string &dir, const std::string &name) {
  std::ifstream f(dir + "/0_calibration_line.txt");
  std::string line;
  std::getline(f, line);
  features_v1::Calibration cal;
  const bool parsed = features_v1::parseCalibration(line.c_str(), line.size(), cal);
  const std::string json = dir + "/0_rest_cleaner.json";
  const std::vector<double> lines = jsonArray(json, "lines_hz"), noise = jsonArray(json, "noise_psd");
  double worst = 0;
  bool same = parsed && cal.nLines == (int)lines.size() && noise.size() == (size_t)features_v1::NHALF;
  for (int k = 0; same && k < cal.nLines; k++) worst = fmax(worst, fabs(cal.linesHz[k] - lines[k]) / lines[k]);  // float: relative
  for (size_t k = 0; same && k < noise.size(); k++) worst = fmax(worst, fabs(cal.noise[k] - noise[k]) / fmax(noise[k], 1e-30));
  same = same && fabs(cal.noiseMv - jsonNumber(json, "noise_mv")) < 1e-6 && worst < 1e-6;
  std::string bad = line;  // one digit changed: the CRC must refuse it
  const size_t at = bad.find_first_of("0123456789", 6);
  bad[at] = bad[at] == '9' ? '8' : bad[at] + 1;
  features_v1::Calibration untouched;
  const bool refused = !features_v1::parseCalibration(bad.c_str(), bad.size(), untouched);
  const bool pass = parsed && same && refused;
  printf("calib  %-20s %zu-byte line | %d lines, %zu noise bins, resting %.2f mV | max |diff| %.1e | garbled line refused: %s | %s\n",
         name.c_str(), line.size(), cal.nLines, noise.size(), cal.noiseMv, worst, refused ? "yes" : "NO", pass ? "PASS" : "FAIL");
  return pass;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: port_check REFERENCE_SET_DIR...\n");
    return 2;
  }
  bool ok = true;
  for (int k = 1; k < argc; k++) {
    std::string dir = argv[k];
    const std::string name = dir.substr(dir.find_last_of('/') + 1);
    if (std::ifstream(dir + "/angle_in.csv")) {
      ok &= checkLifts(dir, name, runCase(dir));
      continue;
    }
    ok &= checkCalibration(dir, name);
    const Run run = runFirmware(dir);
    {
      const Run slow = runFirmware(dir, 256);  // the board's bins budget: the backlog a slice per loop
      bool same = slow.out.size() == run.out.size() && slow.rows.size() == run.rows.size();
      for (size_t k = 0; same && k < run.out.size(); k++)
        same = slow.out[k].secondsLeft == run.out[k].secondsLeft && slow.out[k].warn2 == run.out[k].warn2 &&
               slow.out[k].warn1 == run.out[k].warn1 && slow.out[k].tKnown == run.out[k].tKnown;
      printf("budget %-20s bins work limited to 256 samples a call: %zu predictions, %s | %s\n", name.c_str(),
             slow.out.size(), same ? "identical to unlimited" : "DIFFERENT", same ? "PASS" : "FAIL");
      ok &= same;
    }
    const Run again = runFirmware(dir);  // the checks below read the stages' state from the last run
    (void)again;
    ok &= checkAngle(dir, name, run);
    ok &= checkLifts(dir, name, run);
    ok &= checkClean(dir, name, run);
    ok &= checkPasses(dir, name, run);
    ok &= checkFeatures(dir, name, run);
    ok &= checkModel(dir, name, run);
  }
  return ok ? 0 : 1;
}
