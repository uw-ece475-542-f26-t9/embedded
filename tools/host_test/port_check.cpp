// Checks the firmware's port of the model v1 pipeline against the pipeline itself, stage by stage,
// on recorded sets (the reference values from `python -m pipeline.export`, in the private data repo).
//
//   tools/host_test/port_check.sh [../fatigue-data/reference/model-v1]
//
// Each stage reads the INPUTS the pipeline decoded (0_imu.csv, 0_emg_raw.csv), runs the firmware's
// code, and compares with that stage's reference file. One line per stage and set: the worst
// difference and PASS / FAIL. Fix the first stage that fails before looking at later ones.
//
// Stages so far: angle, lifts. Plus synthetic lift cases (tools/host_test/cases, from the same export)
// for paths real sets hardly reach: a hold at the top, stalls, a recording ending mid-hold.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../../firmware/fatigue_sensor/forearm_angle.h"
#include "../../firmware/fatigue_sensor/lift_detector.h"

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
      t[cols[k]].push_back(cell.empty() ? NAN : strtod(cell.c_str(), nullptr));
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

static angle_v1::ForearmAngle angleStage;  // ~96 KB: static, as on the board
static lift_v1::LiftDetector liftStage;

// The firmware's stages run on one set's inputs, in order, as on the board.
struct Run {
  std::vector<angle_v1::AngleSample> angle;
  std::vector<bool> have;
  std::vector<lift_v1::Lift> lifts;
};

static Run runFirmware(const std::string &dir) {
  Table in = readCsv(dir + "/0_imu.csv");
  const size_t n = in["t_s"].size();
  Run r{std::vector<angle_v1::AngleSample>(n), std::vector<bool>(n, false), {}};
  angleStage.begin();
  liftStage.begin();
  auto onLift = [&](const lift_v1::Lift &lf) { r.lifts.push_back(lf); };
  for (size_t i = 0; i < n; i++) {
    const float a[3] = {(float)in["ax_g"][i], (float)in["ay_g"][i], (float)in["az_g"][i]};
    const float w[3] = {(float)in["gx_dps"][i], (float)in["gy_dps"][i], (float)in["gz_dps"][i]};
    angleStage.update(in["t_s"][i], a, w, [&](const angle_v1::AngleSample &s) {
      r.angle[s.index] = s;
      r.have[s.index] = true;
      liftStage.add(s, onLift);
    });
  }
  liftStage.flush(onLift);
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
  const bool sameHang = isnan(refKnown) ? !angleStage.hangKnown()
                                        : angleStage.hangKnown() && fabs(angleStage.hangKnownT() - refKnown) < 1e-6 &&
                                              angleStage.hangIndex() == (int32_t)refIndex;
  const double dirAgree = compared ? 1.0 - (double)dirMismatch / compared : 1.0;
  const bool pass = presence == 0 && sameHang && worstAngle <= 0.1 && dirAgree >= 0.999 && !angleStage.overflowed();
  printf("angle  %-20s %5zu samples | angle max |diff| %.4f deg | rate max |diff| %.3f deg/s | direction agree %.2f%% | "
         "hanging fixed at %.3f s (pipeline %.3f s, window from sample %d vs %.0f)%s%s | %s\n",
         name.c_str(), compared, worstAngle, worstRate, 100 * dirAgree, angleStage.hangKnownT(), refKnown,
         angleStage.hangIndex(), refIndex, presence ? " | samples known in one but not the other: " : "",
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
                    worstTremor <= 0.01 && !liftStage.overflowed();
  printf("lifts  %-20s %2zu lifts (pipeline %zu) | same start/end %zu/%zu | top final max |diff| %.1e s | top %.4f deg | "
         "peak speed %.4f deg/s | tremor %.3f%% | %s\n",
         name.c_str(), nGot, nRef, sameSpan, nRef, worstKnown, worstTop, worstPeak, 100 * worstTremor, pass ? "PASS" : "FAIL");
  return pass;
}

// A synthetic case: an angle stream straight into the lift detector.
static Run runCase(const std::string &dir) {
  Table in = readCsv(dir + "/angle_in.csv");
  Run r;
  liftStage.begin();
  auto onLift = [&](const lift_v1::Lift &lf) { r.lifts.push_back(lf); };
  for (size_t i = 0; i < in["t_s"].size(); i++) {
    const angle_v1::AngleSample s{(uint32_t)i, in["t_s"][i], (float)in["angle_deg"][i], (float)in["rate_dps"][i],
                                  (int8_t)in["direction"][i], 0.0f};
    liftStage.add(s, onLift);
  }
  liftStage.flush(onLift);
  return r;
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
    const Run run = runFirmware(dir);
    ok &= checkAngle(dir, name, run);
    ok &= checkLifts(dir, name, run);
  }
  return ok ? 0 : 1;
}
