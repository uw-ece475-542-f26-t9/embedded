// Checks the firmware's port of the model v1 pipeline against the pipeline itself, stage by stage,
// on recorded sets (the reference values from `python -m pipeline.export`, in the private data repo).
//
//   tools/host_test/port_check.sh [../fatigue-data/reference/model-v1]
//
// Each stage reads the INPUTS the pipeline decoded (0_imu.csv, 0_emg_raw.csv), runs the firmware's
// code, and compares with that stage's reference file. One line per stage and set: the worst
// difference and PASS / FAIL. Fix the first stage that fails before looking at later ones.
//
// Stages so far: angle.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../../firmware/fatigue_sensor/forearm_angle.h"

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

static angle_v1::ForearmAngle angleStage;  // 72 KB: static, as on the board

// ---- stage 1: forearm angle
static bool checkAngle(const std::string &dir, const std::string &name) {
  Table in = readCsv(dir + "/0_imu.csv"), ref = readCsv(dir + "/2_angle.csv");
  const size_t n = in["t_s"].size();
  std::vector<angle_v1::AngleSample> got(n);
  std::vector<bool> have(n, false);
  angleStage.begin();
  for (size_t i = 0; i < n; i++) {
    const float a[3] = {(float)in["ax_g"][i], (float)in["ay_g"][i], (float)in["az_g"][i]};
    const float w[3] = {(float)in["gx_dps"][i], (float)in["gy_dps"][i], (float)in["gz_dps"][i]};
    angleStage.update(in["t_s"][i], a, w, [&](const angle_v1::AngleSample &s) {
      got[s.index] = s;
      have[s.index] = true;
    });
  }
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
  printf("angle  %-9s %5zu samples | angle max |diff| %.4f deg | rate max |diff| %.3f deg/s | direction agree %.2f%% | "
         "hanging fixed at %.3f s (pipeline %.3f s, window from sample %d vs %.0f)%s%s | %s\n",
         name.c_str(), compared, worstAngle, worstRate, 100 * dirAgree, angleStage.hangKnownT(), refKnown,
         angleStage.hangIndex(), refIndex, presence ? " | samples known in one but not the other: " : "",
         presence ? std::to_string(presence).c_str() : "", pass ? "PASS" : "FAIL");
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
    ok &= checkAngle(dir, name);
  }
  return ok ? 0 : 1;
}
