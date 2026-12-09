"""Step 12.1: export model v1 for the ESP32 port.

    python -m pipeline.export ../fatigue-data/recordings \
        --header ../embedded/firmware/fatigue_sensor/model_v1_data.h \
        --ref ../fatigue-data/reference/model-v1

Model v1 = core-v1 (#1 middle pitch, #8 loudness, #13a middle-pitch slope, #15 speed loss, #17 top-angle
change, #22 tremor), Kalman filters, straight line (ridge), warning policy. Trained on every labelled
set in the folder (the leave-one-person-out runs only scored it; this is the fit the device carries).

Two outputs:
1. --header: a C header with every number the firmware needs, generated, never copied by hand: the
   front-end knobs (cleaning, angle, bins, features) straight from config.toml, the band-pass taps,
   the fitted Kalman q and r, the fill values, standardisation and line weights, and the warning
   thresholds. ~50 trained numbers; nothing in it is a recording (fine for the public firmware repo).
2. --ref: reference values from real sets, one file per stage, which the firmware must reproduce on
   the same .bin: cleaned EMG -> forearm angle -> lifts -> angle-bin passes -> the set's baseline per
   bin -> per-lift features -> Kalman levels and slopes -> model inputs -> seconds left -> warnings.
   A mismatch shows which stage differs. Derived from recordings: it goes in the PRIVATE data repo.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .angle import forearm_angle
from .clean import bandpass_taps, calibration, calibration_line, clean_emg
from .config import load_config
from .evaluate import load_sets
from .features import cleaner_for, find_lifts, reference
from .bins import find_passes
from .load import load_session
from .model import CORE_V1, FEATURE_COLUMNS, FILTER_OF, FatigueModel, config_key, model_rows
from .report import provenance
from .warn import Warned

FRONT_END = ("clean", "angle", "bins", "features")   # config sections the firmware runs


def train(folder: Path, cfg: dict) -> tuple[Warned, list]:
    sets = load_sets(folder)
    model = Warned(lambda: FatigueModel(cfg, CORE_V1, "ridge"), cfg)
    model.fit(sets)
    return model, sets


# ------------------------------------------------------------------ the C header


def _f(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "NAN" if x is None or np.isnan(x) else ("INFINITY" if x > 0 else "-INFINITY")
    return f"{float(x):.9g}f" if "e" in f"{float(x):.9g}" or "." in f"{float(x):.9g}" else f"{float(x):.9g}.0f"


def _arr(xs) -> str:
    return "{" + ", ".join(_f(x) for x in xs) + "}"


def _knobs(cfg: dict) -> list[str]:
    """Every scalar / numeric list in the front-end config sections, as constexpr."""
    out = []
    for sec in FRONT_END:
        out.append(f"// [{sec}]")
        for k, v in cfg[sec].items():
            name = f"{sec}_{k}".upper()
            if isinstance(v, bool):
                out.append(f"constexpr bool {name} = {'true' if v else 'false'};")
            elif isinstance(v, int):
                out.append(f"constexpr int {name} = {v};")
            elif isinstance(v, float):
                out.append(f"constexpr float {name} = {_f(v)};")
            elif isinstance(v, str):
                out.append(f'constexpr const char *{name} = "{v}";')
            elif isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
                out.append(f"constexpr float {name}[{len(v)}] = {_arr(v)};")
    return out


def imu_windows(sets: list, cfg: dict) -> dict:
    """Windows the pipeline sizes in IMU samples from each recording's MEDIAN IMU spacing, which the
    board can't know in advance. The board stamps IMU readings in 8 ms steps, so the median is the
    same in every recording (~24 ms, not 20, on 2026-11-20). Measured on the training sets and fixed
    in the header; refuses if any window differs between sets. Also the tremor band-pass, designed
    (as find_lifts does) for 1 / that spacing: 41.7/s, though the IMU runs at ~50/s, so the "7-14 Hz"
    band really passes ~8.4-16.8 Hz. Copied as is: changing it changes v1's tremor feature."""
    from scipy import signal
    f, a = cfg["features"], cfg["angle"]
    from collections import Counter
    per, per_set = {}, {}
    dts = []
    for s in sets:
        dt = float(np.median(np.diff(load_session(s.path, cfg).imu_t)))
        dts.append(dt)
        for name, secs in (("ANGLE_HANG_N", a["hang_s"]), ("LIFT_MERGE_N", f["lift_merge_gap_s"]),
                           ("LIFT_TOP_WAIT_N", f["top_wait_s"])):
            v = max(1, int(round(secs / dt))) if name == "ANGLE_HANG_N" else int(round(secs / dt))
            per.setdefault(name, Counter())[v] += 1
            per_set.setdefault(name, {})[s.name] = v
    # Each window: the value most sets give. A set that disagrees is named (2026-12-09: the two redo sets with the
    # most ADC overflows measured a low EMG rate, which stretches their IMU times by ~2%).
    for name, counts in per.items():
        if len(counts) > 1:
            mode = max(counts, key=counts.get)
            odd = [s for s, v in per_set[name].items() if v != mode]
            print(f"note: {name} differs between training sets {dict(counts)}; using {mode}; the others: {odd}")
    dt = float(np.median(dts))
    lo, hi = f["tremor_band_hz"]
    fs = 1 / dt
    sos = signal.butter(2, [lo, min(hi, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    return {**{k: max(v, key=v.get) for k, v in per.items()}, "dt": dt, "sos": sos}


def emg_rate(sets: list, cfg: dict) -> dict:
    """The EMG rate the pipeline cleans with: each recording's MEASURED rate (the board's ADC runs
    ~0.16% fast: ~2003.2/s on 2026-11-20, not 2000), which sets the band-pass and jolt filter design
    and the jolt windows. The board can't measure it per recording, so the median over the training
    sets is fixed in the header; windows: the value most sets give."""
    from scipy import signal
    c = cfg["clean"]
    from collections import Counter
    rates = [load_session(s.path, cfg).emg_hz for s in sets]
    wins = [(max(1, int(0.1 * fs)), int(c["jolt_pad_s"] * fs), int(cfg["bins"]["merge_gap_s"] * fs)) for fs in rates]
    steps = [int(round(float(np.median(np.diff(load_session(s.path, cfg).imu_t))) * r)) for s, r in zip(sets, rates)]
    # The value most sets give; sets that disagree are named (2026-12-09: ADC overflows made two redo sets measure
    # a low EMG rate, 1953-1973/s instead of ~2003).
    def mode(name, vals):
        cnt = Counter(vals)
        m = max(cnt, key=cnt.get)
        if len(cnt) > 1:
            print(f"note: {name} differs between training sets {dict(cnt)}; using {m}; the others: "
                  f"{[s.name for s, v in zip(sets, vals) if v != m]}")
        return m
    rms_n, pad_n, merge_n = mode("jolt / merge windows", wins)
    step_n = mode("median IMU step (EMG samples)", steps)
    fs = float(np.median(rates))
    return {"fs": fs, "min": min(rates), "max": max(rates), "rms_n": rms_n, "pad_n": pad_n, "merge_n": merge_n,
            "imu_step_n": step_n,
            "jolt_sos": signal.butter(2, c["jolt_hz"], fs=fs, output="sos")}


def header(model: Warned, sets: list, cfg: dict, name: str = "v1") -> str:
    m: FatigueModel = model.model
    t, reg, pol = m.table, m.reg, model.policy
    win = imu_windows(sets, cfg)
    emg = emg_rate(sets, cfg)
    fs = emg["fs"]
    taps = bandpass_taps(fs, cfg)
    specs = {sp.feature: sp for sp in t.specs}
    names = list(specs)
    rows = []
    for f, col in zip(m.features, t.columns):   # where each model input comes from
        if f in FILTER_OF:
            src = FILTER_OF[f]
            rows.append(f'  {{"#{f}", "{col}", {names.index(src)}, {1 if col.endswith("_slope") else 0}}},')
        else:
            rows.append(f'  {{"#{f}", "{col}", -1, 0}},   // raw per-lift value, no filter')
    used = ", ".join(sorted({s.name for s in sets}))
    lines = [
        "// GENERATED by `python -m pipeline.export` -- do not edit; re-export instead.",
        "//",
        f"// Model {name} for the fatigue wearable: core-v1 features -> Kalman filters -> straight line ->",
        "// seconds until the stop point -> 2-rep / 1-rep warnings. Every number here comes from the",
        "// Python pipeline (config.toml and the fit), so the firmware can't drift from it.",
        f"// {provenance(cfg)}",
        f"// Exported {dt.datetime.now():%Y-%m-%d %H:%M}. Trained on {len(sets)} labelled sets: {used}.",
        "// Check the port against the reference values (fatigue-data/reference/model-v1).",
        "",
        "#pragma once",
        "#include <math.h>",
        "",
        "namespace model_v1 {",
        "",
        "// ---- front end: config.toml, as run by the pipeline",
        f"constexpr float EMG_HZ = {_f(cfg['input']['emg_hz'])};   // nominal",
        f"// The EMG rate the pipeline cleans with, measured on the training sets ({emg['min']:.3f}-{emg['max']:.3f}/s:",
        "// the board's ADC runs ~0.16% fast). The filters below are designed for it, and times are",
        "// EMG sample index / EMG_FS.",
        f"constexpr double EMG_FS = {emg['fs']:.6f};",
        "// Windows in IMU samples, sized (as the pipeline does) from the median IMU spacing, measured",
        f"// on the training sets: {win['dt'] * 1000:.3f} ms (the board's 8 ms IMU stamps; not 20).",
        f"constexpr int ANGLE_HANG_N = {win['ANGLE_HANG_N']};      // the \"stillest hang_s\" window",
        f"constexpr int LIFT_MERGE_N = {win['LIFT_MERGE_N']};      // a stall this short mid-lift doesn't split it",
        f"constexpr int LIFT_TOP_WAIT_N = {win['LIFT_TOP_WAIT_N']};   // the top is final when lowering starts, or this long after the rise",
        "constexpr int LIFT_RISE_BACK_N = 5;    // the rise is measured from the lowest angle in this many samples before the start",
        "// Tremor band-pass (2nd-order Butterworth, scipy butter(..., output='sos')), run on each gyro axis from",
        f"// the first IMU sample. Designed for 1 / {win['dt'] * 1000:.3f} ms = {1 / win['dt']:.2f}/s, as the pipeline does:",
        "// the IMU really runs at ~50/s, so the nominal 7-14 Hz band passes ~8.4-16.8 Hz. Kept for v1.",
        f"constexpr int TREMOR_SECTIONS = {len(win['sos'])};",
        "constexpr float TREMOR_SOS[TREMOR_SECTIONS][6] = {" + ", ".join(_arr(r) for r in win["sos"]) + "};",
        *_knobs(cfg),
        "",
        "// ---- EMG cleaning (pipeline/clean.py clean_emg)",
        "constexpr float CLIP_LOW_MV = 1.0f, CLIP_HIGH_MV = 3099.0f;   // a reading at or past these is clipped",
        f"constexpr int JOLT_RMS_N = {emg['rms_n']};   // jolt loudness window (0.1 s), centred",
        f"constexpr int JOLT_PAD_N = {emg['pad_n']};   // also skip this many samples either side of a jolt",
        f"// Jolt low-pass: 2nd-order Butterworth at CLEAN_JOLT_HZ, on the centred EMG.",
        f"constexpr int JOLT_SECTIONS = {len(emg['jolt_sos'])};",
        "constexpr float JOLT_SOS[JOLT_SECTIONS][6] = {" + ", ".join(_arr(r) for r in emg["jolt_sos"]) + "};",
        "// ---- per-lift features (pipeline/features.py lift_features, model.py model_rows)",
        f"constexpr float DEAD_EMG_RATIO = {_f(cfg['lab']['pull_min_ratio'])};   // a lift under this x the resting noise: EMG dead from there on",
        "// ---- angle bins (pipeline/bins.py find_passes)",
        f"constexpr int BINS_MERGE_N = {emg['merge_n']};   // EMG samples: a stall this short inside a bin doesn't split a pass",
        f"constexpr int IMU_STEP_N = {emg['imu_step_n']};   // median IMU spacing in EMG samples (added to a pass's known time)",
        f"// Linear-phase band-pass ({len(taps)} taps, Kaiser) at EMG_FS: delay (taps-1)/2 samples. scipy.signal.firwin.",
        f"constexpr int FIR_N = {len(taps)};",
        f"constexpr float FIR[FIR_N] = {_arr(taps)};",
        "",
        "// ---- Kalman filters (q and r fitted by maximum likelihood on the training sets)",
        "struct KalmanSpec {",
        "  const char *feature;  // per-lift feature column it filters",
        "  bool trend;           // true: level + slope per second; false: level only",
        "  float q, r;           // process noise per second, measurement variance",
        "  bool has_level0;      // false: start from the first measurement",
        "  float level0, level_sd0, slope_sd0;",
        "};",
        f"constexpr int N_FILTERS = {len(names)};",
        "constexpr KalmanSpec KALMAN[N_FILTERS] = {",
        *[f'  {{"{sp.feature}", {"true" if sp.model == "trend" else "false"}, {_f(sp.q)}, {_f(sp.r)}, '
          f'{"true" if sp.level0 is not None else "false"}, {_f(sp.level0 if sp.level0 is not None else 0.0)}, '
          f'{_f(sp.level_sd0)}, {_f(sp.slope_sd0)}}},' for sp in specs.values()],
        "};",
        "",
        "// ---- model inputs, in order",
        "struct Input {",
        "  const char *id, *column;",
        "  int filter;   // index into KALMAN, or -1 for a raw per-lift value",
        "  int slope;    // 1: the filter's slope, 0: its level",
        "};",
        f"constexpr int N_IN = {len(t.columns)};",
        "constexpr Input INPUTS[N_IN] = {",
        *rows,
        "};",
        "// A missing input (too few angle bins, a jolt) is replaced by its training mean.",
        f"constexpr float FILL[N_IN] = {_arr(t.fill)};",
        "// Straight line on standardised inputs: seconds = sum(W[i] * (x[i] - MU[i]) / SD[i]) + B",
        f"constexpr float MU[N_IN] = {_arr(reg.mu)};",
        f"constexpr float SD[N_IN] = {_arr(reg.sd)};",
        f"constexpr float W[N_IN] = {_arr(reg.coef[:-1])};",
        f"constexpr float B = {_f(reg.coef[-1])};",
        f"constexpr float MAX_SECONDS = {_f(cfg['model']['max_seconds'])};   // predictions clipped to 0..this",
        "",
        "// ---- warnings: fire when the prediction is <= the threshold for PERSIST lifts in a row, then stay on",
        "// [0] = the 2-rep warning, [1] = the 1-rep warning. Tuned out-of-person on the training people.",
        f"constexpr float WARN_THRESHOLD_S[2] = {_arr(pol.threshold_s)};",
        f"constexpr int WARN_PERSIST[2] = {{{pol.persistence[0]}, {pol.persistence[1]}}};",
        "",
        "inline float seconds_left(const float x[N_IN]) {",
        "  float s = B;",
        "  for (int i = 0; i < N_IN; i++) s += W[i] * ((isnan(x[i]) ? FILL[i] : x[i]) - MU[i]) / SD[i];",
        "  return fminf(fmaxf(s, 0.0f), MAX_SECONDS);",
        "}",
        "",
        "}  // namespace model_v1",
        "",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------ reference values


def warn_states(pred: np.ndarray, pol) -> np.ndarray:
    """Per row, whether each warning is on (same rule as Policy.fire_times)."""
    out = np.zeros((len(pred), 2), bool)
    for j, (th, n) in enumerate(zip(pol.threshold_s, pol.persistence)):
        run, on = 0, False
        for i, p in enumerate(pred):
            run = run + 1 if p <= th + 1e-9 else 0
            on = on or run >= n
            out[i, j] = on
    return out


def ref_set(s, model: Warned, cfg: dict, out: Path) -> dict:
    """Every stage's values for one set, as CSV (one file per stage)."""
    out.mkdir(parents=True, exist_ok=True)
    m: FatigueModel = model.model
    ses = load_session(s.path, cfg)
    # Inputs exactly as the pipeline decoded them (times on the EMG clock), so the port is checked
    # on the algorithm, not on the file parser (the board has its own).
    pd.DataFrame({"t_s": ses.imu_t, "emg_index": np.round(ses.imu_t * ses.emg_hz).astype(np.int64), "ax_g": ses.accel[:, 0], "ay_g": ses.accel[:, 1], "az_g": ses.accel[:, 2],
                  "gx_dps": ses.gyro[:, 0], "gy_dps": ses.gyro[:, 1], "gz_dps": ses.gyro[:, 2]}).to_csv(
        out / "0_imu.csv", index=False, float_format="%.9g")
    pd.DataFrame({"emg_mv": ses.emg}).to_csv(out / "0_emg_raw.csv", index=False, float_format="%.9g")
    cl, track = clean_emg(ses, cfg), forearm_angle(ses, cfg)
    cleaner = cleaner_for(s.path, s.participant, cfg)
    t_emg = np.arange(len(cl.emg)) / cl.fs
    pd.DataFrame({"t_s": t_emg, "emg_mv": cl.emg, "skip": cl.skip.astype(int)}).to_csv(
        out / "1_emg_clean.csv", index=False, float_format="%.9g")
    pd.DataFrame({"t_s": track.t, "angle_deg": track.angle_deg, "rate_dps": track.rate_dps,
                  "direction": track.direction}).to_csv(out / "2_angle.csv", index=False, float_format="%.9g")
    known = np.flatnonzero(~np.isnan(track.angle_deg))
    (out / "2_angle_info.json").write_text(json.dumps({
        "hang_index": int(known[0]) if len(known) else None,     # first sample with an angle (the stillest window)
        "hang_known_s": None if np.isnan(track.hang_known_s) else float(track.hang_known_s),
        "emg_hz": float(ses.emg_hz)}, indent=1))   # this recording's measured rate: times = EMG index / it
    lifts = find_lifts(track, ses.gyro, cfg)
    pd.DataFrame([asdict(lf) for lf in lifts]).to_csv(out / "3_lifts.csv", index=False, float_format="%.9g")
    passes = find_passes(cl, track, cfg)
    pd.DataFrame([{k: v for k, v in asdict(p).items() if k != "weights"} for p in passes]).to_csv(
        out / "4_passes.csv", index=False, float_format="%.9g")
    ref = reference(ses, cfg, cleaner)
    rows = [{"bin_deg": b, "freq_hz": f, "power": v} for b, spec in ref.spectra.items()
            for f, v in zip(ref.freqs, spec)]
    pd.DataFrame(rows).to_csv(out / "5_baseline_bins.csv", index=False, float_format="%.6g")
    model_rows(s, cfg).to_csv(out / "6_features.csv", index=False, float_format="%.9g")

    r = m.table.filtered(s)
    for c in m.table.columns:
        if c not in r:
            r[c] = np.nan
    x = r[m.table.columns].to_numpy(float)
    xf = m.table.complete(x)
    z = (xf - m.reg.mu) / m.reg.sd
    raw = m.reg.predict(xf)
    pred = np.clip(raw, 0, cfg["model"]["max_seconds"])
    keep = ["t_start", "t_end", "t_known"] + [c for c in r.columns if any(
        c.startswith(f"{sp.feature}_") and c.split(f"{sp.feature}_")[1] in ("level", "slope", "level_sd", "slope_sd", "innov")
        for sp in m.table.specs)]
    mod = r[keep].copy()
    for i, f in enumerate(m.features):
        mod[f"x{i}_#{f}"], mod[f"z{i}"] = x[:, i], z[:, i]
    mod["seconds_raw"], mod["seconds_left"] = raw, pred
    w = warn_states(pred, model.policy)
    mod["warn_2rep"], mod["warn_1rep"] = w[:, 0].astype(int), w[:, 1].astype(int)
    if s.stop_s is not None:
        mod["true_seconds_left"] = np.maximum(s.stop_s - r.t_known.to_numpy(), 0.0)
    mod.to_csv(out / "7_model.csv", index=False, float_format="%.9g")
    fired = model.policy.fire_times(r.t_known.to_numpy(), pred)
    info = {"set": s.name, "lifts": len(lifts), "passes": len(passes), "model_rows": len(mod),
            "warn_2rep_s": fired[0], "warn_1rep_s": fired[1],
            "labels": {"set_start_s": s.set_start_s, "stop_point_s": s.stop_s, "failure_s": s.failure_s}}
    (out / "8_warnings.json").write_text(json.dumps(info, indent=1))
    rest = s.path.with_name(f"{s.participant}_rest.bin")
    if rest.exists():   # the board's rest calibration, exactly as the lab kit computes and sends it
        cal = calibration(load_session(rest, cfg), cfg)
        (out / "0_rest_cleaner.json").write_text(json.dumps({"from": rest.name, **cal}, indent=1))
        (out / "0_calibration_line.txt").write_text(calibration_line(cal))
    return info


STAGES = """# Model v1 reference values

GENERATED by `python -m pipeline.export`. For each set below, the firmware fed the same `.bin` must
reproduce each stage (float32 vs the pipeline's float64: compare with a tolerance, stage by stage,
and fix the first stage that differs before looking at later ones):

| file | stage | per |
|---|---|---|
| `0_imu.csv`, `0_emg_raw.csv` | the INPUTS, as the pipeline decoded the `.bin`: IMU (s on the EMG clock, g, deg/s) and raw EMG (mV, one row per sample at EMG_HZ) | sample |
| `0_rest_cleaner.json`, `0_calibration_line.txt` | the rest calibration (lines to redraw, noise spectrum, resting noise), from the person's rest recording: computed on the laptop by the lab kit and sent to the board as that one line | person |
| `1_emg_clean.csv` | band-passed EMG (mV) on the recording's clock, and skipped samples (jolts) | EMG sample |
| `2_angle.csv`, `2_angle_info.json` | forearm angle from hanging (empty = not known), its rate, lifting/lowering; where hanging was found and when it was fixed | IMU sample |
| `3_lifts.csv` | lifts: start/end, top angle, peak speed, tremor | lift |
| `4_passes.csv` | passes through each 15 deg angle bin | pass |
| `5_baseline_bins.csv` | the set's baseline spectrum per bin (first lifts) | bin x frequency |
| `6_features.csv` | per-lift features, relative to the baseline; EMG columns NaN from the first lift under 3x the resting noise (dead EMG) | lift |
| `7_model.csv` | Kalman levels/slopes, model inputs x (NaN = missing -> FILL), z, seconds left, warnings | lift after the baseline |
| `8_warnings.json` | warning times and the video labels | set |

Inputs are the recordings in `../../recordings/` (named in `manifest.json`). The trained numbers are in
the firmware's `model_v1_data.h`, exported in the same run.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--header", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--sets", nargs="+", help="reference sets (default: every labelled set: the rarer paths, e.g. a stall\n"
                    "merged into one lift or a top decided by the wait, only happen in some)")
    ap.add_argument("--cases", help="also write the synthetic lift cases here (e.g. ../embedded/tools/host_test/cases)")
    ap.add_argument("--config")
    ap.add_argument("--name", default="v1", help="the model's name in the header (it keeps namespace model_v1: a drop-in)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    folder, ref = Path(args.folder), Path(args.ref)
    model, sets = train(folder, cfg)
    Path(args.header).write_text(header(model, sets, cfg, args.name))
    print(f"wrote {args.header}")
    if args.cases:
        for line in lift_cases(cfg, Path(args.cases), imu_windows(sets, cfg)["dt"]):
            print(f"wrote case {line}")
    by_name = {s.name: s for s in sets}
    infos = {}
    for name in args.sets or sorted(by_name):
        infos[name] = ref_set(by_name[name], model, cfg, ref / name)
        print(f"wrote {ref / name}: {infos[name]['lifts']} lifts, {infos[name]['model_rows']} model rows")
    ref.mkdir(parents=True, exist_ok=True)
    (ref / "README.md").write_text(STAGES)
    rel = lambda p: str(Path("../../recordings") / p)  # noqa: E731
    (ref / "manifest.json").write_text(json.dumps({
        "provenance": provenance(cfg), "feature_config": config_key(cfg), "model": "core-v1 ridge + tuned warnings",
        "features": {f"#{f}": FEATURE_COLUMNS[f] for f in CORE_V1},
        "trained_on": sorted(s.name for s in sets),
        "warning_policy": {"threshold_s": list(model.policy.threshold_s), "persistence": list(model.policy.persistence)},
        "sets": {n: {"inputs": [rel(f"{n}.bin"), rel(f"{n[:3]}_rest.bin")], **infos[n]} for n in infos},
    }, indent=1))
    print(f"wrote {ref / 'manifest.json'}")



# ------------------------------------------------------------------ synthetic cases for rare paths


def lift_cases(cfg: dict, out: Path, dt: float) -> list[str]:
    """Angle streams built by hand, through the pipeline's own find_lifts, for the paths real sets
    hardly reach (2026-11-20: only 1 of 231 lifts had its top decided by the wait): a hold at the
    top, a short stall merged into one lift, a long stall making two, a recording that ends mid-hold,
    and a move too small to count. Synthetic, so they can live in the public firmware repo."""
    from .angle import AngleTrack

    def segs(*parts):   # (seconds, end angle) pieces, linear in between, starting at 0 deg
        ang, a = [0.0], 0.0
        for secs, to in parts:
            n = max(1, int(round(secs / dt)))
            ang += list(np.linspace(a, to, n + 1)[1:])
            a = to
        return np.array(ang)

    cases = {
        "hold_at_top": segs((1.0, 0), (1.0, 120), (3.0, 124), (1.0, 0), (1.0, 0)),
        "short_stall_merges": segs((1.0, 0), (0.5, 60), (0.2, 60), (0.6, 125), (1.0, 0), (1.0, 0)),
        "long_stall_two_lifts": segs((1.0, 0), (0.5, 60), (0.6, 60), (0.6, 125), (1.0, 0), (1.0, 0)),
        "ends_mid_hold": segs((1.0, 0), (1.0, 120), (0.8, 122)),
        "too_small": segs((1.0, 0), (0.5, 30), (0.5, 0), (1.0, 0)),
    }
    names = []
    for name, ang in cases.items():
        t = np.arange(len(ang)) * dt
        rate = np.r_[0.0, np.diff(ang) / dt]
        c = cfg["angle"]["move_dps"]
        d = np.where(rate > c, 1, np.where(rate < -c, -1, 0))
        tr = AngleTrack(t=t, angle_deg=ang, rate_dps=rate, direction=d, hang_known_s=0.0, forearm_axis=None)
        lifts = find_lifts(tr, np.zeros((len(t), 3)), cfg)
        case = out / name
        case.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"t_s": t, "angle_deg": ang, "rate_dps": rate, "direction": d}).to_csv(
            case / "angle_in.csv", index=False, float_format="%.9g")
        pd.DataFrame([asdict(lf) for lf in lifts], columns=["i0", "i1", "t_start", "t_end", "t_top_known", "top_deg",
                                                            "peak_dps", "tremor_dps"] if not lifts else None).to_csv(
            case / "3_lifts.csv", index=False, float_format="%.9g")
        names.append(f"{name}: {len(lifts)} lift(s)")
    return names


if __name__ == "__main__":
    main()
