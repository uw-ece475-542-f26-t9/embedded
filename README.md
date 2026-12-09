# Team 9 Embedded Code

Authors: Milo Ridenour, Bernardo Lin, Adi Bhagwani, James Lee
ECE 475/542 Team 9

Embedded code for the esp-32.

| Folder | What it is |
|---|---|
| `firmware/fatigue_sensor/` | The wearable's firmware: MyoWare 2.0 EMG, MPU-6050 IMU with rep counter, DRV2605L haptic, the on-device fatigue model (model v1), BLE to the app, and a USB capture mode for the lab kit |
| `tools/` | Python: record capture sessions, simulate recordings; `host_test/port_check` checks the firmware's model against the pipeline |
| `firmware/tests/` | Hardware check and bring-up sketches (`hardware_check`, `haptic_test`, `imu_test`, `myoware_test`) |
| `pipeline/` | The Python signal-processing and ML pipeline (copy of the pipeline repo): lab kit, analysis, model v1, its export |
| `emg-sensor-testing/` | The EMG sensor tests (October): data, analysis and reports |

## Firmware

Open `firmware/fatigue_sensor/fatigue_sensor.ino` in the Arduino IDE with the
**esp32 by Espressif** core (3.x) and the **Adafruit MPU6050** and
**Adafruit DRV2605 Library** libraries. Select **XIAO_ESP32S3** and flash.

- **EMG** is sampled by the ADC in continuous (DMA) mode at 8 kHz and
  decimated to 2 kHz with a 31-tap FIR low-pass (`emg_adc.h`). Sampling in
  the background means IMU reads and BLE calls can't delay samples. The old
  polled `analogReadMilliVolts` stalled ~2 ms on each IMU read, which put a
  50 Hz artifact in the spectrum.
- **Reps** are counted from the IMU (`rep_counter.h`). The counter also
  records when each turning point happened, so an analysis can split
  recordings into reps.
- **Fatigue model** (model v1) runs on every lift; see below. Build with PSRAM = OPI PSRAM.
- **BLE** EMG packets are unchanged. The IMU packet grew from 16 to 19 bytes with the model's forearm
  angle from hanging (bytes 16-17, 0.1 deg, `0x8000` until it has found the arm hanging) and which way
  it's moving (byte 18: +1 lifting, -1 lowering), for the app's live arm. The rep packet grew from 8
  to 12 bytes with the model's output (below). Apps that read only the old lengths still work. See
  `mobile-app/lib/wearable/protocol.dart`.
- **Idle until the app starts an exercise.** The board boots idle: ADC stopped, IMU asleep, no model
  or streaming, CPU at 80 MHz, with BLE still advertising and connectable. The app's **Start** writes
  `1` to the control characteristic (`6ea4a8f9-f607-48e5-9fee-31dd5c8f10e9`): the sensors wake and a
  new set starts for the model. **End set** writes `0`: the set ends and the board idles. It also
  idles after 5 minutes without a lift. The characteristic reads / notifies the state (1 exercising,
  0 idle). Capture mode never idles (the lab kit needs the sensors on).
- **Lift characteristic** (`d1cb6c95-991f-4973-8bdf-d257c69b0c1c`, notify): model v1's measurements
  of each lift for the app (top angle, peak speed, EMG RMS, and vs the first 3 lifts: EMG middle
  frequency, loudness, speed loss, top-angle change, tremor; EMG usable / dead). Layout in the
  comment above `sendLift()`.
- **Battery and power off** (`battery.h`). A1 reads the battery through the 100k / 100k divider every
  5 s while the board idles. During a set the EMG's DMA holds the ADC, so there are no readings then;
  capture mode reads once, at boot. After 3 readings in a row under 3.3 V, the board turns its own power
  off: D3 drives the Pololu switch's OFF input, and the switch's button turns it back on. It never does
  this with a computer on USB.
- **Battery characteristic** (`45355fed-a1e1-4bd6-b0ea-e630d8626fb2`, read / notify, 8 bytes,
  little-endian). Sent after each reading: u32 time of the reading (ms since boot), u16 battery mV
  (smoothed, 0 before the first reading), u8 charge estimate 0-100 % (`0xFF` unknown; 0 % is the 3.3 V
  cut-off), u8 flags (bit 0 low: 10 % or under; bit 1 a computer is on USB, so the level is the
  charger's; bit 2 turning off now: the last packet). The % comes from a typical LiPo voltage curve, so
  it's approximate, most of all in the flat middle, where 3.75-3.91 V covers 25-65 %.
  `tools/host_test/battery_check.cpp` checks the curve and the power-off rule.
- **Serial monitor** (115200): a status line every second while exercising (every 10 s while idle),
  a line per lift, and commands (then Enter): `i` model, sensor and battery info, `h` play the three
  haptic cues, `n` start exercising (a new set), `e` end the set and idle, `off` turn the power off in
  10 s (unplug USB in that time to see it go off: tests the D3 → OFF wire).

## On-device fatigue model (model v1)

Per lift, the ESP32 predicts the **seconds until form breaks down** (the stop point) and raises a
**2-rep** and a **1-rep warning**. The haptic (`warning_cues.h`) gives a different buzz for each step:
**2 reps left** (the 2-rep warning: two short buzzes), **1 rep left** (the 1-rep warning: one long
buzz) and **stop** (the lift after the 1-rep warning, the last rep done: three firm buzzes), once each
per set, silent in capture mode. `tools/host_test/warning_cues_check.cpp` checks which lift each cue
plays on. It is the Python pipeline
(`pipeline/`, tag `model-v1`) ported stage by stage, each stage checked on the recorded sets:

| Stage | File | What it does |
|---|---|---|
| Angle | `forearm_angle.h` | forearm angle from hanging (98% gyro / 2% accelerometer), lifting / lowering |
| Lifts | `lift_detector.h` | each lift: start, end, top angle, peak speed, tremor |
| EMG cleaning | `emg_cleaner.h` | centred, 401-tap 20-450 Hz band-pass, gaps / jolts skipped |
| Angle bins | `angle_bins.h` | the cleaned EMG cut into passes through 15° angle bins |
| Features | `lift_features.h` | per lift vs the set's first 3: EMG middle frequency and loudness, speed loss, top-angle change, tremor; dead EMG blanked |
| Prediction | `predictor.h` | Kalman filters → straight line → seconds left → warnings |
| All of it | `fatigue_pipeline.h` | wires the stages; `model_v1_data.h` holds every number (generated by `python -m pipeline.export`) |

- **Build with PSRAM:** the pipeline is ~300 KB and lives in PSRAM. Board option **PSRAM = OPI PSRAM**
  (`--fqbn esp32:esp32:XIAO_ESP32S3:PSRAM=opi`); without it the model doesn't run (`i` says so).
- **Calibration:** the lab kit computes the person's rest calibration (hum / interference lines, noise
  spectrum, resting noise) from the rest recording and sends it as one `CAL1 ...` line. The board keeps
  it in flash across reboots; `i` shows it.
- **Sets:** the lab kit sends `SET` / `END` around each set (capture mode). In normal use the app's
  Start / End set (or `n` / `e`) start and end each set.
- **Output:** serial log per lift; BLE rep packet bytes 4-11: u16 lifts this set, u16 last top angle
  × 10, u16 seconds left × 10 (`0xFFFF` before the first prediction), u8 reserved (`0xFF`), u8 flags
  (bit 0 2-rep warning, bit 1 1-rep warning, bit 2 calibrated, bit 3 stop); a LIFT frame per lift in
  capture mode.
- **Timing:** the board has each prediction ~0.5 s after the pipeline's known time (it waits for a
  lift's last passes); the pipeline's report scores warnings with that delay (`eval.board_lag_s`).
- **The rep counter** (`rep_counter.h`) still runs: its gyro bias is removed from every IMU reading, as
  in the recordings model v1 was trained on, and capture mode keeps its TURN / REP frames.

**Checking the port on a computer** (no board): runs every recorded set (the private data repo's
`reference/model-v1`) and the synthetic lift cases through the firmware code and compares each stage
with the Python, one line per stage and set:

```bash
tools/host_test/port_check.sh
```

## EMG fatigue feature test (MVP)

Question: can our hardware see fatigue in four sEMG features (median
frequency, mean frequency, skewness and kurtosis of the power spectrum)
clearly enough to build on? The ESP32 records; a laptop computes the
features.

### 1. Flash capture mode

In `fatigue_sensor.ino`, set `#define CAPTURE_MODE 1` and flash. The board
then streams every EMG sample (2 kHz), every IMU sample (50 Hz), and the
turning points and reps over USB as framed binary (~6.5 KB/s; format in
`capture.h`). Text logging is off in this mode; BLE still works.

- On a dev kit's **UART** USB port, the stream runs at 921600 baud
  (`CAPTURE_BAUD`).
- On the S3's **native USB** port, enable *Tools → USB CDC On Boot*; baud
  doesn't matter.

Set it back to `0` for normal use.

### 2. Python setup (once)

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r tools/requirements.txt
```

### 3. Record

**Safety: keep the laptop on battery, charger unplugged, whenever electrodes
are on and USB is connected.** This also cuts 60 Hz pickup.

Setup: use the same electrode spot every time (mark it), and clean the skin
with alcohol. Use a metronome at 2 s up, 2 s down. Record one file per set:

```bash
.venv/bin/python tools/record.py --subject S01 --session 1 --set rest
```

```bash
.venv/bin/python tools/record.py --subject S01 --session 1 --set control --weight-kg 4
```

```bash
.venv/bin/python tools/record.py --subject S01 --session 1 --set fatigue --weight-kg 10
```

- `rest`: about 20 s with the arm relaxed. This is the noise baseline for
  the sanity check.
- `control`: a light weight, 12 reps. It shouldn't cause fatigue.
- `fatigue`: a weight that fails at around 10–15 reps, taken to failure.
  Do two per session, with 3–5 min rest between sets.

A live line shows EMG level, reps, and any clipping or stream problems.
Press **Ctrl-C** when the set ends; it then asks for the failure rep and RPE.
Files go to `recordings/` (git-ignored): a `.bin` with the raw stream and a
`.json` with the labels. Aim for 2–3 people with 2 sessions each.

### 4. Analyse

The analysis is the Python pipeline in `pipeline/` (data-quality checks, the preliminary analysis, the
leave-one-person-out report): see `pipeline/README.md`. The early MVP analysis script
(`tools/fatigue_features.py`) and the old on-device model went with the move to model v1.

### Testing without hardware

```bash
.venv/bin/python tools/simulate_recording.py --out /tmp/sim
```

The simulator writes the exact capture format, for checking the recording and decoding path. The
firmware's model is checked with `tools/host_test/port_check.sh` (above).

### Limits to know about

- **Stamp accuracy.** IMU, turning-point and rep stamps are the EMG sample
  count when the IMU was read. The ADC delivers in 8 ms blocks, so they can
  lag by up to ~10 ms. Turning points where the arm pauses can be off by
  ~0.2 s. Neither matters for a 500 ms window centred on the EMG peak.
- **Sample rate.** The ADC's real rate can differ slightly from 8 kHz. The
  analysis measures it against the ESP32's clock (STATUS frames) and uses
  the measured rate for frequencies.
- **Mains harmonics.** Only 60 Hz is notched, as planned. The report shows
  the 120 and 180 Hz levels, so you can tell whether they need notching too.
