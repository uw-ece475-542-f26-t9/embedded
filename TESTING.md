# Testing the wearable

## 1. Setup (once)

Arduino CLI with the ESP32 core and two libraries:

```bash
arduino-cli core install esp32:esp32
arduino-cli lib install "Adafruit MPU6050" "Adafruit DRV2605 Library"
```

Python (from this repo's `pipeline/` folder):

```bash
cd pipeline
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 2. Flash

Plug the board in. Find its port with `arduino-cli board list` (on a Mac it's
like `/dev/cu.usbmodem101`). PSRAM must be on.

For the meter, dashboard and console (streams raw data):

```bash
cd firmware
arduino-cli compile --fqbn esp32:esp32:XIAO_ESP32S3:PSRAM=opi --build-property "compiler.cpp.extra_flags=-DCAPTURE_MODE=1" -u -p PORT fatigue_sensor
```

For the serial-monitor build instead (prints a line per lift): the same
without `--build-property ...`, then
`arduino-cli monitor -p PORT -c baudrate=115200`.

## 3. Check the sensor: meter

```bash
cd pipeline
.venv/bin/python -m pipeline.meter --port PORT
```

Relax 3 s, then flex. Good: `level` 1300-1650 mV; relaxed ~3 mV; a flex
jumps to tens of mV (`x10` or more). `level` stuck far outside 1300-1650
(e.g. 330) means the EMG sensor is faulty. Ctrl-C to stop.

## 4. Watch everything: dashboard

```bash
.venv/bin/python -m pipeline.dashboard --port PORT
```

Shows EMG, its spectrum, the forearm angle, and the model's prediction.
Click the window, press `n` to start a set (arm hanging still ~3 s first),
`e` to end it. Lifts 1-3 are the baseline; predictions start at lift 4.

## 5. A full session: console

```bash
.venv/bin/python -m pipeline.console TEST --port PORT
```

The lab kit in one window: live sensors, green / red status lights, every
command on the right. Type in the box (or click the buttons) and press
Enter. STOP = Ctrl-C. Recordings go to `pipeline/recordings/`.

Only one of meter / dashboard / console / monitor can use the port at a time.
