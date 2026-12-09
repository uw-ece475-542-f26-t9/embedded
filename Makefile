SKETCH := firmware/fatigue_sensor
FQBN   := esp32:esp32:XIAO_ESP32S3:PSRAM=opi
PORT   ?= /dev/ttyACM0
CAPTURE_FLAGS := --build-property "compiler.cpp.extra_flags=-DCAPTURE_MODE=1"

.PHONY: build flash capture flash-capture monitor deps clean

build:                       # normal build: serial monitor + BLE
	arduino-cli compile --fqbn $(FQBN) --build-path build/normal $(SKETCH)

flash: build
	arduino-cli upload --fqbn $(FQBN) --input-dir build/normal -p $(PORT) $(SKETCH)

capture:                     # capture build: meter / dashboard / lab kit
	arduino-cli compile --fqbn $(FQBN) --build-path build/capture $(CAPTURE_FLAGS) $(SKETCH)

flash-capture: capture
	arduino-cli upload --fqbn $(FQBN) --input-dir build/capture -p $(PORT) $(SKETCH)

monitor:
	arduino-cli monitor -p $(PORT) -c baudrate=115200

deps:
	arduino-cli core install esp32:esp32
	arduino-cli lib install "Adafruit MPU6050" "Adafruit DRV2605 Library"

clean:
	rm -rf build