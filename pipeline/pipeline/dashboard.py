"""Live dashboard from the board's capture stream: EMG, its spectrum, the forearm angle, and model v1's
prediction per lift.

    python -m pipeline.dashboard [--port /dev/cu.usbmodem101] [--seconds 5]

Needs the capture build on the board (CAPTURE_MODE=1, PSRAM=opi). Keys in the window: n = start a set
(sends SET: the board's model starts), e = end it (END). Close the window to stop.

Panels:
  EMG          last --seconds of EMG at the ADC pin (mV, mean removed), as the board sends it
  EMG spectrum Welch power spectrum of the last second, 20-500 Hz; middle frequency marked
  angle        forearm angle from the rep counter (relative to where the arm was at boot)
  model v1     the latest LIFT frame: lift number, seconds to the stop point, warnings
"""

from __future__ import annotations

import argparse
import struct
import threading
import time
from collections import deque

import numpy as np

from .capture import EMG, EMG_HEAD, IMU, IMU_FMT, LIFT, STATUS, STATUS_FMT, FrameReader
from .config import load_config
from .lab import open_port

LIFT_FMT = struct.Struct("<IHB12f")


class Stream:
    """Reads the port in the background and keeps the latest samples."""

    def __init__(self, port, seconds: float):
        self.port = port
        self.emg_hz = 2000.0
        self.emg = deque(maxlen=int(seconds * 2100))
        self.angle = deque(maxlen=int(seconds * 60))
        self.angle_t = deque(maxlen=int(seconds * 60))
        self.lift = None
        self.frames = 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        reader = FrameReader()
        while True:
            data = self.port.read(4096)
            if not data:
                continue
            for ftype, p in reader.feed(data):
                self.frames += 1
                if ftype == EMG and len(p) >= EMG_HEAD.size:
                    _, n, _ = EMG_HEAD.unpack_from(p)
                    self.emg.extend(np.frombuffer(p, "<u2", n, EMG_HEAD.size) / 10.0)
                elif ftype == IMU and len(p) >= IMU_FMT.size:
                    v = IMU_FMT.unpack_from(p)
                    self.angle_t.append(v[0] / self.emg_hz)
                    self.angle.append(v[7])
                elif ftype == STATUS and len(p) >= STATUS_FMT.size:
                    self.emg_hz = float(STATUS_FMT.unpack_from(p)[1]) or self.emg_hz
                elif ftype == LIFT and len(p) >= LIFT_FMT.size:
                    self.lift = LIFT_FMT.unpack_from(p)


def main() -> None:
    import matplotlib.pyplot as plt
    from scipy.signal import welch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()
    port = open_port(load_config(), args.port)
    s = Stream(port, args.seconds)

    plt.ion()
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1, 0.35])
    ax_emg = fig.add_subplot(gs[0, :])
    ax_fft = fig.add_subplot(gs[1, 0])
    ax_ang = fig.add_subplot(gs[1, 1])
    ax_txt = fig.add_subplot(gs[2, :])
    ax_txt.axis("off")
    (l_emg,) = ax_emg.plot([], [], lw=0.5, color="#2563eb")
    ax_emg.set_title("EMG (mV at the pin, mean removed)")
    ax_emg.set_xlabel("s")
    (l_fft,) = ax_fft.semilogy([], [], color="#16a34a")
    mdf_line = ax_fft.axvline(0, color="#dc2626", lw=1.5)
    ax_fft.set_title("EMG spectrum, last 1 s")
    ax_fft.set_xlabel("Hz")
    ax_fft.set_xlim(20, 500)
    (l_ang,) = ax_ang.plot([], [], color="#111")
    ax_ang.set_title("forearm angle (deg)")
    ax_ang.set_xlabel("s")
    txt = ax_txt.text(0.01, 0.5, "", fontsize=16, va="center", family="monospace")
    fig.tight_layout()

    def key(e):
        if e.key in ("n", "e"):
            port.write(b"SET\n" if e.key == "n" else b"END\n")
            print("sent", "SET" if e.key == "n" else "END")
    fig.canvas.mpl_connect("key_press_event", key)

    while plt.fignum_exists(fig.number):
        x = np.array(s.emg)
        if len(x) > 50:
            fs = s.emg_hz
            t = np.arange(len(x)) / fs
            l_emg.set_data(t, x - x.mean())
            ax_emg.set_xlim(0, max(t[-1], 1))
            lim = max(np.percentile(np.abs(x - x.mean()), 99.5) * 1.2, 1)
            ax_emg.set_ylim(-lim, lim)
            seg = x[-int(fs):]
            if len(seg) >= 256:
                f, p = welch(seg - seg.mean(), fs, nperseg=256)
                k = (f >= 20) & (f <= 500)
                l_fft.set_data(f[k], p[k])
                ax_fft.set_ylim(max(p[k].min(), 1e-6), p[k].max() * 2)
                band = (f >= 20) & (f <= 450)
                c = np.cumsum(p[band])
                if c[-1] > 0:
                    mdf = float(np.interp(c[-1] / 2, c, f[band]))
                    mdf_line.set_xdata([mdf, mdf])
                    ax_fft.set_title(f"EMG spectrum, last 1 s: middle frequency {mdf:.0f} Hz")
        if len(s.angle) > 2:
            a, ta = np.array(s.angle), np.array(s.angle_t)
            l_ang.set_data(ta - ta[-1], a)
            ax_ang.set_xlim(-args.seconds, 0)
            ax_ang.set_ylim(min(a.min(), -10) - 5, max(a.max(), 10) + 5)
        if s.lift:
            idx, n, flags, *f = s.lift
            left = f[11]
            state = ("baseline lift" if flags & 1 else f"{left:5.1f} s to the stop point") + \
                    ("   ** 2-REP WARNING **" if flags & 8 else "") + ("   ** 1-REP WARNING **" if flags & 16 else "")
            txt.set_text(f"model v1 | lift {n}: {state}" + ("" if flags & 32 else "   (not calibrated)"))
        else:
            txt.set_text(f"model v1 | no lifts yet (press n in this window to start a set)   frames: {s.frames}")
        plt.pause(0.05)


if __name__ == "__main__":
    main()
