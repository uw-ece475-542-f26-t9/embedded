"""Operator console: the lab kit in one big window, with the sensors live.

    python -m pipeline.console P05 --cold        # script 1: the 3 cold pulls
    python -m pipeline.console P05               # script 2: everything else
    python -m pipeline.console P05 --only rest   # one step

The kit and a live view can't both hold the USB port, so this holds it: a background thread reads the
board all the time, feeds the live plots and status lights, and hands the same bytes to the lab kit
(pipeline.lab), which runs exactly as from the terminal. Everything the kit prints shows up here in
large text; type into the box at the bottom and press Enter (exactly what you'd type in the terminal:
go, skip, clean, s / d / p / b, r / x, a weight, a note, or just Enter). STOP = Ctrl-C (a recording in
progress is saved; run the same command again to carry on).

The whole session is also saved raw, every byte from the board, start to finish: <P>_full_<date-time>.bin in the
data folder (~30 MB an hour). Nothing the kit does (a redo, a stop) can lose it.

Status lights (last ~1 s):
  EMG     green: signal moving; red: flat (no contact / dead pad), stuck at a rail (0 or 3.1 V), or DEAD (moving):
          the arm is curling but the EMG is under 3x resting noise (bridged electrodes: re-prep the pads)
  IMU     green: ~50 readings/s and the accelerometer reads ~1 g; red: stopped or nonsense
  STREAM  frames arriving; ADC overflows / dropped frames from the board's STATUS frames
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import queue
import sys
import threading
import time
from collections import deque

import numpy as np

from .capture import EMG, EMG_HEAD, IMU, IMU_FMT, STATUS, STATUS_FMT, FrameReader
from .config import ROOT, load_config
from .lab import COLD_STEPS, MAIN_STEPS, STEPS, Recorder, Session, Sound, open_port, probe

from scipy.signal import butter, sosfilt

BAND_SOS = butter(4, [20, 450], "band", fs=2000, output="sos")
DEAD_RATIO = 3.0   # = lab.pull_min_ratio: the model's dead-EMG rule
BIG = ("Helvetica", 22)
HUGE = ("Helvetica", 30, "bold")
MONO = ("Menlo", 20)


class SharedPort:
    """Reads the real port all the time. The kit reads from a buffer of the latest bytes (it drains
    old data itself before each recording); the live view decodes everything."""

    def __init__(self, port, keep_bytes: int = 1 << 16, full_path: Path | None = None):
        self.port, self.keep = port, keep_bytes
        # The whole session, raw, every byte the board sends, from start to finish (rests, prompts, redone takes):
        # the first rule of collection is to keep the full recording. Read it like any capture file.
        self.full = open(full_path, "ab", buffering=0) if full_path else None
        self.buf = bytearray()
        self.lock = threading.Lock()
        self.reader = FrameReader()
        self.emg = deque(maxlen=2100 * 5)
        self.emg_recent = deque(maxlen=2100)
        self.imu = deque(maxlen=60 * 5)       # (t, ax, ay, az, gx, gy, gz, angle)
        self.imu_times = deque(maxlen=200)
        self.frame_times = deque(maxlen=400)
        self.status = None
        self.emg_hz = 2000.0
        self.last_bad = -1e9   # when the board's overflow / dropped-frame counters last went up
        threading.Thread(target=self._run, daemon=True).start()

    # --- the serial interface the kit uses
    def read(self, n: int) -> bytes:
        end = time.monotonic() + 0.05
        while True:
            with self.lock:
                if self.buf:
                    out = bytes(self.buf[:n])
                    del self.buf[:n]
                    return out
            if time.monotonic() >= end:
                return b""
            time.sleep(0.002)

    def write(self, data: bytes) -> int:
        return self.port.write(data)

    def reset_input_buffer(self) -> None:
        with self.lock:
            self.buf.clear()

    @property
    def port_name(self) -> str:
        return getattr(self.port, "port", "?")

    # --- background reader
    def _run(self):
        while True:
            data = self.port.read(4096)
            if not data:
                continue
            if self.full:
                self.full.write(data)
            with self.lock:
                self.buf += data
                if len(self.buf) > self.keep:
                    del self.buf[: len(self.buf) - self.keep]
            now = time.monotonic()
            for ftype, p in self.reader.feed(data):
                self.frame_times.append(now)
                if ftype == EMG and len(p) >= EMG_HEAD.size:
                    _, n, _ = EMG_HEAD.unpack_from(p)
                    v = np.frombuffer(p, "<u2", n, EMG_HEAD.size) / 10.0
                    self.emg.extend(v)
                    self.emg_recent.extend(v)
                elif ftype == IMU and len(p) >= IMU_FMT.size:
                    s = IMU_FMT.unpack_from(p)
                    self.imu.append((s[0] / self.emg_hz, s[1] / 1000, s[2] / 1000, s[3] / 1000,
                                     s[4] / 10, s[5] / 10, s[6] / 10, s[7]))
                    self.imu_times.append(now)
                elif ftype == STATUS and len(p) >= STATUS_FMT.size:
                    st = STATUS_FMT.unpack_from(p)
                    if self.status is not None and (st[7] > self.status[7] or st[8] > self.status[8]):
                        self.last_bad = now
                    self.status = st
                    self.emg_hz = float(self.status[1]) or self.emg_hz


class GuiEnter:
    """The kit's keyboard (lab.EnterKey's interface), fed from the window's input box."""

    def __init__(self):
        self.presses, self.lines = 0, []

    def push(self, line: str) -> None:
        self.lines.append(line)
        self.presses += 1

    def wait(self, prompt: str) -> str:
        print(prompt, end="", flush=True)
        seen = self.presses
        while self.presses == seen:
            time.sleep(0.02)
        return self.lines[-1]


class Out:
    """sys.stdout for the kit's thread: everything it prints goes to the window."""

    def __init__(self, q: queue.Queue):
        self.q = q

    def write(self, s: str) -> int:
        self.q.put(s)
        return len(s)

    def flush(self) -> None:
        pass


CHEATS = [
    ("Enter", "start a step / keep a pull / skip a note"),
    ("go", "start a set (camera recording first!)"),
    ("Enter during a set", "flicks seen  ->  stop point  ->  (set 3) failure"),
    ("skip", "end a rest early"),
    ("s  d  p  b", "form gate: swing / drift / partial / missed beat"),
    ("clean", "3 clean reps in a row: ends pace practice"),
    ("15  (a number)", "dumbbell weight in lb"),
    ("r   x", "redo a pull (before set 1)  /  pull doesn't count"),
    ("keep", "keep a recording the checks flagged"),
    ("STOP button", "= Ctrl-C: saves, stops; rerun to carry on"),
]


def main() -> None:
    import tkinter as tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("participant")
    ap.add_argument("--cold", action="store_true", help="script 1: the cold pulls")
    ap.add_argument("--only", choices=STEPS)
    ap.add_argument("--steps", nargs="+", choices=STEPS, help="just these steps, in order (e.g. set3 pull3: the pull "
                                                               "starts on its own after the set, as in a session)")
    ap.add_argument("--weight-lb", type=float)
    ap.add_argument("--port")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--data-dir", help="where recordings go (default: recordings/). Redo sessions use their own "
                                       "folder (e.g. recordings_v2) so nothing from the first session is touched")
    args = ap.parse_args()

    cfg = load_config()
    raw = open_port(cfg, args.port)
    frames, other = probe(raw)
    if not frames:
        sys.exit("No capture frames from the board: " + ("flash the capture build (CAPTURE_MODE=1)." if other.strip()
                                                          else "check the cable / port / power."))
    data_dir = Path(args.data_dir) if args.data_dir else ROOT / cfg["lab"]["data_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)
    full = data_dir / f"{args.participant}_full_{time.strftime('%Y-%m-%d_%H%M%S')}.bin"
    port = SharedPort(raw, full_path=full)
    print(f"Saving the whole session raw to {full}")
    sound = Sound(cfg, enabled=not args.quiet)
    rec = Recorder(port, cfg, sound)
    rec.enter = GuiEnter()
    steps = args.steps or (COLD_STEPS if args.cold else MAIN_STEPS)
    what = "Cold pulls" if args.cold else "The session"

    # ---- window
    root = tk.Tk()
    root.title(f"{args.participant}: {what.lower()}")
    root.geometry("1600x1050")
    root.attributes("-topmost", True)
    root.after(1500, lambda: root.attributes("-topmost", False))
    root.configure(bg="white")
    left = tk.Frame(root, bg="white")
    left.pack(side="left", fill="both", expand=True)
    right = tk.Frame(root, bg="#f5f5f4", width=520)
    right.pack(side="right", fill="y")

    lights = tk.Frame(left, bg="white")
    lights.pack(fill="x", padx=10, pady=6)
    light = {k: tk.Label(lights, text=k, font=HUGE, width=14, fg="white", bg="#999") for k in ("EMG", "IMU", "STREAM")}
    for w in light.values():
        w.pack(side="left", padx=6)

    fig = Figure(figsize=(11, 4.6), dpi=90)
    ax_emg, ax_imu = fig.add_subplot(211), fig.add_subplot(212)
    (l_emg,) = ax_emg.plot([], [], lw=0.5, color="#2563eb")
    ax_emg.set_title("EMG (mV at the pin, mean removed), last 5 s", fontsize=13)
    l_g = [ax_imu.plot([], [], lw=1, label=k)[0] for k in ("gyro x", "gyro y", "gyro z")]
    ax_ang = ax_imu.twinx()
    (l_ang,) = ax_ang.plot([], [], color="#111", lw=2, label="angle")
    ax_imu.set_title("IMU: gyro (deg/s, colours) and forearm angle (deg, black), last 5 s", fontsize=13)
    ax_imu.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    canvas = FigureCanvasTkAgg(fig, master=left)
    canvas.get_tk_widget().pack(fill="x", padx=10)

    log = tk.Text(left, font=MONO, wrap="word", bg="#111", fg="#e5e5e5", insertbackground="white", height=12)
    log.pack(fill="both", expand=True, padx=10, pady=6)
    entry_row = tk.Frame(left, bg="white")
    entry_row.pack(fill="x", padx=10, pady=8)
    tk.Label(entry_row, text="type + Enter:", font=BIG, bg="white").pack(side="left")
    entry = tk.Entry(entry_row, font=HUGE, width=22)
    entry.pack(side="left", padx=8)
    entry.focus_set()

    tk.Label(right, text="COMMANDS", font=HUGE, bg="#f5f5f4").pack(pady=(16, 6))
    for key, what_ in CHEATS:
        tk.Label(right, text=key, font=("Menlo", 24, "bold"), bg="#f5f5f4", fg="#1d4ed8", anchor="w").pack(fill="x", padx=16)
        tk.Label(right, text=what_, font=("Helvetica", 17), bg="#f5f5f4", anchor="w", wraplength=480,
                 justify="left").pack(fill="x", padx=16, pady=(0, 8))

    worker: dict = {}

    def stop():
        t = worker.get("thread")
        if t and t.is_alive():   # like Ctrl-C: KeyboardInterrupt in the kit's thread
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(t.ident), ctypes.py_object(KeyboardInterrupt))
    tk.Button(right, text="STOP  (= Ctrl-C)", font=HUGE, fg="#b91c1c", command=stop).pack(side="bottom", pady=20)

    def send(_=None):
        line = entry.get()
        entry.delete(0, "end")
        log.insert("end", line + "\n", "typed")
        log.see("end")
        rec.enter.push(line)
    entry.bind("<Return>", send)
    entry.bind("<KP_Enter>", send)
    log.tag_configure("typed", foreground="#facc15")

    def push(cmd: str):   # a button: same as typing cmd + Enter
        log.insert("end", (cmd or "[Enter]") + "\n", "typed")
        log.see("end")
        rec.enter.push(cmd)
    btns = tk.Frame(left, bg="white")
    btns.pack(fill="x", padx=10, pady=(0, 8))
    for label, cmd in [("ENTER", ""), ("go", "go"), ("clean", "clean"), ("skip", "skip"), ("s", "s"), ("d", "d"),
                       ("p", "p"), ("b", "b"), ("r", "r"), ("x", "x"), ("keep", "keep")]:
        tk.Button(btns, text=label, font=HUGE, width=5 if len(label) > 2 else 3,
                  command=lambda c=cmd: push(c)).pack(side="left", padx=3)

    # macOS often doesn't give keyboard focus to a Tk window started from a terminal: force it, and
    # again on every click in the window.
    def grab_focus(_=None):
        root.lift()
        root.focus_force()
        entry.focus_force()
    root.after(200, grab_focus)
    root.after(1200, grab_focus)
    root.bind("<Button-1>", lambda e: root.after(10, entry.focus_force), add="+")

    # The terminal that started this takes commands too (type there + Enter), in case the window won't.
    def stdin_reader():
        for line in sys.__stdin__:
            root.after(0, lambda l=line.rstrip("\n"): push(l))
    threading.Thread(target=stdin_reader, daemon=True).start()

    # ---- the kit, in its own thread, printing into the window
    q: queue.Queue = queue.Queue()

    def run():
        sys.stdout = Out(q)
        try:
            Session(args.participant, cfg, rec, sound, weight_lb=args.weight_lb, data_dir=args.data_dir,
                    wait=rec.enter.wait).walk(args.only, steps)
            print(f"\n  {what} done. You can close this window.")
        except KeyboardInterrupt:
            print("\n  Stopped. Run the same command to carry on from the next step.")
        except SystemExit as e:
            print(f"\n  {e}")
        except Exception as e:  # show it rather than die silently
            print(f"\n  ERROR: {type(e).__name__}: {e}")
    worker["thread"] = threading.Thread(target=run, daemon=True)
    worker["thread"].start()

    def rest_floor() -> float:
        """This person's resting EMG noise (mV), from the calibration the kit saves after the rest step."""
        try:
            return float(json.loads((data_dir / f"{args.participant}_calibration.json").read_text())["noise_mv"])
        except Exception:
            return 1.0

    def set_light(name, ok, text):
        light[name].configure(bg="#16a34a" if ok else "#dc2626", text=text)

    def tick():
        while not q.empty():
            log.insert("end", q.get())
            log.see("end")
        now = time.monotonic()
        # EMG
        x = np.array(port.emg)
        if len(x) > 200:
            t = np.arange(len(x)) / port.emg_hz
            l_emg.set_data(t, x - x.mean())
            ax_emg.set_xlim(0, max(t[-1], 1))
            lim = max(np.percentile(np.abs(x - x.mean()), 99.5) * 1.2, 2)
            ax_emg.set_ylim(-lim, lim)
        r = np.array(port.emg_recent)
        if len(r) > 500:
            sd, m = float(np.std(r)), float(np.mean(r))
            rail = m < 50 or m > 3050
            # dead while moving: the arm is curling but the 20-450 Hz EMG is under DEAD_RATIO x resting noise (the
            # model's dead-EMG rule). Caught the mid-set dropouts of 2026-12-08 (bridged electrodes, ~0.7 mV).
            seg = r[-int(0.5 * port.emg_hz):]
            band = float(np.sqrt(np.mean(sosfilt(BAND_SOS, seg - seg.mean())[200:] ** 2)))
            imu = list(port.imu)[-10:]
            moving = bool(imu) and max(float(np.linalg.norm(v[4:7])) for v in imu) > 40
            floor = rest_floor()
            dead = moving and band < DEAD_RATIO * floor
            if rail:
                set_light("EMG", False, "EMG RAIL")
            elif dead:
                set_light("EMG", False, f"DEAD (moving) {band:.1f}")
            elif sd <= 0.3:
                set_light("EMG", False, "EMG FLAT")
            else:
                set_light("EMG", True, f"EMG ok {band:.0f} mV")
        else:
            set_light("EMG", False, "EMG none")
        # IMU
        imu = np.array(port.imu)
        recent = sum(1 for k in port.imu_times if now - k < 1.0)
        if len(imu) > 2:
            tt = imu[:, 0] - imu[-1, 0]
            for k, ln in enumerate(l_g):
                ln.set_data(tt, imu[:, 4 + k])
            l_ang.set_data(tt, imu[:, 7])
            ax_imu.set_xlim(-5, 0)
            g = np.abs(imu[:, 4:7]).max()
            ax_imu.set_ylim(-max(g, 20) * 1.1, max(g, 20) * 1.1)
            ax_ang.set_ylim(imu[:, 7].min() - 10, imu[:, 7].max() + 10)
            amag = float(np.linalg.norm(imu[-1, 1:4]))
            set_light("IMU", recent >= 35 and 0.7 < amag < 1.3, f"IMU {recent}/s {amag:.2f}g")
        else:
            set_light("IMU", False, "IMU none")
        # stream
        fr = sum(1 for k in port.frame_times if now - k < 1.0)
        bad = now - port.last_bad < 5.0   # data lost in the last 5 s (ADC overflow or a dropped frame)
        set_light("STREAM", fr > 50 and not bad, f"{fr} fr/s" + ("  LOSING DATA" if bad else ""))
        canvas.draw_idle()
        root.after(150, tick)

    root.after(300, tick)
    root.mainloop()


if __name__ == "__main__":
    main()
