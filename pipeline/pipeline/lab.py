"""Step 10: the lab kit's recorder. Records one protocol step at a time from the team firmware in
capture mode (CAPTURE_MODE 1), names it the protocol's way, runs the cues, and checks it on the spot.

Two scripts (DATA_COLLECTION_PROTOCOL.md §2):

    python -m pipeline.cold P01                        # 1. the 3 cold max pulls, as soon as they arrive
    python -m pipeline.lab P01 --weight-lb 15          # 2. everything else, in order
    python -m pipeline.lab P01 --only rest             # one step

    cold:  pull_base1..3 (60 s apart)
    main:  rest -> rest_alt (aliasing check) -> own_warmup (their own; not recorded) -> pull_warm1..3 (60 s
           apart; a 4th if pull 3 beat the others by >10%) -> pace (metronome practice + form gate, until
           'clean'; not recorded) -> [2 min] -> contact check -> set1 -> pull1 -> [rest] -> contact check
           -> set2 -> pull2 -> [rest] -> contact check -> set3 -> pull3 -> pull_recovery
100% = the best of all the max pulls before set 1 (cold and warm).
Every rest shows a live counter (spoken at 60/30/10/5 s; type skip + Enter to end it); once it's over the
kit says how late the set is every 15 s. Sets start only on 'go' + Enter (the prompt is also the camera
check), so a stray Enter can't start one. After each pull: keep / redo (before set 1) / doesn't count.
After each step: an optional note, saved in its .json.
Each recording is <data_dir>/<P01>_<step>.bin (the raw stream, as received) plus .json (who, what,
cue markers on the recording's clock, empty labels for the video raters).

From P05 (2026-12-01) sets and pace practice are done with the back against the wall, pulls last 5 s
with a "three, two, one" count-in, and the sync flicks get their own step:
A set: "Participant 5, set 1" (names the video) -> arm still -> "flick three times" -> the kit waits
for Enter, then looks for the flicks in what it has received ("Got it", or "flick again") -> settle ->
"three, two, one" -> metronome (lift on one beat, lower on the next) -> the operator presses Enter when
the spotter calls the stop point (set 3: Enter at the stop point, then Enter again at failure) -> a
short tail -> done. The pull after it starts automatically, within the protocol's 10 s. Rests between
sets are timed from the end of a set, from the rest-order table.

Right after each recording it is loaded and checked: rest recordings get the hum and interference
check (fix the setup and redo before any set), sets get stream health, the IMU, and how many lifts were
seen, pulls get their loudness. The port is opened plainly (no DTR/RTS changes: on the ESP32-S3 those
reboot the board, learned in sensor testing).

Everything that touches hardware or time (port, clock, sounds, speech, the Enter key) is passed in,
so the tests drive the recorder with simulated byte streams.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .capture import EMG, STATUS, STATUS_FMT, EMG_HEAD, FrameReader
from .clean import alias_check, calibration, calibration_line, rest_check
from .config import ROOT, load_config
from .load import load_session

COLD_STEPS = ["pull_base1", "pull_base2", "pull_base3"]
MAIN_STEPS = ["rest", "rest_alt", "own_warmup", "pull_warm1", "pull_warm2", "pull_warm3", "pace", "set1", "pull1", "set2", "pull2", "set3", "pull3",
         "pull_recovery"]
STEPS = COLD_STEPS + MAIN_STEPS
LB_KG = 0.45359237
NO_FILE = {"own_warmup": "pull_warm1", "pace": "set1"}   # steps that record nothing: due until this one is recorded


# ------------------------------------------------------------------ outside world


class Sound:
    """Metronome clicks and spoken cues (macOS afplay / say), fire-and-forget."""

    def __init__(self, cfg: dict, enabled: bool = True):
        self.c, self.enabled = cfg["lab"], enabled

    def beat(self, up: bool) -> None:
        if self.enabled:
            subprocess.Popen(["afplay", "-v", str(self.c.get("beat_volume", 1.0)),
                              self.c["beat_sound"] if up else self.c["off_sound"]],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def say_quiet(self, text: str) -> None:
        if self.enabled:
            subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def say(self, text: str) -> None:
        print(f"  >> {text}")
        if self.enabled:
            subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class EnterKey:
    """The only reader of the keyboard: counts Enter presses in the background and keeps what was
    typed, so prompts and the mid-recording Enter never fight over a key press."""

    def __init__(self):
        self.presses, self.lines = 0, []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for line in sys.stdin:
            self.lines.append(line.strip())
            self.presses += 1

    def wait(self, prompt: str) -> str:
        print(prompt, end="", flush=True)
        seen = self.presses
        while self.presses == seen:
            time.sleep(0.02)
        return self.lines[-1]


def probe(port, seconds: float = 1.5) -> tuple[int, bytes]:
    """Listen briefly: (capture frames heard, a sample of anything else). Text and no frames means the
    normal firmware is on the board, not the capture build."""
    reader, other, frames, t0 = FrameReader(), bytearray(), 0, time.monotonic()
    while time.monotonic() - t0 < seconds:
        data = port.read(4096)
        if data:
            frames += len(reader.feed(data))
            other += data[:200] if not frames else b""
    return frames, bytes(other[:200])


def open_port(cfg: dict, port: str | None = None):
    import serial
    import serial.tools.list_ports

    if port is None:
        likely = [p for p in serial.tools.list_ports.comports() if p.vid in cfg["lab"]["usb_vids"]]
        if len(likely) != 1:
            names = ", ".join(p.device for p in serial.tools.list_ports.comports()) or "none"
            sys.exit(f"Couldn't pick the board's port (found: {names}); pass --port.")
        port = likely[0].device
    return serial.Serial(port, cfg["lab"]["baud"], timeout=0.05)  # plain open: no DTR/RTS changes


# ------------------------------------------------------------------ one recording


@dataclass
class Cue:
    at_s: float
    action: Callable[[], None]


@dataclass
class Recording:
    path: Path
    markers: list = field(default_factory=list)   # (s on the recording's clock, label)
    host_start: float = 0.0
    duration_s: float = 0.0
    interrupted: bool = False   # Ctrl-C during the recording: what came in so far is still saved


class Recorder:
    def __init__(self, port, cfg: dict, sound: Sound, clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time):
        self.port, self.cfg, self.sound, self.clock, self.wall = port, cfg, sound, clock, wall

    def record(self, path: Path, cues: list[Cue], until: Callable[[float, int], bool],
               marks: Callable[[float, int], list[str]] | None = None) -> Recording:
        """Record until until(seconds, enter_presses) is true, running cues on time. marks() turns new
        Enter presses into marker labels."""
        reader = FrameReader()
        arrivals = []                       # (host seconds, first EMG index of a frame, index after it)
        enter = getattr(self, "enter", None)
        base_presses = enter.presses if enter else 0
        rate = float(self.cfg["input"]["emg_hz"])
        out = bytearray()
        pending = sorted(cues, key=lambda c: c.at_s)
        host_marks = []
        self.port.reset_input_buffer() if hasattr(self.port, "reset_input_buffer") else None
        # Drop whatever piled up while waiting for Enter: it arrives as a burst of full reads. Found on
        # the board 2026-11-19: 3.5 s of old data at the start of a recording otherwise.
        t_drain = self.clock()
        while self.clock() - t_drain < 2.0:
            if len(self.port.read(4096)) < 4096 and self.clock() - t_drain >= 0.1:
                break
        start, host_start = self.clock(), self.wall()
        self._pending, self._out = pending, out     # for schedule() and so_far() during the recording
        interrupted = False
        try:
            self._loop(reader, arrivals, enter, base_presses, out, pending, host_marks, start, until, marks)
        except KeyboardInterrupt:
            interrupted = True
            print("\n  Ctrl-C: stopped. Saving what was recorded.")
        rate = self._rate or rate
        path.write_bytes(bytes(out))
        # Host times -> the recording's clock (EMG sample 0 of this file), via the EMG frames' arrivals.
        rec = Recording(path=path, host_start=host_start, duration_s=self.clock() - start, interrupted=interrupted)
        if arrivals:
            first_index = min(f for _, f, _ in arrivals)
            h = np.array([a for a, _, _ in arrivals])
            idx = np.array([e for _, _, e in arrivals], float)
            for t, label in host_marks + [(c, lab) for c, lab in getattr(self, "_cue_marks", [])]:
                rec.markers.append((round(float(np.interp(t, h, idx) - first_index) / rate, 3), label))
        self._cue_marks = []
        return rec

    def _loop(self, reader, arrivals, enter, base_presses, out, pending, host_marks, start, until, marks):
        self._rate, presses_seen = None, 0
        while True:
            data = self.port.read(4096)
            now = self.clock() - start
            if data:
                out += data
                for ftype, p in reader.feed(data):
                    if ftype == EMG and len(p) >= EMG_HEAD.size:
                        first, n, _ = EMG_HEAD.unpack_from(p)
                        arrivals.append((now, first, first + n))
                    elif ftype == STATUS and len(p) >= STATUS_FMT.size:
                        self._rate = float(STATUS_FMT.unpack_from(p)[1]) or self._rate
            while pending and pending[0].at_s <= now:
                pending.pop(0).action()
            presses = (enter.presses - base_presses) if enter else 0
            if marks and presses > presses_seen:
                for label in marks(now, presses)[presses_seen:presses]:
                    host_marks.append((now, label))
                presses_seen = presses
            if until(now, presses):
                return

    def note(self, label: str, at: float) -> None:
        """A cue that also leaves a marker (e.g. when the sync flicks were asked for). Can be called
        during a recording too (at = seconds since it started)."""
        self._cue_marks = getattr(self, "_cue_marks", []) + [(at, label)]

    def schedule(self, cues: list[Cue]) -> None:
        """Add cues during a recording (times in seconds since it started): the set's metronome is
        only scheduled once the sync flicks have been accepted."""
        self._pending.extend(cues)
        self._pending.sort(key=lambda c: c.at_s)

    def so_far(self) -> bytes:
        """Everything received so far in the current recording (the live flick check reads it)."""
        return bytes(self._out)


# ------------------------------------------------------------------ the protocol steps


def kind_of(step: str) -> str:
    if step in NO_FILE:
        return step
    return "rest" if step.startswith("rest") else "set" if step.startswith("set") else "pull"


class Session:
    def __init__(self, participant: str, cfg: dict, recorder: Recorder, sound: Sound,
                 data_dir: Path | None = None, weight_lb: float | None = None,
                 wait: Callable[[str], None] = lambda prompt: input(prompt)):
        self.p, self.cfg, self.rec, self.sound = participant, cfg, recorder, sound
        self.c = cfg["lab"]
        self.dir = Path(data_dir or ROOT / self.c["data_dir"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.weight_lb, self.wait = weight_lb, wait
        self.set_end_host: dict[int, float] = {}
        self.end_host: dict[str, float] = {}   # host time each step finished (rest counters time from it)
        self.checks: dict[str, dict] = {}

    def path(self, step: str) -> Path:
        return self.dir / f"{self.p}_{step}.bin"

    def next_steps(self, steps: list[str] | None = None) -> list[str]:
        """Steps not yet recorded. The warm-up and pace practice leave no file: each is due only while
        the recording after it isn't there."""
        return [s for s in (steps or MAIN_STEPS) if not self.path(NO_FILE.get(s, s)).exists()]

    def rest_before(self, set_no: int) -> int | None:
        order = self.c["rest_orders"].get(self.p)
        return order[set_no - 2] if order and set_no > 1 else None

    # one step
    def run(self, step: str) -> dict:
        kind = kind_of(step)
        if kind == "rest":
            rec = self._rest(step)
        elif kind == "pull":
            rec = self._pull(step)
        else:
            rec = self._set(step)
        meta = {"participant": self.p, "recording": kind, "step": step, "host_start": rec.host_start,
                "duration_s": round(rec.duration_s, 2), "markers": rec.markers,
                "labels": {"set_start_s": None, "stop_point_s": None, "failure_s": None}}
        if kind == "set":
            n = int(step[3:])
            meta.update(set=n, rest_before_s=self.rest_before(n), rest_real_s=self.real_rest(n, rec.host_start),
                        weight_lb=self.weight_lb,
                        weight_kg=None if self.weight_lb is None else round(self.weight_lb * LB_KG, 2),
                        posture=self.c["posture"], rest_order=self.c["rest_orders"].get(self.p))
            pace = self.dir / f"{self.p}_pace.json"
            if n == 1 and pace.exists():
                meta["form_gate"] = json.loads(pace.read_text())
        if kind == "pull":
            meta["after_set"] = int(step[4:]) if step[4:].isdigit() else 0
        if rec.interrupted:
            meta["interrupted"] = True
        rec.path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        result = self.check(step)
        result["interrupted"] = rec.interrupted
        self.checks[step] = result
        return result

    def real_rest(self, n: int, host_start: float) -> float | None:
        """Seconds from the end of set n-1 to the start of set n (host clock), or None."""
        prev = self.dir / f"{self.p}_set{n - 1}.json"
        if n < 2 or not prev.exists():
            return None
        pm = json.loads(prev.read_text())
        return round(host_start - pm["host_start"] - pm["duration_s"], 1)

    def annotate(self, step: str, note: str | None = None, exclude_reason: str | None = None) -> None:
        """The operator's note / exclusion, straight into the recording's .json (2026-11-20's notes were
        typed in a text file and merged in by hand the day after)."""
        side = self.path(step).with_suffix(".json")
        meta = json.loads(side.read_text())
        ann = meta.setdefault("annotations", {"source": "operator, during the session"})
        if note:
            ann.setdefault("notes", []).append(note)
        if exclude_reason:
            ann["exclude"], ann["exclude_reason"] = True, exclude_reason
        side.write_text(json.dumps(meta, indent=1))

    def _rest(self, step: str) -> Recording:
        alt = step == "rest_alt"
        if alt:  # the aliasing check: the same rest at another ADC rate (firmware capture-mode command)
            self._command(f"RATE {self.c['alt_adc_hz']}")
        self.sound.say("Rest recording" + (" again" if alt else "") + ". Forearm supported, palm up, hand limp. Keep still.")
        dur = self.c["rest_record_s"]
        try:
            return self.rec.record(self.path(step), [Cue(dur - 0.05, lambda: self.sound.say("Done"))],
                                   until=lambda t, _: t >= dur)
        finally:
            if alt:
                self._command(f"RATE {self.c['adc_hz']}")

    def send_calibration(self, recompute: bool = False) -> None:
        """The board's rest calibration (hum / interference lines, noise spectrum, resting noise), from
        the rest recording: saved as <P>_calibration.json and sent to the board as one CAL1 line. Sent
        again at the start of a resumed session (the board may have rebooted)."""
        side = self.dir / f"{self.p}_calibration.json"
        if recompute or not side.exists():
            if not self.path("rest").exists():
                return
            side.write_text(json.dumps(calibration(load_session(self.path("rest"), self.cfg), self.cfg), indent=1))
        cal = json.loads(side.read_text())
        self._command(calibration_line(cal).rstrip("\n"))
        print(f"  calibration sent to the board: {len(cal['lines_hz'])} lines ({', '.join(f'{x:g}' for x in cal['lines_hz'])} Hz), "
              f"resting noise {cal['noise_mv']} mV")

    def _command(self, text: str) -> None:
        self.rec.port.write((text + "\n").encode())

    def _pull(self, step: str) -> Recording:
        lead, pull = self.c["pull_lead_s"], self.c["pull_s"]
        say = lambda text: lambda: self.sound.say(text)  # noqa: E731
        # "Three, two, one" so they pull on the word, not a second after it (all pulls on 2026-11-20 were
        # ~1 s late), and a cheer mid-pull (P01's pre-set pulls weren't all-out: later ones reached 116-130%).
        cues = [Cue(0.0, say("Elbow at a right angle. Ready.")),
                Cue(lead - 3, say("Three")), Cue(lead - 2, say("Two")), Cue(lead - 1, say("One")),
                Cue(lead, say("Pull!")),
                Cue(lead + self.c["pull_cheer_s"], say("Harder! Keep pulling!")),
                Cue(lead + pull, say("Stop. Relax."))]
        self.rec.note("pull_start", lead)
        self.rec.note("pull_end", lead + pull)
        return self.rec.record(self.path(step), cues, until=lambda t, _: t >= 2 * lead + pull)

    def _set(self, step: str) -> Recording:
        """Arm still -> "flick three times" -> the kit WAITS: the operator presses Enter after seeing the
        flicks, and the kit looks for them in what it has received. Found: "Got it", settle, "three, two,
        one", metronome. Not found: "flick again" (after max_flick_tries it goes on without them).
        Until 2026-12-01 the flicks had 1.5 s and the metronome started 2 s later: 6 of the first 12 sets
        had no flicks the IMU could find. Then Enter at the stop point (set 3: and again at failure)."""
        n, c = int(step[3:]), self.c
        half = c["cadence_s"] / 2
        say = lambda text: lambda: self.sound.say(text)  # noqa: E731
        who = f"Participant {int(self.p[1:])}" if self.p[1:].isdigit() else self.p   # names the video too
        cues = [Cue(0.0, say(f"{who}, set {n}. Back against the wall, arm hanging, still.")),
                Cue(c["still_s"], say("Flick your wrist three times, then hold still."))]
        self.rec.note("sync_cue", c["still_s"])
        self._command("SET")   # the board's model starts a set now (firmware version 2; older ones ignore it)
        print("  Watch for three sharp wrist flicks, then press Enter.")
        path, labels, st = self.path(step), [], {"phase": "flicks", "retries": []}
        numbers = ["One", "Two", "Three", "Four", "Five"][:c["count_in"]][::-1]

        def start_metronome(now: float) -> None:
            go = now + c["settle_s"] + c["count_in"] * half
            more = [Cue(now + 0.8, say("Settle."))]
            more += [Cue(go - (len(numbers) - i) * half, say(w)) for i, w in enumerate(numbers)]
            more += [Cue(go + k * half, (lambda up: lambda: self.sound.beat(up))(k % 2 == 0)) for k in range(400)]
            self.rec.schedule(more)
            self.rec.note("metronome_start", go)

        def marks(now: float, presses: int) -> list[str]:
            while len(labels) < presses:
                if st["phase"] == "flicks":
                    found = self.live_flicks(path, st["retries"])
                    if found is not None or len(st["retries"]) + 1 >= c["max_flick_tries"]:
                        labels.append("flicks_ok" if found is not None else "flicks_given_up")
                        self.sound.say("Got it." if found is not None else
                                       "Going on without the flicks.")
                        st["phase"] = "set"
                        start_metronome(now)
                    else:
                        labels.append("flicks_retry")
                        st["retries"].append(now)
                        self.sound.say("Flicks not seen. Flick again, sharper, then hold still.")
                elif "end" in st:
                    labels.append("extra_enter")
                elif n == 3 and "stop" not in st:
                    st["stop"] = now
                    labels.append("stop_called")
                    self.sound.say(f"Stop point marked at {now:.0f} seconds. Keep going to failure, then Enter.")
                else:
                    st["end"] = now
                    labels.append("end")
                    self.sound.say(f"End marked at {now:.0f} seconds. Rack the weight." if n < 3 else
                                   f"Failure marked at {now:.0f} seconds. Done. Rack the weight.")
            return labels

        rec = self.rec.record(path, cues, until=lambda t, _: "end" in st and t >= st["end"] + c["tail_s"],
                               marks=marks)
        self._command("END")   # the board's model finishes the set's last lift
        return rec

    def live_flicks(self, path: Path, retries: list[float]) -> float | None:
        """The sync flicks in what the set has received so far (same finder as the label import),
        searched after the last 'flick again'."""
        from .labels import find_flicks
        tmp = path.with_name(f".{path.stem}_live.bin")
        try:
            tmp.write_bytes(self.rec.so_far())
            marks = [[self.c["still_s"], "sync_cue"]] + [[t, "flicks_retry"] for t in retries]
            tmp.with_suffix(".json").write_text(json.dumps({"markers": marks}))
            return find_flicks(tmp, self.cfg)
        except Exception as e:   # a parsing hiccup must not stop the set: count it as not seen
            print(f"  (flick check failed: {e})")
            return None
        finally:
            tmp.unlink(missing_ok=True)
            tmp.with_suffix(".json").unlink(missing_ok=True)

    def check(self, step: str) -> dict:
        s = load_session(self.path(step), self.cfg)
        problems = s.problems(self.cfg)
        out = {"step": step, "problems": problems, "notes": s.notes(), "summary": s.summary()}
        if len(s.emg) == 0:
            out["problems"] = ["no data received from the board: is the capture-mode firmware on it, and is "
                               "it the right port?"]
            out["ok"] = False
            return out
        kind = kind_of(step)
        if kind == "rest":
            rc = rest_check(s, self.cfg)
            out["problems"] = problems + rc.problems
            out["rest"] = {"hum_mv": rc.hum_mv, "noise_mv": rc.noise_mv, "lines": rc.lines}
            if step == "rest_alt":
                expect = self.c["alt_adc_hz"] / 4
                if abs(s.emg_hz - expect) > 0.02 * expect:
                    out["problems"].append(f"recorded at {s.emg_hz:.0f} samples/s, expected {expect:.0f}: did the "
                                           "board take the RATE command? (needs the firmware with it)")
                elif self.path("rest").exists():
                    ac = alias_check(load_session(self.path("rest"), self.cfg), s, self.cfg)
                    out["problems"] += ac["problems"]
                    out["alias"] = ac
        elif kind == "set" and len(s.imu_t):
            from .angle import forearm_angle
            from .features import find_lifts
            tr = forearm_angle(s, self.cfg)
            out["lifts_seen"] = len(find_lifts(tr, s.gyro, self.cfg))
            from .labels import find_flicks
            out["flicks_s"] = find_flicks(self.path(step), self.cfg)
            if np.isnan(tr.hang_known_s):
                out["problems"].append("no hanging posture found: was the arm still and hanging at the start?")
            out["warnings"] = self.set_warnings(step)
        elif kind == "pull":
            from .features import pull_loudness
            out["pull_rms_mv"] = loud = round(pull_loudness(s, self.cfg), 1)
            # The floor: the rest recording's noise, or for the cold pulls (recorded before it) the
            # pull's own relaxed lead-in before "Pull!".
            from .features import pull_lead_noise
            floor = rest_check(load_session(self.path("rest"), self.cfg), self.cfg).noise_mv \
                if self.path("rest").exists() else round(pull_lead_noise(s, self.cfg), 2)
            if floor and loud < self.c["pull_min_ratio"] * floor:
                out["problems"].append(f"pull loudness {loud} mV is under {self.c['pull_min_ratio']:g}x the "
                                       f"resting noise ({floor} mV): the sensor isn't reading the muscle (pads not "
                                       "making contact yet?). Check with the meter, then redo")
        out["ok"] = not out["problems"]
        return out

    def set_warnings(self, step: str) -> list[str]:
        """Things to fix before the next set (a set can't be redone): EMG that went quiet mid-set
        (P01 set 3, 2026-11-20: dead from lift 23, found only in the analysis), and a rest that ran over
        (P01 set 2 rested 118 s instead of 60, P04 set 2 278 s instead of 60)."""
        out = []
        meta = json.loads(self.path(step).with_suffix(".json").read_text())
        real, want = meta.get("rest_real_s"), meta.get("rest_before_s")
        if real is not None and want and abs(real - want) > max(15, 0.15 * want):
            out.append(f"rest was {real:.0f} s, ordered {want} s")
        if self.path("rest").exists():
            try:
                from .features import set_features
                from .quality import dead_lifts
                floor = rest_check(load_session(self.path("rest"), self.cfg), self.cfg).noise_mv
                dead = dead_lifts(set_features(self.path(step), self.cfg), floor, self.cfg)
                if dead:
                    out.append(f"EMG went quiet from lift {dead[0]} ({len(dead)} lifts under "
                               f"{self.c['pull_min_ratio']:g}x the resting noise): re-seat the pads before the next set")
            except Exception as e:   # the check must never stop a session
                out.append(f"EMG dropout check failed ({e})")
        return out

    def report(self, result: dict) -> None:
        print(("OK      " if result["ok"] else "REDO    ") + result["summary"])
        for p in result["problems"]:
            print(f"    problem: {p}")
        for w in result.get("warnings", []):
            print(f"    WARNING: {w}")
            self.sound.say_quiet("Warning. " + w.split(":")[0])
        if "rest" in result:
            r = result["rest"]
            print(f"    rest: hum {r['hum_mv']} mV, noise {r['noise_mv']} mV, peaks {[hz for hz, _, _ in r['lines']]}")
        if "alias" in result:
            a = result["alias"]
            print(f"    aliasing check: peaks that stayed {a['stayed_hz']}, peaks that moved {a['moved_hz'] or 'none'}")
        if "lifts_seen" in result:
            print(f"    lifts seen: {result['lifts_seen']}")
        if "flicks_s" in result:
            f = result["flicks_s"]
            print(f"    sync flicks at {f:.1f} s" if f is not None else
                  "    note: sync flicks not found (flick sharper next set; raters line this one up by the first lift)")
        if "pull_rms_mv" in result:
            print(f"    pull loudness: {result['pull_rms_mv']} mV")

    def rest_due(self, step: str) -> tuple[float, float, str] | None:
        """(seconds, host time the rest started, what it's for) before a step, or None. Rests count from
        the end of the step before: 60 s between max pulls, after their own warm-up, 2 min after pace
        practice, and the participant's rest order between sets."""
        if step in ("pull_base2", "pull_base3", "pull_warm2", "pull_warm3", "pull_warm4"):
            prev, secs, what = step[:-1] + str(int(step[-1]) - 1), self.c["pull_rest_s"], "rest between max pulls"
        elif step == "pull_warm1":
            prev, secs, what = "own_warmup", self.c["warmup_to_pull_s"], "rest after the warm-up"
        elif step == "set1":
            prev, secs, what = "pace", self.c["pace_rest_s"], "rest before set 1"
        elif step in ("set2", "set3"):
            prev, secs, what = f"set{int(step[3]) - 1}", self.rest_before(int(step[3])), f"rest before {step}"
        else:
            return None
        if not secs or prev not in self.end_host:
            return None
        return float(secs), self.end_host[prev], what

    def countdown(self, secs: float, since: float, what: str, sleep=time.sleep, now=time.time) -> None:
        """A rest counter. It prints a new line only at a few moments (start, 60/30/10 s left, done), never
        redrawing a line every second: a redraw wipes out whatever is being typed, so 'skip' couldn't be
        typed (pilot 2026-11-20). Spoken at 60/30/10/5 s. Typing 'skip' + Enter ends it early."""
        enter = getattr(self.rec, "enter", None)
        typed = len(enter.lines) if enter else 0
        spoken, shown = set(), set()
        left = secs - (now() - since)
        if left > 0:
            print(f"  {what}: {self._mmss(left)} (type skip + Enter to start early)", flush=True)
            shown.add(int(left + 0.999))
        while True:
            left = secs - (now() - since)
            if left <= 0:
                break
            if enter and any(x.lower() == "skip" for x in enter.lines[typed:]):
                print(f"  {what}: skipped with {left:.0f} s left.")
                return
            whole = int(left + 0.999)
            if whole in (60, 30, 10) and whole not in shown:
                shown.add(whole)
                print(f"  {what}: {self._mmss(whole)} left", flush=True)
            if whole in (60, 30, 10, 5) and whole not in spoken:
                spoken.add(whole)
                self.sound.say_quiet(f"{whole} seconds")
            sleep(min(0.25, max(left - (whole - 1), 0.05)))
        print(f"  {what}: done.")
        self.sound.say_quiet("Rest over.")

    @staticmethod
    def _mmss(secs: float) -> str:
        whole = int(secs + 0.999)
        return f"{whole // 60}:{whole % 60:02d}"

    def own_warmup(self) -> None:
        """Their own warm-up, between the cold and the warm pulls. Not recorded and not timed."""
        self.sound.say("Own warm-up: warm up the right arm the way you normally would.")
        self.wait("  Press Enter when the warm-up is done. ")
        self.end_host["own_warmup"] = time.time()

    def ask_weight(self) -> None:
        while self.weight_lb is None:
            text = self.wait("  Dumbbell weight for the sets (lb): ").strip().replace(",", ".")
            try:
                lb = float(text)
                if 0 < lb < 200:
                    self.weight_lb = lb
                    continue
            except ValueError:
                pass
            print("  (type the dumbbell's weight in pounds, e.g. 15)")

    def pace(self) -> None:
        """Pace practice and the form gate, before set 1 (not recorded). Back against the wall, curls to
        the same metronome as the sets. The operator types a key for each fault seen and the kit says
        the fix; it ends only on 'clean' (3 clean reps in a row). Not clean after form_gate_lighter_s:
        the kit suggests a lighter dumbbell (type the new weight in lb). Why: on 2026-11-20 only P04 had
        good form; the others' first reps were already bad, so the stop points came at reps 1-6 and the
        baseline the features compare against was a bad one. Saved as <P>_pace.json (and in set 1's .json)."""
        self.ask_weight()
        cues, names = self.c["form_cues"], {"s": "swing", "d": "drift", "p": "partial", "b": "beat"}
        self.sound.say("Pace practice. Back and head against the wall, elbow pinned to your side. "
                       "Lift on the high beat, lower on the low one.")
        print("  Form gate: type a key + Enter for each fault you see, and the kit says the fix:")
        for k, text in cues.items():
            print(f"    {k} = {names.get(k, k)}: \"{text}\"")
        print("  Type clean + Enter after 3 clean reps in a row (this ends the practice). A number = new weight in lb.")
        stop, t0 = threading.Event(), time.time()
        counts = {names.get(k, k): 0 for k in cues}

        def beats():
            k, half = 0, self.c["cadence_s"] / 2
            while not stop.wait(half if k else 1.5):   # first beat 1.5 s after the cue
                self.sound.beat(k % 2 == 0)
                k += 1

        def lighter():
            if not stop.wait(self.c["form_gate_lighter_s"]):
                print("  Not clean yet: try a lighter dumbbell (type its weight in lb), or keep cueing.")
                self.sound.say_quiet("Not clean yet. Try a lighter dumbbell.")
        threading.Thread(target=beats, daemon=True).start()
        threading.Thread(target=lighter, daemon=True).start()
        weights = [self.weight_lb]
        try:
            while True:
                text = self.wait("  fault key, or clean: ").strip().lower().replace(",", ".")
                if text == "clean":
                    break
                if text in cues:
                    counts[names.get(text, text)] += 1
                    self.sound.say(cues[text])
                    continue
                try:
                    lb = float(text)
                    if 0 < lb < 200:
                        self.weight_lb = lb
                        weights.append(lb)
                        print(f"  weight now {lb:g} lb")
                        continue
                except ValueError:
                    pass
                print(f"  (type one of {', '.join(cues)}, a weight in lb, or clean)")
        finally:
            stop.set()
        gate = {"cues": counts, "seconds_to_clean": round(time.time() - t0), "weights_lb": weights,
                "weight_lb": self.weight_lb, "posture": self.c["posture"]}
        (self.dir / f"{self.p}_pace.json").write_text(json.dumps(gate, indent=1))
        self.end_host["pace"] = time.time()

    def ask_force(self, step: str) -> float | None:
        """The luggage scale's peak for a pull, typed by the operator, saved in the pull's .json as
        force_kg (kilogram-force; only ratios are used). 'none' if there's no reading."""
        while True:
            text = self.wait(f"  Scale peak for {step} (kg, or 'none'): ").strip().lower().replace(",", ".")
            if text == "none":
                kg = None
                break
            try:
                kg = float(text)
            except ValueError:
                print("  (type the number on the scale, e.g. 18.5, or 'none')")
                continue
            if 0 < kg < 200:
                break
            print("  (that doesn't look like a scale reading: 0-200 kg)")
        meta_path = self.path(step).with_suffix(".json")
        meta = json.loads(meta_path.read_text())
        meta["force_kg"] = kg
        meta_path.write_text(json.dumps(meta, indent=1))
        return kg

    def wait_for_go(self, step: str, late_from: float | None = None) -> None:
        """Sets start only on 'go': a stray Enter (left over from a pull or a rest) must not start one.
        The prompt is also the camera check (P01 set 2's video was 10 s long; P02's was 720p 30 fps).
        late_from: when the rest ended; until 'go' the kit says how late the set is every
        rest_late_every_s (the countdown used to end silently while the set waited)."""
        stop = threading.Event()
        if late_from is not None:
            def nag():
                every, k = self.c["rest_late_every_s"], 1
                while not stop.wait(max(0.0, late_from + k * every - time.time())):
                    late = time.time() - late_from
                    print(f"\n  rest over {late:.0f} s ago", flush=True)
                    self.sound.say_quiet(f"{late:.0f} seconds late")
                    k += 1
            threading.Thread(target=nag, daemon=True).start()
        try:
            while self.wait(f"\n[{self.p}] next: {step}. Camera recording (side view, 60 fps)? "
                            "Type go + Enter to start (Ctrl-C to stop). ").strip().lower() != "go":
                print("  (not started: type go)")
        finally:
            stop.set()

    def contact(self, step: str) -> bool:
        """Before each set: relax, then a hard squeeze. The squeeze must reach pull_min_ratio x the rest
        recording's noise, or the pads aren't reading the muscle: re-seat and check again ('skip' goes
        on). Saved as <P>_<set>_contact.bin. Why: P01's EMG died mid-set 3 and nobody knew."""
        from .features import pull_loudness
        if not self.path("rest").exists():
            return True
        floor = rest_check(load_session(self.path("rest"), self.cfg), self.cfg).noise_mv
        relax, squeeze = self.c["contact_relax_s"], self.c["contact_squeeze_s"]
        path = self.dir / f"{self.p}_{step}_contact.bin"
        while True:
            say = lambda text: lambda: self.sound.say(text)  # noqa: E731
            cues = [Cue(0.0, say("Contact check. Relax the arm.")), Cue(relax, say("Squeeze the biceps, hard.")),
                    Cue(relax + squeeze, say("Relax."))]
            self.rec.note("pull_start", relax)        # same window as a pull, so pull_loudness reads it
            self.rec.note("pull_end", relax + squeeze)
            rec = self.rec.record(path, cues, until=lambda t, _: t >= relax + squeeze + self.c["pull_after_stop_s"] + 0.2)
            path.with_suffix(".json").write_text(json.dumps(
                {"participant": self.p, "recording": "contact", "step": f"{step}_contact",
                 "host_start": rec.host_start, "duration_s": round(rec.duration_s, 2), "markers": rec.markers}, indent=1))
            loud = pull_loudness(load_session(path, self.cfg), self.cfg)
            ok = loud >= self.c["pull_min_ratio"] * floor
            print(f"  contact check: squeeze {loud:.1f} mV, resting noise {floor:.1f} mV: "
                  + ("OK" if ok else "NOT READING THE MUSCLE"))
            if ok:
                return True
            self.sound.say("The sensor isn't reading the muscle.")
            if self.wait("  Re-seat the pads, check the cable. Enter = check again, skip = go on anyway: "
                         ).strip().lower() == "skip":
                return False

    def keep_attempt(self, step: str) -> str | None:
        """Before a redo: move the recording that's there to <step>_attempt1, 2, ... so a redo never overwrites
        it (2026-12-08: P01's set 3 was lost to a redo). Returns the name it was kept under."""
        if not self.path(step).exists():
            return None
        k = 1
        while self.dir.joinpath(f"{self.p}_{step}_attempt{k}.bin").exists():
            k += 1
        name = f"{self.p}_{step}_attempt{k}"
        for ext in (".bin", ".json"):
            src = self.path(step).with_suffix(ext)
            if src.exists():
                src.rename(self.dir / f"{name}{ext}")
        print(f"  (the earlier recording is kept as {name})")
        return name

    def keep_pull(self, step: str) -> str:
        """The operator decides on the spot: keep, redo (pulls before set 1 only: after a set the drop is
        the point, so a redo later wouldn't measure it), or x = doesn't count (noted in the .json).
        2026-11-20: P03 pull 2 and P04 warm pull 2 were found not to count only the day after."""
        pre = not step[4:].isdigit() and step != "pull_recovery"
        while True:
            text = self.wait(f"  {step}: Enter = keep" + (", r = redo" if pre else "") + ", x = doesn't count: "
                             ).strip().lower()
            if text == "":
                return "keep"
            if text == "r" and pre:
                return "redo"
            if text == "x":
                why = self.wait("  Why doesn't it count? ").strip() or "operator: didn't count"
                self.annotate(step, exclude_reason=why)
                return "excluded"

    def needs_warm4(self) -> bool:
        """Warm pull 3 beat every earlier pull by more than warm4_gain: they're still warming up (or
        weren't going all-out), so 100% isn't reached yet. By the scale."""
        def kg(step):
            side = self.path(step).with_suffix(".json")
            meta = json.loads(side.read_text()) if side.exists() else {}
            return None if meta.get("annotations", {}).get("exclude") else meta.get("force_kg")
        last = kg("pull_warm3")
        earlier = [x for x in map(kg, ["pull_base1", "pull_base2", "pull_base3", "pull_warm1", "pull_warm2"]) if x]
        return bool(last and earlier and last > (1 + self.c["warm4_gain"]) * max(earlier))

    def ask_note(self, step: str) -> None:
        text = self.wait(f"  Note for {step} (Enter to skip): ").strip()
        if text:
            self.annotate(step, note=text)

    def walk(self, only: str | None = None, steps: list[str] | None = None) -> None:
        todo = [only] if only else self.next_steps(steps)
        if (self.dir / f"{self.p}_calibration.json").exists() and self.rec is not None:
            self.send_calibration()   # a resumed session: the board may have rebooted
        notes_due, i = [], 0
        while i < len(todo):
            step = todo[i]
            i += 1
            kind = kind_of(step)
            due = self.rest_due(step)
            if due:
                self.countdown(*due)
            if kind in NO_FILE:
                getattr(self, kind)()
                continue
            if kind == "set":
                if self.weight_lb is None:      # resumed after pace practice: ask again
                    self.ask_weight()
                rest_over = time.time()
                self.contact(step)
                self.wait_for_go(step, late_from=rest_over if due else None)
            elif not (kind == "pull" and step[4:].isdigit()):   # the pull after a set starts on its own
                self.wait(f"\n[{self.p}] next: {step}. Press Enter to start (Ctrl-C to stop). ")
            else:
                self.sound.say("Pull in five seconds.")
                time.sleep(self.c["pull_after_set_s"])
            result = self.run(step)
            self.report(result)
            if result["interrupted"]:
                print(f"  Saved {self.path(step).name} (cut short). Session stopped; run the same command to "
                      "carry on from the next step, or delete that file to redo it.")
                return
            while not result["ok"]:
                if self.wait(f"  {step} has problems. Enter = redo it, or type 'keep' to keep it: ").strip() == "keep":
                    break
                self.keep_attempt(step)
                result = self.run(step)
                self.report(result)
            if step == "rest":
                self.send_calibration(recompute=True)
            self.end_host[step] = time.time()   # the rest counts from the end of the recording,
            if kind == "pull":                  # not from when the scale reading was typed
                self.ask_force(step)
                while self.keep_pull(step) == "redo":
                    self.countdown(self.c["pull_rest_s"], self.end_host[step], f"rest before redoing {step}")
                    self.wait(f"\n[{self.p}] redo: {step}. Press Enter to start. ")
                    self.keep_attempt(step)
                    self.report(self.run(step))
                    self.end_host[step] = time.time()
                    self.ask_force(step)
                if step == "pull_warm3" and "pull_warm4" not in todo and self.needs_warm4():
                    self.sound.say("Still getting stronger. One more pull after the rest.")
                    todo.insert(i, "pull_warm4")
            if kind == "set":                   # its pull starts within seconds: notes come after it
                notes_due.append(step)
                continue
            for s in notes_due + [step]:
                self.ask_note(s)
            notes_due = []


def main(steps: list[str] | None = None, what: str = "the session") -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("participant", help="P01..P08")
    ap.add_argument("--only", choices=steps or STEPS, help="record just this step")
    ap.add_argument("--weight-lb", type=float, help="dumbbell weight in pounds (else asked before pace practice)")
    ap.add_argument("--port")
    ap.add_argument("--quiet", action="store_true", help="no sounds")
    ap.add_argument("--config")
    ap.add_argument("--data-dir", help="where recordings go (default: recordings/); redo sessions use their own folder")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sound = Sound(cfg, enabled=not args.quiet)
    port = open_port(cfg, args.port)
    frames, other = probe(port)
    if not frames:
        hint = ("it's sending text, so the normal firmware is on it: flash the capture build (CAPTURE_MODE=1)"
                if other.strip() else "it's sending nothing: check the cable, the port, and that it's powered")
        sys.exit(f"No capture frames from the board on {port.port}: {hint}.")
    rec = Recorder(port, cfg, sound)
    rec.enter = EnterKey()
    try:
        Session(args.participant, cfg, rec, sound, weight_lb=args.weight_lb, data_dir=args.data_dir,
                wait=rec.enter.wait).walk(args.only, steps or MAIN_STEPS)
        print(f"\n  {what} done.")
    except KeyboardInterrupt:   # outside a recording (a prompt or a rest counter): nothing to save
        print("\n  Stopped. Run the same command to carry on from the next step.")


if __name__ == "__main__":
    main()
