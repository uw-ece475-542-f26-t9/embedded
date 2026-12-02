#!/bin/zsh
# P06, script 2 of 2: rest checks, their own warm-up, warm pulls, pace practice + form gate (asks for the dumbbell weight in lb), sets 1-3 and pulls.
# Rest order for P06: [180, 60] s. Rerun to carry on after a stop.
cat <<'CHECK'
Before starting (fixes from P01-P04, 2026-11-20):
  [ ] Room: phone chargers unplugged, laptop and its charger at least 1 m from the arm (every rest_alt flagged interference)
  [ ] Camera: side view, 60 fps, framed on the arm AND the torso, recording before each set's 'go'
  [ ] Wall: a clear spot to stand with back and head against the wall (sets and pace practice)
  [ ] Pads: meter check done (relax ~3 mV, flex jumps to tens of mV)
  [ ] Rater for this person's videos is someone other than the participant
CHECK
cd "${0:A:h}/.." && .venv/bin/python -m pipeline.lab P06
