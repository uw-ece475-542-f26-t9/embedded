#!/bin/zsh
# P01 REDO (v2), script 2 of 2: rest checks, warm-up, warm pulls, pace practice + STRICT form gate, sets 1-3 and pulls.
# Same rest order as the first session: [60, 180] s. Into recordings_v2/ (recordings/ is never touched). Rerun to carry on.
cat <<'CHECK'
Before starting:
  [ ] Room: chargers unplugged, laptop and charger 1 m from the arm
  [ ] Camera: side view, 60 fps, arm AND torso in frame; record before each 'go'
  [ ] Wall: back and head against it for pace practice and every set
  [ ] Pads + reference lead: meter shows level 1300-1650 mV, flex x10+
CHECK
cd "${0:A:h}/.." && .venv/bin/python -m pipeline.console P01 --data-dir recordings_v2
