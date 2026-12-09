#!/bin/zsh
# P03 REDO: the REAL set 3 (to failure) and its pull, recorded into recordings_v2/P03_real_set3/ so nothing
# already recorded is touched (the kit's set3 step already holds P03's real set 2: see recordings_v2/P03_NOTES.md).
# Same console, same checks: contact check, flicks, metronome, Enter at the stop point, Enter again at failure.
cd "${0:A:h}/.."
mkdir -p recordings_v2/P03_real_set3
# the contact check and the board's calibration need this session's rest recording and calibration
for f in P03_rest.bin P03_rest.json P03_calibration.json; do
  [ -f recordings_v2/P03_real_set3/$f ] || cp recordings_v2/$f recordings_v2/P03_real_set3/
done
echo "Rest before this set: P03 order is 60 s after set 2. Time it yourself: the kit can't see set 2 from here."
.venv/bin/python -m pipeline.console P03 --data-dir recordings_v2/P03_real_set3 --steps set3 pull3
