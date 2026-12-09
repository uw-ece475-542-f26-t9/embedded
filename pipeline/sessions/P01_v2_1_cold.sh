#!/bin/zsh
# P01 REDO (v2), script 1 of 2: the 3 cold pulls. Into recordings_v2/: the first session's data in recordings/ is never touched.
cd "${0:A:h}/.." && .venv/bin/python -m pipeline.console P01 --cold --data-dir recordings_v2
