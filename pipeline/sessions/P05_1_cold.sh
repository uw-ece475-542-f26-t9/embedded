#!/bin/zsh
# P05, script 1 of 2: the 3 cold max pulls. Run as soon as P05 arrives: electrodes on, meter check done, no warm-up yet.
# Pulls last 5 s with a "three, two, one" count-in. After each: Enter = keep, r = redo, x = doesn't count.
cd "${0:A:h}/.." && .venv/bin/python -m pipeline.cold P05
