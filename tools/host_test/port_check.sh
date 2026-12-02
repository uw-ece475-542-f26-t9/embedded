#!/bin/zsh
# Builds tools/host_test/port_check.cpp and runs it on the synthetic cases and every reference set.
#   tools/host_test/port_check.sh [REFERENCE_DIR]     (default: ../fatigue-data/reference/model-v1)
# The reference values come from `python -m pipeline.export` and live in the private data repo.
set -e
here="${0:A:h}"
ref="${1:-$here/../../../fatigue-data/reference/model-v1}"
out="$here/.build"
mkdir -p "$out"
clang++ -std=c++17 -O2 -Wall -Wextra -o "$out/port_check" "$here/port_check.cpp"
"$out/port_check" "$here"/cases/*(/) "$ref"/*(/)
