#!/bin/bash
# The second setting: the same run as scripts/track.sh (training under the wall-clock budget, then the evaluation of
# the kept policies) on the large motion library. Only the motions and what depends on their number differ:
#   library          the training's library, and the clips the marks and the library suites are evaluated on:
#                    a sample of it, drawn from the evaluation's own seed
#   heldout          clips of performers that are not in the library
ROOT="${TRACK_LARGE_ROOT:-/data/motions_large}"
export TRACK_SETTING="large"
export TRACK_MOTION_DIR="${TRACK_LARGE_LIBRARY:-$ROOT/library}"
export TRACK_HELDOUT_DIR="${TRACK_LARGE_HELDOUT:-$ROOT/heldout}"
export TRACK_LIBRARY_SAMPLE="${TRACK_LIBRARY_SAMPLE:-1024}"
export TRACK_RANDOM_MIN_S="${TRACK_RANDOM_MIN_S:-2}"   # its clips are short: random starts leave at least 2 s
export TRACK_TARGET="${TRACK_TARGET:-0.92}"            # the level of the time to target on this library
export TRACK_XD_DIR=""
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/track.sh" "$@"
