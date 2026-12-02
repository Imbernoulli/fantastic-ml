#!/bin/bash
# KDA prefill, short sequences.
export PREFILL_OP=kda PREFILL_REGIME=short
exec bash "$(dirname "$0")/_eval.sh"
