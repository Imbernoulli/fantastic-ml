#!/bin/bash
# GDN prefill, short sequences.
export PREFILL_OP=gdn PREFILL_REGIME=short
exec bash "$(dirname "$0")/_eval.sh"
