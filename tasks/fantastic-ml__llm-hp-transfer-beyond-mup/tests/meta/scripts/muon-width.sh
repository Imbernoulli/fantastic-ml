#!/bin/sh
# llm-hp-transfer-beyond-mup :: setting muon-width (proxy sweep, transfer, one scored target run).
set -eu
export ENV=muon-width
exec bash "${TASKKIT_TASK_DIR:?}/scripts/_run.sh"
