#!/bin/sh
# llm-hp-transfer-beyond-mup :: setting horizon (proxy sweep, transfer, one scored target run).
set -eu
export ENV=horizon
exec bash "${TASKKIT_TASK_DIR:?}/scripts/_run.sh"
