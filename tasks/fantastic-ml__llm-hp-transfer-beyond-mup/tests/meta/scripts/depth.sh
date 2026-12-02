#!/bin/sh
# llm-hp-transfer-beyond-mup :: setting depth (proxy sweep, transfer, one scored target run).
set -eu
export ENV=depth
exec bash "${TASKKIT_TASK_DIR:?}/scripts/_run.sh"
