#!/usr/bin/env bash
# Offline end-to-end demo: baseline -> reference window -> evaluate -> demo agent.
set -e
export PYTHONPATH=src
export DRIFTWATCH_ARTIFACTS_DIR="${DRIFTWATCH_ARTIFACTS_DIR:-./artifacts}"
export HF_HUB_OFFLINE=1
python -m driftwatch.cli train-baseline
python -m driftwatch.cli build-reference --fast
python -m driftwatch.cli evaluate --fast
echo "--- agent on induced drift windows ---"
python -m driftwatch.cli demo-agent --fast
