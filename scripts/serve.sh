#!/usr/bin/env bash
# Start the FastAPI service + Gradio dashboard (/ui).
set -e
export PYTHONPATH=src
export DRIFTWATCH_ARTIFACTS_DIR="${DRIFTWATCH_ARTIFACTS_DIR:-./artifacts}"
python -m driftwatch.cli --config configs/infer.yaml serve --ui --host 0.0.0.0 --port 8000
