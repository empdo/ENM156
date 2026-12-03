#!/usr/bin/env bash
# Set up, retrain and test the screwdriver model. Works on a PC and on the Raspberry Pi.
#
#   ./ai/run.sh setup                    create .venv and install everything (run once)
#   ./ai/run.sh train                    retrain the event model from audio_augmentation/audio_samples
#   ./ai/run.sh yamnet                   choose which YAMNet sounds count as the screwdriver
#   ./ai/run.sh predict rec.wav          judge every screwing action in a wav file (--no-yamnet: skip the check)
#   ./ai/run.sh live                     listen to the Blue Snowball and show results in the UI (--no-yamnet)
#   ./ai/run.sh evaluate --room DIR      compare the old and new model -> ai/artifacts/performance.md
#   ./ai/run.sh test                     check the status mapping
#
# Another venv can be used with VENV=/path/to/venv ./ai/run.sh ...
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VENV:-$ROOT/.venv}"
PY="$VENV/bin/python"
export PYTHONUNBUFFERED=1   # print each result immediately (also into logs / systemd)
cd "$ROOT"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

need_venv() {
    if [[ ! -x "$PY" ]]; then
        echo "No environment in $VENV. Run first:  ./ai/run.sh setup" >&2
        exit 1
    fi
}

need_model() {
    if [[ ! -f ai/artifacts/event_model.joblib ]]; then
        echo "No trained model (ai/artifacts/event_model.joblib). Run first:  ./ai/run.sh train" >&2
        exit 1
    fi
}

cmd="${1:-help}"
shift || true
case "$cmd" in
    setup)
        if [[ ! -x "$PY" ]]; then
            echo "== Creating $VENV"
            python3 -m venv "$VENV"
        fi
        echo "== Installing ai/requirements.txt"
        "$PY" -m pip install --upgrade pip >/dev/null
        "$PY" -m pip install -r ai/requirements.txt
        "$PY" -c "import ai_edge_litert, librosa, sounddevice, sklearn, soundfile, websockets; print('OK: environment ready (scikit-learn', sklearn.__version__ + ')')"
        echo "== Downloading YAMNet"
        (cd ai && "$PY" -c "import yamnet_gate; yamnet_gate.download_model()")
        echo "Next:  ./ai/run.sh train   (a model saved with another scikit-learn version may not load)"
        ;;
    train)
        need_venv
        "$PY" ai/train_events.py "$@"
        ;;
    yamnet)
        need_venv
        "$PY" ai/yamnet_survey.py "$@"
        ;;
    predict)
        need_venv; need_model
        [[ $# -ge 1 ]] || { echo "Usage: ./ai/run.sh predict FILE.wav" >&2; exit 1; }
        "$PY" ai/predict.py "$@"
        ;;
    live)
        need_venv; need_model
        "$PY" audio_recording/live_ai.py "$@"
        ;;
    evaluate)
        need_venv
        "$PY" ai/evaluate.py "$@"
        ;;
    test)
        need_venv
        "$PY" ai/test_status.py
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        echo "Unknown command: $cmd" >&2
        usage
        exit 1
        ;;
esac
