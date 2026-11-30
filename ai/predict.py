import argparse
import json
from pathlib import Path

import joblib
import soundfile as sf

from detector import find_events
from event_features import features_from_event
from events import to_model_rate
from model_utils import predict_file
from status_mapping import STATUS_NAMES, interpret_prediction

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def predict_events(model_file, audio_file):
    saved = joblib.load(model_file)
    model, threshold = saved["model"], saved["threshold"]
    audio, rate = sf.read(str(audio_file), dtype="float32", always_2d=True)
    audio = audio[:, 0]
    events = find_events(audio, rate) or [{"audio": audio, "active_seconds": len(audio) / rate}]
    out = []
    for e in events:
        p = model.predict_proba(features_from_event(to_model_rate(e["audio"], rate))[None])[0]
        best = int(p.argmax())
        label = str(model.classes_[best])
        result = interpret_prediction(label) if p[best] >= threshold else \
            {"label": label, "status": "uncertain", "meaning": STATUS_NAMES["uncertain"]}
        out.append({"prediction": label, "confidence": float(p[best]), "active_seconds": e["active_seconds"],
                    "scores": {str(c): float(s) for c, s in zip(model.classes_, p)}, **result})
    return out


def main():
    parser = argparse.ArgumentParser(description="Klassificera WAV och tolka OK/FEL/OSÄKER")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", type=Path, help="default: artifacts/event_model.joblib "
                                                    "(or artifacts/model.joblib with --legacy)")
    parser.add_argument("--legacy", action="store_true", help="the original 2 s clip model")
    args = parser.parse_args()
    if args.legacy:
        result = predict_file(args.model or ARTIFACTS / "model.joblib", args.audio)
        result.update(interpret_prediction(result["prediction"]))
    else:
        result = predict_events(args.model or ARTIFACTS / "event_model.joblib", args.audio)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
