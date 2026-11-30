import sys
import queue
from pathlib import Path

import joblib
import numpy as np
import sounddevice as sd

ROOT = Path(__file__).resolve().parent.parent
AI_DIR = ROOT / "ai"
UI_DIR = ROOT / "UI"
sys.path.insert(0, str(AI_DIR))
sys.path.insert(0, str(UI_DIR))

from detector import MotorDetector
from event_features import features_from_event
from events import to_model_rate
from status_mapping import STATUS_NAMES, interpret_prediction
from pi_server import StatusServer

RATE = 16000
BLOCKSIZE = 1600          # 0.1 sekunder
def find_blue_snowball():
    for index, device in enumerate(sd.query_devices()):
        name = str(device["name"])
        if device["max_input_channels"] > 0 and "snowball" in name.lower():
            print(f"Mikrofon hittad: {name}")
            return index

    raise RuntimeError(
        "Blue Snowball hittades inte. Kontrollera att mikrofonen ar inkopplad."
    )

DEVICE = find_blue_snowball()

audio_queue = queue.Queue(maxsize=100)

saved = joblib.load(AI_DIR / "artifacts" / "event_model.joblib")
model = saved["model"]
threshold = float(saved["threshold"])

detector = MotorDetector(RATE)

print("Värmer upp AI...")
_dummy = np.zeros(RATE, dtype=np.float32)
model.predict_proba(features_from_event(_dummy)[None])
print("AI redo.")

server = StatusServer(port=8765)
server.start()
server.set_status("idle", "Väntar på ljud")


def audio_callback(indata, frames, time_info, status):
    if status:
        print("Ljudvarning:", status)

    try:
        audio_queue.put_nowait(indata[:, 0].copy())
    except queue.Full:
        print("VARNING: ljudkön är full")


def classify_event(audio):
    audio16 = to_model_rate(audio, RATE)
    features = features_from_event(audio16)[None]

    probabilities = model.predict_proba(features)[0]
    best = int(np.argmax(probabilities))

    label = str(model.classes_[best])
    confidence = float(probabilities[best])

    if confidence >= threshold:
        result = interpret_prediction(label)
    else:
        result = {
            "label": label,
            "status": "uncertain",
            "meaning": STATUS_NAMES["uncertain"],
        }

    print(
        f"{result['status']} | "
        f"{result['meaning']} | "
        f"{label} | "
        f"{confidence:.1%}"
    )
    server.set_status(result["status"], result["meaning"])


print("Live AI startad")
print("Blue Snowball lyssnar...")
print("Låt rummet vara ganska tyst första 3 sekunderna.")
print("Ctrl+C avslutar.\n")

try:
    with sd.InputStream(
        device=DEVICE,
        samplerate=RATE,
        channels=1,
        dtype="float32",
        blocksize=BLOCKSIZE,
        callback=audio_callback,
        latency="high",
    ):
        while True:
            chunk = audio_queue.get()

            for event in detector.process(chunk):
                classify_event(event["audio"])

except KeyboardInterrupt:
    server.stop()
    print("\nLive AI avslutad.")
