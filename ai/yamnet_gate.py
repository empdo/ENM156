"""Second check on an event found by loudness (detector.py): is it really the screwdriver?

The detector starts an event on loudness in 2-7.5 kHz alone, so loud speech, a dropped
tool or another machine also becomes an event. YAMNet (Google's pretrained AudioSet model,
521 sound classes) tells us what kind of sound the event is. An event is only passed on to
the screw classifier if YAMNet hears one of the classes our own recordings get
(artifacts/yamnet_classes.json, made by yamnet_survey.py), e.g. "Power tool" or "Drill".

YAMNet runs as a TFLite model (ai-edge-litert), which also works on the Raspberry Pi.
It needs 16 kHz mono audio and looks at 0.975 s windows; an event is cut into windows
with a 0.48 s hop and every window's scores are kept.
"""
import csv
import json
import urllib.request
from pathlib import Path

import numpy as np

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
MODEL_FILE = ARTIFACTS / "yamnet" / "yamnet.tflite"
CLASS_MAP_FILE = ARTIFACTS / "yamnet" / "yamnet_class_map.csv"
CLASSES_FILE = ARTIFACTS / "yamnet_classes.json"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/latest/yamnet.tflite"
CLASS_MAP_URL = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"

SR = 16000
WINDOW = 15600   # 0.975 s, the model's fixed input
HOP = 7680       # 0.48 s


def download_model():
    """Fetch the YAMNet model and class names (once) into artifacts/yamnet/."""
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    for url, path in ((MODEL_URL, MODEL_FILE), (CLASS_MAP_URL, CLASS_MAP_FILE)):
        if not path.exists():
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, path)


class Yamnet:
    def __init__(self, model_file=MODEL_FILE, class_map_file=CLASS_MAP_FILE):
        from ai_edge_litert.interpreter import Interpreter

        if not Path(model_file).exists():
            download_model()
        self._interpreter = Interpreter(model_path=str(model_file))
        self._interpreter.allocate_tensors()
        self._input = self._interpreter.get_input_details()[0]["index"]
        self._output = self._interpreter.get_output_details()[0]["index"]
        with open(class_map_file, newline="") as f:
            self.class_names = [row["display_name"] for row in csv.DictReader(f)]

    def window_scores(self, audio):
        """Scores (windows x 521) for 16 kHz mono float audio."""
        audio = np.asarray(audio, dtype=np.float32)
        if len(audio) < WINDOW:
            audio = np.pad(audio, (0, WINDOW - len(audio)))
        starts = range(0, len(audio) - WINDOW + 1, HOP)
        out = []
        for start in starts:
            self._interpreter.set_tensor(self._input, audio[start:start + WINDOW])
            self._interpreter.invoke()
            out.append(self._interpreter.get_tensor(self._output)[0].copy())
        return np.array(out)

    def top(self, scores, k=5):
        """[(class name, score)] of the k highest scores in a 1-D score vector."""
        best = np.argsort(scores)[::-1][:k]
        return [(self.class_names[i], float(scores[i])) for i in best]


class YamnetGate:
    """Lets an event through when, in any window, one of the allowed classes scores >= threshold."""

    def __init__(self, classes_file=CLASSES_FILE, yamnet=None):
        saved = json.loads(Path(classes_file).read_text())
        self.allowed = list(saved["classes"])
        self.threshold = float(saved["threshold"])
        self.yamnet = yamnet or Yamnet()
        self._index = [self.yamnet.class_names.index(name) for name in self.allowed]

    def check(self, audio):
        """audio: 16 kHz mono event. Returns {"passed", "matched", "score", "heard"}."""
        scores = self.yamnet.window_scores(audio)
        allowed = scores[:, self._index].max(axis=0)   # best window per allowed class
        best = int(allowed.argmax())
        return {"passed": bool(allowed[best] >= self.threshold),
                "matched": self.allowed[best], "score": float(allowed[best]),
                "heard": self.yamnet.top(scores.mean(axis=0), 3)}
