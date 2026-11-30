import json
import re
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from detector import find_events

SR = 16000                       # the models work at 16 kHz
PATTERN = re.compile(r"_([0-9a-f]{8})_(\d+)")
DEFAULT_CLIP, DEFAULT_OVERLAP = 2.0, 1.5   # Robot Audio Sampler defaults


def clip_timing(data_dir, class_name, session):
    meta = data_dir.parent / f"{data_dir.name}_metadata" / class_name / f"{session}_session.json"
    clip, overlap = DEFAULT_CLIP, DEFAULT_OVERLAP
    if meta.exists():
        info = json.loads(meta.read_text())
        clip = float(info.get("requested_clip_seconds", clip))
        overlap = float(info.get("overlap_seconds", overlap))
    return clip, clip - overlap


def stitch_sessions(data_dir, class_name):
    data_dir = Path(data_dir)
    sessions = defaultdict(list)
    for path in (data_dir / class_name).glob("*.wav"):
        m = PATTERN.search(path.stem)
        session, index = (m.group(1), int(m.group(2))) if m else (path.stem, 1)
        sessions[session].append((index, path))
    out = {}
    for session, clips in sessions.items():
        clips.sort()
        _, hop = clip_timing(data_dir, class_name, session)
        audio, rate = None, None
        for index, path in clips:
            x, r = sf.read(str(path), dtype="float32", always_2d=True)
            x = x[:, 0]
            if audio is None:
                rate = r
                total = hop * (clips[-1][0] - clips[0][0]) + len(x) / r
                audio = np.zeros(int(round(total * r)) + 1, np.float32)
            start = int(round((index - clips[0][0]) * hop * rate))
            nonzero = np.flatnonzero(x)
            end = nonzero[-1] + 1 if len(nonzero) else 0   # padding zeros must not overwrite audio
            audio[start:start + end] = x[:end]
        nonzero = np.flatnonzero(audio)
        out[session] = (audio[: nonzero[-1] + 1] if len(nonzero) else audio, rate)
    return out


def to_model_rate(audio, rate):
    return audio.astype(np.float32) if rate == SR else librosa.resample(audio, orig_sr=rate, target_sr=SR)


def cut_events(data_dir, classes=None):
    data_dir = Path(data_dir)
    classes = classes or sorted(d.name for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith((".", "_")))
    events, empty = [], []
    for name in classes:
        for session, (audio, rate) in sorted(stitch_sessions(data_dir, name).items()):
            found = find_events(audio, rate)
            if not found:
                empty.append((name, session))
            for k, e in enumerate(found):
                events.append({"class": name, "session": session, "index": k,
                               "audio": to_model_rate(e["audio"], rate), "active_seconds": e["active_seconds"]})
    return events, empty
