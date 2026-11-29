import argparse
import json
import random
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from detector import MotorDetector
from event_features import augmented_copies, features_from_event
from events import PATTERN, SR, stitch_sessions, to_model_rate
from model_utils import features_from_spectrogram, spectrogram_from_audio
from status_mapping import LABEL_TO_STATUS
from train_events import make_classifier

HERE = Path(__file__).resolve().parent
CLASSES = ["felm4", "korrm4", "medm8", "utanm8"]
FOLDS, THRESHOLD, LOOK_AFTER = 4, 0.7, 0.75


def spans(audio, rate):
    det, out, step = MotorDetector(rate), [], int(0.1 * rate)
    for i in range(0, len(audio), step):
        for e in det.process(audio[i:i + step]):
            end = min(i + step, len(audio)) / rate
            out.append((end - e["seconds"], end, e))
    for e in det.flush():
        out.append((len(audio) / rate - e["seconds"], len(audio) / rate, e))
    return out


def window_features(audio16):
    import librosa
    y = librosa.util.fix_length(audio16, size=SR * 2)
    spec = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, n_mels=64)
    db = librosa.power_to_db(spec, ref=np.max)
    return features_from_spectrogram(np.clip((db + 80.0) / 80.0, 0, 1).astype(np.float32))


def load_units(data):
    units = []
    for c in CLASSES:
        for sid, (x, r) in sorted(stitch_sessions(data, c).items()):
            found = spans(x, r)
            if c == "felm4":
                for k, idx in enumerate(np.array_split(np.arange(len(found)), FOLDS)):
                    a = 0.0 if k == 0 else (found[idx[0] - 1][1] + found[idx[0]][0]) / 2
                    b = len(x) / r if k == FOLDS - 1 else (found[idx[-1]][1] + found[idx[-1] + 1][0]) / 2
                    units.append((c, f"{sid}_part{k}", sid, x[int(a * r):int(b * r)], r,
                                  [(found[j][0] - a, found[j][1] - a) for j in idx], (a, b)))
            elif found:   # sessions without an event are incomplete recordings: no reliable truth
                s, e, _ = max(found, key=lambda f: f[1] - f[0])
                units.append((c, sid, sid, x, r, [(s, e)], None))
    return units


def original_training_rows(data, train_units):
    allowed = {(u[0], u[2]): [] for u in train_units}
    for u in train_units:
        if u[6]:
            allowed[(u[0], u[2])].append(u[6])
    X, y = [], []
    for c in CLASSES:
        for path in sorted((data / c).glob("*.wav")):
            m = PATTERN.search(path.stem)
            sid, idx = m.group(1), int(m.group(2))
            key = (c, sid)
            if c == "felm4":
                parts = allowed.get(key, [])
                start = (idx - 1) * 0.5
                if not any(a <= start and start + 2 <= b for a, b in parts):
                    continue
            elif key not in allowed and (c, sid) in TEST_SESSIONS:
                continue
            X.append(features_from_spectrogram(spectrogram_from_audio(path)))
            y.append(c)
    return np.array(X), np.array(y)


def build_stream(units, room):
    parts, truth, t = [], [], 0.0
    for c, uid, sid, x, r, tr, _ in units:
        parts.append(np.zeros(2 * r, np.float32)); t += 2.0
        parts.append(x.astype(np.float32)); truth += [(c, uid, t + s, t + e) for s, e in tr]; t += len(x) / r
    parts.append(np.zeros(2 * r, np.float32))
    stream = np.concatenate(parts)
    noise = np.tile(room, len(stream) // len(room) + 1)[: len(stream)]
    return (stream + noise).astype(np.float32), truth, r


def run_original(stream, rate, model):
    s16 = to_model_rate(stream, rate)
    times, labels = [], []
    starts = range(0, len(s16) - 2 * SR + 1, SR // 2)
    X = np.array([window_features(s16[i:i + 2 * SR]) for i in starts])
    for i, p in zip(starts, model.predict(X)):
        times.append(i / SR + 2.0); labels.append(p)
    times = np.array(times)
    return lambda t: labels[max(0, np.searchsorted(times, t, side="right") - 1)]


def run_improved(stream, rate, model):
    out = []
    for s, e, ev in spans(stream, rate):
        p = model.predict_proba(features_from_event(to_model_rate(ev["audio"], rate))[None])[0]
        b = int(p.argmax())
        out.append((s, e, model.classes_[b] if p[b] >= THRESHOLD else "uncertain"))
    return out


def score(answers):
    st = lambda l: LABEL_TO_STATUS.get(l, l)   # noqa: E731
    n = len(answers)
    faults = [(t, a) for t, a in answers if st(t) != "normal"]
    oks = [(t, a) for t, a in answers if st(t) == "normal"]
    per = {c: float(np.mean([a == t for t, a in answers if t == c])) for c in CLASSES}
    return {
        "screws": n,
        "correct": float(np.mean([a == t for t, a in answers])),
        "status_correct": float(np.mean([st(a) == st(t) for t, a in answers])),
        "uncertain": float(np.mean([a == "uncertain" for _, a in answers])),
        "not_found": float(np.mean([a == "missed" for _, a in answers])),
        "missed_faults": float(np.mean([st(a) == "normal" for _, a in faults])),
        "false_alarms": float(np.mean([st(a) in ("fault1", "fault2") for _, a in oks])),
        "correct_per_class": per,
    }


def main():
    global TEST_SESSIONS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE.parent / "audio_augmentation" / "audio_samples")
    parser.add_argument("--room", type=Path, help="class folder with room-sound-only sampler clips")
    parser.add_argument("--output", type=Path, default=HERE / "artifacts")
    args = parser.parse_args()

    units = load_units(args.data)
    if args.room:
        room = list(stitch_sessions(args.room.parent, args.room.name).values())[0][0]
        room = room[len(room) // 2:]
    else:
        room = (np.random.default_rng(0).normal(0, 1, 48000 * 5) * 10 ** (-60 / 20)).astype(np.float32)
    print(f"{len(units)} test units: {dict(Counter(u[0] for u in units))}", flush=True)

    # features of the improved model, per unit: events + modified copies
    rng = np.random.default_rng(1)
    ev_rows = {}
    for u in units:
        c, uid, sid, x, r, tr, _ = u
        rows = []
        for s, e, ev in spans(x, r):
            a = to_model_rate(ev["audio"], r)
            rows += [features_from_event(v) for v in [a] + augmented_copies(a, 4, rng)]
        ev_rows[uid] = rows

    systems = ["original (ExtraTrees, 2 s windows)", "improved ExtraTrees", "improved LogisticRegression"]
    answers = {s: [] for s in systems}
    extra = Counter()
    by_class = {c: [u for u in units if u[0] == c] for c in CLASSES}
    shuffler = random.Random(0)
    for c in by_class:
        shuffler.shuffle(by_class[c])
    for fold in range(FOLDS):
        test = [u for c in CLASSES for k, u in enumerate(by_class[c]) if k % FOLDS == fold]
        train = [u for u in units if u not in test]
        TEST_SESSIONS = {(u[0], u[2]) for u in test if u[0] != "felm4"}
        Xo, yo = original_training_rows(args.data, train)
        models = {systems[0]: ExtraTreesClassifier(n_estimators=160, min_samples_leaf=2, class_weight="balanced",
                                                   random_state=0, n_jobs=-1).fit(Xo, yo)}
        for name, kind in ((systems[1], "ExtraTrees"), (systems[2], "LogisticRegression")):
            X = [f for u in train for f in ev_rows[u[1]]]
            y = [u[0] for u in train for _ in ev_rows[u[1]]]
            models[name] = make_classifier(kind).fit(np.array(X), np.array(y))
        order = test[:]
        random.Random(fold).shuffle(order)
        stream, truth, rate = build_stream(order, room)
        at = run_original(stream, rate, models[systems[0]])
        answers[systems[0]] += [(c, at(e + LOOK_AFTER)) for c, _, s, e in truth]
        for name in systems[1:]:
            found, used = run_improved(stream, rate, models[name]), set()
            for c, _, s, e in truth:
                best = max(((min(e, b) - max(s, a), k) for k, (a, b, _) in enumerate(found)), default=(0, None))
                if best[0] > 0.2:
                    answers[name].append((c, found[best[1]][2])); used.add(best[1])
                else:
                    answers[name].append((c, "missed"))
            extra[name] += len(found) - len(used)
        print(f"fold {fold + 1}/{FOLDS} done", flush=True)

    results = {"date": str(date.today()), "data_source": str(args.data), "room": str(args.room),
               "threshold": THRESHOLD, "look_after_seconds": LOOK_AFTER, "folds": FOLDS,
               "results": {s: {**score(a), "extra_events": extra.get(s, 0)} for s, a in answers.items()}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "performance.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in results["results"].items():
        print(f"{k:36s} correct {v['correct']:.3f}  status {v['status_correct']:.3f}  uncertain {v['uncertain']:.3f}  "
              f"missed faults {v['missed_faults']:.3f}  false alarms {v['false_alarms']:.3f}  not found {v['not_found']:.3f}  "
              f"extra {v['extra_events']}")
    (args.output / "performance.md").write_text(write_report(results), encoding="utf-8")
    print("Saved", args.output / "performance.json", "and", args.output / "performance.md")


def write_report(results):
    r = results["results"]
    rows = [("correct", "Correct class"), ("status_correct", "Correct status (normal / fault1 / fault2)"),
            ("uncertain", "Uncertain"), ("missed_faults", "Missed faults (fault shown as normal)"),
            ("false_alarms", "False alarms (OK shown as fault)"), ("not_found", "Screw not found")]
    systems = list(r)
    lines = [f"# Model performance ({results['date']})", "",
             "Generated by `ai/evaluate.py`. Each screw is scored on what the UI would show "
             f"{results['look_after_seconds']} s after the screwing stops, on recording sessions the model "
             f"was **not** trained on ({results['folds']}-fold, by session; felm4 = its one recording split "
             "into 4 consecutive parts). The held-out sessions are played one after another with 2 s "
             "of room sound between them.", "",
             f"Screws tested per column: {next(iter(r.values()))['screws']}. Improved models answer "
             f"'uncertain' below {results['threshold']} confidence; the original model has no threshold.", ""]
    lines += ["## Results", "", "| | " + " | ".join(systems) + " |", "|---|" + "---:|" * len(systems)]
    for key, label in rows:
        lines.append(f"| {label} | " + " | ".join(f"{r[s][key]:.1%}" for s in systems) + " |")
    lines.append("| Extra events (no screw) | " + " | ".join(str(r[s]["extra_events"]) for s in systems) + " |")
    for c in CLASSES:
        lines.append(f"| Correct {c} | " + " | ".join(f"{r[s]['correct_per_class'][c]:.0%}" for s in systems) + " |")
    lines.append("")
    lines += ["## What the systems are", "",
              "- **original**: `model_utils.py` features (8×9 time grid + band/time statistics) on 2 s windows "
              "every 0.5 s, ExtraTrees (160 trees), status updated for every window. "
              "Trained on the sampler's 2 s clips.",
              "- **improved**: `detector.py` finds each screwing action (2–7.5 kHz level), "
              "`event_features.py` (per mel band: mean, std, first 0.5 s, last 0.5 s, frame-to-frame change), "
              "one prediction per event, threshold 0.7. 4 modified copies per training event "
              "(start/end trimmed slightly).", "",
              "## Caveats", "",
              "- All recordings come from one microphone in one room. A different microphone, position or "
              "room changes the sound; test on real recordings from the workstation before relying on it.",
              "- felm4 has 4 test units, all from one recording: its numbers say little.",
              "- 4 sessions that start with the motor already running are not used as test screws "
              "(no reliable truth); the original model still trains on their clips, as train_model.py does.",
              ""]
    return "\n".join(lines)


TEST_SESSIONS = set()

if __name__ == "__main__":
    main()
