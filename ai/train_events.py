import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from event_features import augmented_copies, features_from_event
from events import cut_events, stitch_sessions, to_model_rate
from status_mapping import LABEL_TO_STATUS

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "audio_augmentation" / "audio_samples"
REJECT = ("bakgrund", "background", "other")
THRESHOLD = 0.7


def make_classifier(kind, seed=0):
    if kind == "ExtraTrees":
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                    random_state=seed, n_jobs=-1)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))


def status_of(label):
    return LABEL_TO_STATUS.get(label, "uncertain")


def build_rows(data_dir, copies, seed):
    data_dir = Path(data_dir)
    classes = sorted(d.name for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith((".", "_")))
    screw = [c for c in classes if c not in REJECT]
    events, empty = cut_events(data_dir, screw)
    noise = []
    for c in classes:
        if c in REJECT:   # whole recordings, cut into 2 s pieces: "not the screwdriver" + noise source
            for session, (audio, rate) in sorted(stitch_sessions(data_dir, c).items()):
                a = to_model_rate(audio, rate)
                noise.append(a)
                for k, i in enumerate(range(0, len(a) - 8000, 32000)):
                    events.append({"class": c, "session": session, "index": k, "audio": a[i:i + 32000]})
    rng = np.random.default_rng(seed)
    rows = {"X": [], "y": [], "session": [], "event": [], "copy": []}
    for e in events:
        variants = [e["audio"]] + augmented_copies(e["audio"], copies, rng,
                                                   noise if e["class"] not in REJECT else ())
        for k, audio in enumerate(variants):
            rows["X"].append(features_from_event(audio))
            rows["y"].append(e["class"])
            rows["session"].append(e["session"])
            rows["event"].append(f'{e["class"]}/{e["session"]}_{e["index"]:03d}')
            rows["copy"].append(k > 0)
    return {k: np.array(v) for k, v in rows.items()}, empty


def cv_groups(rows, folds, block=5):
    groups = rows["session"].astype(object).copy()
    for c in np.unique(rows["y"]):
        idx = np.flatnonzero(rows["y"] == c)
        if len(set(rows["session"][idx])) < folds:
            order = {ev: i for i, ev in enumerate(sorted(set(rows["event"][idx])))}
            for i in idx:
                groups[i] = f'{rows["session"][i]}_b{order[rows["event"][i]] // block}'
    return groups.astype(str)


def cross_validate(rows, kind, folds=5, repeats=3):
    groups = cv_groups(rows, folds)
    orig = np.flatnonzero(~rows["copy"])
    true, pred, conf = [], [], []
    for seed in range(repeats):
        for _, te in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(
                rows["X"][orig], rows["y"][orig], groups[orig]):
            test = orig[te]
            train = ~np.isin(groups, np.unique(groups[test]))   # also drops copies of test events
            model = make_classifier(kind, seed).fit(rows["X"][train], rows["y"][train])
            p = model.predict_proba(rows["X"][test])
            true += list(rows["y"][test]); pred += list(model.classes_[p.argmax(1)]); conf += list(p.max(1))
    return np.array(true), np.array(pred), np.array(conf)


def summarise(true, pred, conf, classes, threshold=THRESHOLD):
    answered = np.where(conf >= threshold, pred, "uncertain")
    t_status = np.array([status_of(t) for t in true])
    p_status = np.array([status_of(p) if p != "uncertain" else "uncertain" for p in answered])
    faults, oks = np.isin(t_status, ["fault1", "fault2"]), t_status == "normal"
    prec, rec, _, _ = precision_recall_fscore_support(true, pred, labels=classes, zero_division=0)
    return {
        "events": int(len(true)),
        "accuracy": float(np.mean(pred == true)),
        "per_class": {c: {"precision": float(p), "recall": float(r)} for c, p, r in zip(classes, prec, rec)},
        "confusion_matrix": confusion_matrix(true, pred, labels=classes).tolist(),
        f"with_threshold_{threshold}": {
            "correct": float(np.mean(answered == true)),
            "uncertain": float(np.mean(answered == "uncertain")),
            "status_correct": float(np.mean(p_status == t_status)),
            "missed_faults": float(np.mean(np.isin(p_status[faults], ["normal"]))) if faults.any() else None,
            "false_alarms": float(np.mean(np.isin(p_status[oks], ["fault1", "fault2"]))) if oks.any() else None,
        },
        "threshold_table": [{"threshold": t, "answered": float(np.mean(conf >= t)),
                             "correct_of_answered": float(np.mean(pred[conf >= t] == true[conf >= t]))}
                            for t in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9) if (conf >= t).any()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "artifacts")
    parser.add_argument("--copies", type=int, default=4, help="modified copies per training event")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows, empty = build_rows(args.data, args.copies, args.seed)
    classes = sorted(set(rows["y"]))
    counts = {str(k): v for k, v in Counter(rows["y"][~rows["copy"]]).items()}
    print("Händelser per klass:", dict(counts))
    if empty:
        print("Sessioner utan händelse (ofullständiga, inspelningen startade mitt i):", empty)

    results = {"data_source": str(args.data), "events": dict(counts), "sessions_without_event": empty,
               "copies": args.copies, "threshold": THRESHOLD, "models": {}}
    for kind in ("ExtraTrees", "LogisticRegression"):
        true, pred, conf = cross_validate(rows, kind)
        s = summarise(true, pred, conf, classes)
        results["models"][kind] = s
        t = s[f"with_threshold_{THRESHOLD}"]
        print(f"{kind:18s} CV: rätt {s['accuracy']:.3f}  | med tröskel {THRESHOLD}: rätt {t['correct']:.3f}, "
              f"osäker {t['uncertain']:.3f}, status rätt {t['status_correct']:.3f}, "
              f"missade fel {t['missed_faults']:.3f}, falska larm {t['false_alarms']:.3f}")
    best = max(results["models"], key=lambda k: results["models"][k]["accuracy"])
    results["chosen"] = best
    print("Valde:", best)

    model = make_classifier(best, args.seed).fit(rows["X"], rows["y"])
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": list(model.classes_), "threshold": THRESHOLD,
                 "reject": [c for c in classes if c in REJECT]}, args.output / "event_model.joblib", compress=3)
    (args.output / "event_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Sparade:", args.output / "event_model.joblib", args.output / "event_metrics.json")


if __name__ == "__main__":
    main()
