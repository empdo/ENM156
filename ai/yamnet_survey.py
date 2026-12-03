"""Which YAMNet classes do our screwdriver recordings get? Saves the gate for yamnet_gate.py.

Every event that the detector finds in the training data is run through YAMNet. The classes
that are in the top 5 of at least --min-share of the events become the allowed classes
(minus room/speech/music classes that say nothing about the screwdriver), and the threshold
is set so that --keep of the events pass the gate.

    python3 ai/yamnet_survey.py                          -> artifacts/yamnet_classes.json
    python3 ai/yamnet_survey.py --classes "Tools" "Drill" "Power tool"   (choose by hand)

A `bakgrund` / `other` folder (speech, room, other tools) is not used to choose the classes;
the report shows how many of its events would wrongly pass.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from events import cut_events
from yamnet_gate import CLASSES_FILE, Yamnet

ROOT = Path(__file__).resolve().parent.parent
NEGATIVE = {"bakgrund", "background", "other"}
# Present in many recordings but not a sign of the screwdriver
EXCLUDE = {"Speech", "Silence", "Music", "Inside, small room", "Inside, large room or hall",
           "Inside, public space", "Outside, urban or manmade", "Outside, rural or natural",
           "Noise", "White noise", "Pink noise", "Static", "Hum", "Echo", "Reverberation"}


def gate_scores(scores, index):
    """Per event: the best window's best allowed-class score."""
    return np.array([s[:, index].max() for s in scores])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "audio_augmentation" / "audio_samples")
    parser.add_argument("--out", type=Path, default=CLASSES_FILE)
    parser.add_argument("--min-share", type=float, default=0.1, help="share of events with the class in top 5")
    parser.add_argument("--keep", type=float, default=0.98, help="share of screw events that must pass")
    parser.add_argument("--classes", nargs="+", help="allowed YAMNet classes, instead of choosing them")
    args = parser.parse_args()

    yamnet = Yamnet()
    events, _ = cut_events(args.data)
    if not events:
        raise SystemExit(f"No events found in {args.data}")
    scores = [yamnet.window_scores(e["audio"]) for e in events]
    tops = [[name for name, _ in yamnet.top(s.mean(axis=0), 5)] for s in scores]
    labels = [e["class"] for e in events]
    screw = [label not in NEGATIVE for label in labels]
    n_screw = sum(screw)

    print(f"{len(events)} events ({n_screw} screw events)\n\nMost common YAMNet top-5 classes per folder:")
    for name in sorted(set(labels)):
        counts = Counter(c for t, label in zip(tops, labels) if label == name for c in t)
        n = labels.count(name)
        print(f"  {name} ({n}): " + ", ".join(f"{c} {k / n:.0%}" for c, k in counts.most_common(6)))

    if args.classes:
        unknown = [c for c in args.classes if c not in yamnet.class_names]
        if unknown:
            raise SystemExit(f"Not YAMNet classes: {unknown}")
        allowed = list(args.classes)
    else:
        counts = Counter(c for t, s in zip(tops, screw) if s for c in t)
        allowed = [c for c, k in counts.most_common() if k >= args.min_share * n_screw and c not in EXCLUDE]
    index = [yamnet.class_names.index(c) for c in allowed]
    best = gate_scores(scores, index)
    threshold = float(np.quantile(best[screw], 1 - args.keep))

    print(f"\nAllowed classes: {', '.join(allowed)}\nThreshold: {threshold:.3f}\n\nEvents that pass the gate:")
    stats = {}
    for name in sorted(set(labels)):
        mask = np.array([label == name for label in labels])
        passed = int((best[mask] >= threshold).sum())
        stats[name] = {"events": int(mask.sum()), "passed": passed}
        print(f"  {name}: {passed}/{mask.sum()}")

    args.out.write_text(json.dumps({"classes": allowed, "threshold": threshold, "keep": args.keep,
                                    "events": stats}, ensure_ascii=False, indent=2) + "\n")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
