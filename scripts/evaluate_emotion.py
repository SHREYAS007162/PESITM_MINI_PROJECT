"""Measure the pretrained emotion pipeline's accuracy on a labelled folder of photos.

Nothing is trained here. Each photo is read in memory, passed to analyze_face() from
services/emotion_service.py, and then discarded. Nothing is written except the optional CSV.

Expected layout: one sub-folder per emotion, named with one of the seven labels
(angry, disgust, fear, happy, neutral, sad, surprise), containing the photos:

    eval_set/
        happy/   img001.jpg  img002.jpg ...
        sad/     img003.jpg ...

Usage, from the repo root:

    python -m scripts.evaluate_emotion path/to/eval_set
    python -m scripts.evaluate_emotion path/to/eval_set --csv results.csv

Two accuracy figures are printed. The first counts only photos where the model gave a
prediction. The second counts no-face photos as wrong, which is closer to what users will see.
"""

import argparse
import csv
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

from services.emotion_service import EMOTIONS, analyze_face

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
CSV_FIELDS = ["path", "label", "prediction", "confidence", "status"]


def iter_labelled_photos(dataset_dir):
    """Yield (path, label) for photos in sub-folders named after a supported emotion."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise SystemExit(f"Dataset folder not found: {root}")

    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        label = folder.name.strip().lower()
        if label not in EMOTIONS:
            logging.warning("Skipping folder %r: not one of %s", folder.name, ", ".join(EMOTIONS))
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                yield path, label


def summarise(records):
    """Compute accuracy, per-emotion recall and a confusion table from per-photo records."""
    predicted = [r for r in records if r["status"] == "ok"]
    correct = sum(1 for r in predicted if r["prediction"] == r["label"])

    labelled_total = Counter(r["label"] for r in predicted)
    labelled_correct = Counter(r["label"] for r in predicted if r["prediction"] == r["label"])
    confusion = defaultdict(Counter)
    for r in predicted:
        confusion[r["label"]][r["prediction"]] += 1

    return {
        "photos": len(records),
        "predicted": len(predicted),
        "no_prediction": len(records) - len(predicted),
        "correct": correct,
        "accuracy_predicted": correct / len(predicted) if predicted else None,
        "accuracy_all": correct / len(records) if records else None,
        "per_emotion_recall": {
            label: labelled_correct[label] / labelled_total[label] for label in labelled_total
        },
        "confusion": {label: dict(counts) for label, counts in confusion.items()},
        "records": records,
    }


def evaluate(dataset_dir, detect_fn=None):
    """Run analyze_face() on every labelled photo and return the summary.

    `detect_fn` is passed through to analyze_face(). Leave it as None to use the pretrained
    DeepFace model. Tests pass a fake detector.
    """
    records = []
    for path, label in iter_labelled_photos(dataset_dir):
        base = {"path": str(path), "label": label}
        try:
            result = analyze_face(path.read_bytes(), detect_fn=detect_fn)
        except ValueError as exc:
            # The model gave no prediction, for example because no face was found.
            records.append({**base, "prediction": "", "confidence": "", "status": str(exc)})
            continue
        records.append({
            **base,
            "prediction": result["emotion"].lower(),
            "confidence": round(result["confidence"], 4),
            "status": "ok",
        })
    return summarise(records)


def print_summary(summary):
    print(f"Photos: {summary['photos']}")
    print(f"Predicted: {summary['predicted']}   No prediction: {summary['no_prediction']}")
    if summary["accuracy_predicted"] is None:
        print("No photos received a prediction, so accuracy cannot be computed.")
        return

    print(f"Accuracy on photos with a prediction: {summary['accuracy_predicted']:.1%}")
    print(f"Accuracy with no-face photos counted as wrong: {summary['accuracy_all']:.1%}")
    print("Recall per emotion:")
    for label in EMOTIONS:
        if label in summary["per_emotion_recall"]:
            print(f"  {label:<9} {summary['per_emotion_recall'][label]:.1%}")


def write_csv(records, path):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure pretrained emotion accuracy on labelled photos.")
    parser.add_argument("dataset_dir", help="Folder with one sub-folder per emotion label")
    parser.add_argument("--csv", help="Optional path to write one row per photo")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        summary = evaluate(args.dataset_dir)
    except RuntimeError as exc:  # DeepFace is not installed
        raise SystemExit(f"Error: {exc}")

    print_summary(summary)
    if args.csv:
        write_csv(summary["records"], args.csv)
        print(f"Per-photo results written to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
