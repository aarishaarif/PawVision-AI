"""Calibrate the ImageNet gate on a labeled image directory.

Expected layout:
  dataset/cats/*.jpg, dataset/dogs/*.jpg, dataset/humans/*.jpg, ...

The positive classes are cats and dogs; every other directory is negative.
This script reports the best balanced-accuracy threshold pair. It does not
change application settings automatically.
"""

from pathlib import Path
import sys

import numpy as np

from app.image_validator import ImageValidator


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
POSITIVE_DIRS = {"cat", "cats", "dog", "dogs"}


def main(root: str) -> int:
    dataset = Path(root)
    validator = ImageValidator(min_relevant_probability=0.0, min_margin=-1.0)
    validator.load()
    rows = []
    for path in sorted(dataset.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.parent.name:
            continue
        try:
            result = validator.validate(path.read_bytes())
        except Exception as exc:
            print(f"SKIP {path}: {exc}")
            continue
        expected = path.parent.name.lower() in POSITIVE_DIRS
        rows.append((result.top_relevant_probability, result.top_relevant_probability - result.top_other_probability, expected))

    if not rows:
        print("No supported images found.")
        return 2

    best = None
    for probability in np.arange(0.05, 0.81, 0.01):
        for margin in np.arange(0.00, 0.41, 0.01):
            predictions = [(score >= probability and gap >= margin) for score, gap, _ in rows]
            positives = [expected for _, _, expected in rows]
            tp = sum(pred and expected for pred, expected in zip(predictions, positives))
            tn = sum(not pred and not expected for pred, expected in zip(predictions, positives))
            p = sum(positives) or 1
            n = len(positives) - sum(positives) or 1
            balanced_accuracy = ((tp / p) + (tn / n)) / 2
            candidate = (balanced_accuracy, float(probability), float(margin))
            if best is None or candidate > best:
                best = candidate

    assert best is not None
    print(f"Images evaluated: {len(rows)}")
    print(f"Best balanced accuracy: {best[0]:.4f}")
    print(f"Recommended PAWVISION_VALIDATOR_MIN_RELEVANT_PROBABILITY={best[1]:.2f}")
    print(f"Recommended PAWVISION_VALIDATOR_MIN_MARGIN={best[2]:.2f}")
    print("Review false accepts and false rejects before copying these values into .env.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python tools/calibrate_validator.py path/to/labeled_images")
    raise SystemExit(main(sys.argv[1]))
