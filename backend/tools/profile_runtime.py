"""Report RSS at the same phases used by the deployment checklist."""

import argparse
import resource
import time
from pathlib import Path

import numpy as np

from app.image_validator import ImageValidator
from app.model_loader import ModelRegistry


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("weights"))
    parser.add_argument("--validator-tflite", type=Path)
    args = parser.parse_args()
    print(f"startup_peak_mb={rss_mb()}")
    registry = ModelRegistry(args.model_dir, inference_format="tflite")
    started = time.perf_counter()
    registry.load_all()
    print(f"model_startup_seconds={time.perf_counter() - started:.3f} model_startup_peak_mb={rss_mb()}")
    batch = np.random.default_rng(2026).random((1, 150, 150, 3), dtype=np.float32)
    for model_id in registry.models:
        started = time.perf_counter()
        registry.get(model_id)(batch, training=False)
        print(f"prediction_{model_id}_ms={(time.perf_counter() - started) * 1000:.2f} prediction_{model_id}_peak_mb={rss_mb()}")
    if args.validator_tflite:
        validator = ImageValidator(model_dir=args.validator_tflite.parent, tflite_filename=args.validator_tflite.name)
        started = time.perf_counter()
        validator.load()
        print(f"validator_startup_seconds={time.perf_counter() - started:.3f} validator_startup_peak_mb={rss_mb()}")
        print("validator_prediction_requires_image_bytes=true")
    else:
        print("validator_status=not_measured (validator TFLite artifact not supplied)")


if __name__ == "__main__":
    main()
