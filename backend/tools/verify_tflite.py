"""Compare original Keras and float32 TFLite task-model outputs."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[2] / "weights")
    parser.add_argument("--probes", type=int, default=20)
    args = parser.parse_args()
    rng = np.random.default_rng(2026)
    for name in ("best_model", "best_mobilenet"):
        original = tf.keras.models.load_model(args.weights / f"{name}.keras", compile=False)
        interpreter = tf.lite.Interpreter(model_path=str(args.weights / f"{name}.tflite"), num_threads=1)
        interpreter.allocate_tensors()
        input_detail, output_detail = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
        diffs = []
        class_changes = 0
        for _ in range(args.probes):
            batch = rng.random((1, 150, 150, 3), dtype=np.float32)
            expected = float(np.asarray(original(batch, training=False)).reshape(-1)[0])
            interpreter.set_tensor(input_detail["index"], batch)
            interpreter.invoke()
            actual = float(interpreter.get_tensor(output_detail["index"]).reshape(-1)[0])
            diffs.append(abs(expected - actual))
            class_changes += int((expected >= 0.5) != (actual >= 0.5))
        print(f"{name}: max_abs_diff={max(diffs):.8g} mean_abs_diff={np.mean(diffs):.8g} class_changes={class_changes}/{args.probes}")
        if max(diffs) > 1e-4 or class_changes:
            raise SystemExit(f"{name} failed equivalence gate")


if __name__ == "__main__":
    main()
