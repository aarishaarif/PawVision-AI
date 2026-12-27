"""Create float32 TFLite artifacts from the preserved Keras models.

Run this in a conversion environment with TensorFlow and the validator's
ImageNet weights available. The generated files can then be uploaded to the
same Hugging Face repository as the original .keras files.
"""

import argparse
import json
from pathlib import Path

import tensorflow as tf


def convert(source: Path, destination: Path) -> None:
    model = tf.keras.models.load_model(source, compile=False)
    model.trainable = False
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    # Do not enable Optimize.DEFAULT here: dynamic-range quantization changed
    # task-model probabilities enough to be behaviorally unsafe without a
    # labeled validation set. Float32 is still much smaller than .keras.
    destination.write_bytes(converter.convert())
    print(f"wrote {destination} ({destination.stat().st_size} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser()
    repo_weights = Path(__file__).resolve().parents[2] / "weights"
    parser.add_argument("--weights", type=Path, default=repo_weights)
    parser.add_argument("--output", type=Path, default=repo_weights)
    parser.add_argument("--validator-weights", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    convert(args.weights / "best_model.keras", args.output / "best_model.tflite")
    convert(args.weights / "best_mobilenet.keras", args.output / "best_mobilenet.tflite")
    if args.validator_weights:
        from tensorflow.keras.applications import MobileNetV2
        from tensorflow.keras.applications import imagenet_utils

        validator = MobileNetV2(weights=str(args.validator_weights), include_top=True, input_shape=(224, 224, 3), classifier_activation="softmax")
        validator.trainable = False
        destination = args.output / "validator_mobilenet_v2.tflite"
        converter = tf.lite.TFLiteConverter.from_keras_model(validator)
        destination.write_bytes(converter.convert())
        # Force the standard class index to be materialized by Keras so the
        # production validator can run without TensorFlow or a network call.
        imagenet_utils.decode_predictions(tf.zeros((1, 1000), dtype=tf.float32).numpy(), top=1)
        if imagenet_utils.CLASS_INDEX:
            (args.output / "imagenet_class_index.json").write_text(json.dumps(imagenet_utils.CLASS_INDEX, indent=2))
        print(f"wrote {destination} ({destination.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
