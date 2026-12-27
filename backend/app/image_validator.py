"""Independent ImageNet-based gate for unrelated or unclear uploads."""

from dataclasses import dataclass
from io import BytesIO
import json
import logging
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

INVALID_CAT_DOG_MESSAGE = "Invalid image. Please upload a clear image of a cat or dog."
VALIDATOR_IMAGE_SIZE = (224, 224)
IMAGENET_LABEL_COUNT = 1000
DOMESTIC_DOG_IDS = frozenset(range(151, 269))
DOMESTIC_CAT_IDS = frozenset(range(281, 286))
VALIDATOR_ARTIFACTS = frozenset({"validator_mobilenet_v2.tflite", "imagenet_class_index.json"})

DOMESTIC_CAT_NAMES = frozenset({"tabby", "tiger cat", "persian cat", "siamese cat", "egyptian cat"})
DOMESTIC_DOG_NAMES = frozenset({
    "chihuahua", "japanese spaniel", "maltese dog", "pekinese", "shih tzu", "blenheim spaniel", "papillon", "toy terrier", "rhodesian ridgeback", "afghan hound", "basset", "beagle", "bloodhound", "bluetick", "black and tan coonhound", "walker hound", "english foxhound", "redbone", "borzoi", "irish wolfhound", "italian greyhound", "whippet", "ibizan hound", "norwegian elkhound", "otterhound", "saluki", "scottish deerhound", "weimaraner", "staffordshire bullterrier", "american staffordshire terrier", "bedlington terrier", "border terrier", "kerry blue terrier", "irish terrier", "norfolk terrier", "norwich terrier", "yorkshire terrier", "wire haired fox terrier", "lakeland terrier", "sealyham terrier", "airedale", "cairn", "australian terrier", "dandie dinmont", "boston bull", "miniature schnauzer", "giant schnauzer", "standard schnauzer", "scotch terrier", "tibetan terrier", "silky terrier", "soft coated wheaten terrier", "west highland white terrier", "lhasa", "flat coated retriever", "curly coated retriever", "golden retriever", "labrador retriever", "chesapeake bay retriever", "german short haired pointer", "vizsla", "english setter", "irish setter", "gordon setter", "brittany spaniel", "clumber", "english springer", "welsh springer spaniel", "cocker spaniel", "sussex spaniel", "irish water spaniel", "kuvasz", "schipperke", "groenendael", "malinois", "briard", "kelpie", "komondor", "old english sheepdog", "shetland sheepdog", "collie", "border collie", "bouvier des flandres", "rottweiler", "german shepherd", "doberman", "miniature pinscher", "greater swiss mountain dog", "bernese mountain dog", "appenzeller", "entlebucher", "boxer", "bull mastiff", "tibetan mastiff", "french bulldog", "great dane", "saint bernard", "eskimo dog", "malamute", "siberian husky", "dalmatian", "affenpinscher", "basenji", "pug", "leonberg", "newfoundland", "great pyrenees", "samoyed", "pomeranian", "chow", "keeshond", "brabancon griffon", "pembroke", "cardigan", "toy poodle", "miniature poodle", "standard poodle", "mexican hairless",
})


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    reason: str
    relevant_probability: float
    top_relevant_probability: float
    top_other_probability: float
    top_label: str


def normalize_label(label: str) -> str:
    return re.sub(r"\s+", " ", label.replace("_", " ").replace("-", " ").strip().lower())


def _class_id(value: str | int | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def category_kind(label: str, class_id: str | int | None = None) -> str | None:
    """Return a category only for exact domestic ImageNet classes."""
    index = _class_id(class_id) if class_id is not None else _class_id(label)
    normalized = normalize_label(label)
    if index in DOMESTIC_CAT_IDS or normalized in DOMESTIC_CAT_NAMES:
        return "cat"
    if index in DOMESTIC_DOG_IDS or normalized in DOMESTIC_DOG_NAMES:
        return "dog"
    return None


def evaluate_decoded_predictions(decoded: list[tuple[str, str, float]], min_relevant_probability: float = 0.20, min_margin: float = 0.05) -> ValidationResult:
    relevant = [(class_id, label, float(score), category_kind(label, class_id)) for class_id, label, score in decoded]
    relevant_scores = [score for _, _, score, kind in relevant if kind in {"cat", "dog"}]
    other_scores = [score for _, _, score, kind in relevant if kind not in {"cat", "dog"}]
    relevant_probability = float(sum(relevant_scores))
    top_relevant = float(max(relevant_scores, default=0.0))
    top_other = float(max(other_scores, default=0.0))
    top_label = normalize_label(decoded[0][1]) if decoded else "unknown"
    accepted = bool(top_relevant >= min_relevant_probability and top_relevant - top_other >= min_margin)
    reason = "accepted" if accepted else ("uncertain" if top_relevant > 0 else "unrelated")
    return ValidationResult(accepted, reason, relevant_probability, top_relevant, top_other, top_label)


class ImageValidator:
    def __init__(self, weights_path: Path | None = None, min_relevant_probability: float = 0.20, min_margin: float = 0.05, top_k: int = 5, model_dir: Path | None = None, hf_repo_id: str = "", hf_revision: str = "main", hf_token: str | None = None, tflite_filename: str = "validator_mobilenet_v2.tflite", labels_path: str | None = None, inference_format: str = "auto", labels_filename: str = "imagenet_class_index.json"):
        self.weights_path = weights_path
        self.min_relevant_probability = min_relevant_probability
        self.min_margin = min_margin
        self.top_k = top_k
        self.model_dir = model_dir
        self.hf_repo_id, self.hf_revision, self.hf_token = hf_repo_id, hf_revision, hf_token
        self.tflite_filename = tflite_filename
        self.labels_path = Path(labels_path) if labels_path else None
        self.labels_filename = labels_filename
        self.inference_format = inference_format.lower()
        self._labels: dict[str, list[str]] = {}
        self.model = None
        self._preprocess_input = None

    def _ensure_artifact(self, filename: str) -> Path | None:
        if filename not in VALIDATOR_ARTIFACTS:
            raise ValueError(f"Refusing to download non-production validator artifact: {filename}")
        path = self.labels_path if filename == self.labels_filename and self.labels_path else (self.model_dir / filename if self.model_dir else None)
        if path and path.exists():
            return path
        if not self.hf_repo_id or not self.model_dir:
            return None
        try:
            from huggingface_hub import hf_hub_download
            downloaded = hf_hub_download(self.hf_repo_id, filename, revision=self.hf_revision, token=self.hf_token or None)
            self.model_dir.mkdir(parents=True, exist_ok=True)
            path = self.model_dir / filename
            shutil.copyfile(downloaded, path)
            return path
        except Exception as exc:
            logger.warning("Could not download validator artifact %s: %s", filename, exc)
            return None

    def load_labels(self) -> None:
        path = self._ensure_artifact(self.labels_filename)
        if not path:
            raise FileNotFoundError(f"ImageNet label mapping not found: {self.labels_filename}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid ImageNet label mapping: {path}") from exc
        if not isinstance(raw, dict) or set(raw) != {str(i) for i in range(IMAGENET_LABEL_COUNT)}:
            raise ValueError("ImageNet label mapping must contain exactly class IDs 0 through 999.")
        labels: dict[str, list[str]] = {}
        for key, value in raw.items():
            if not isinstance(value, list) or len(value) < 2 or not all(isinstance(item, str) for item in value[:2]):
                raise ValueError(f"Invalid ImageNet label entry for class {key}.")
            labels[key] = value
        self._labels = labels

    def load(self) -> None:
        self.load_labels()
        tflite_path = self._ensure_artifact(self.tflite_filename)
        if tflite_path:
            from .lite_runtime import LiteModel
            self.model = LiteModel(tflite_path)
            self._preprocess_input = lambda array: (array.astype(np.float32) / 127.5) - 1.0
            logger.info("Loaded independent ImageNet validator with TFLite on CPU; path=%s", tflite_path)
            return
        if self.inference_format == "tflite":
            raise RuntimeError(f"Validator TFLite artifact not found: {self.tflite_filename}")
        try:
            import tensorflow as tf
            from tensorflow.keras.applications import MobileNetV2
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        except ImportError as exc:
            raise RuntimeError("TensorFlow is required to load the ImageNet validator.") from exc
        weights = str(self.weights_path) if self.weights_path else "imagenet"
        with tf.device("/CPU:0"):
            self.model = MobileNetV2(weights=weights, include_top=True, input_shape=(224, 224, 3), classifier_activation="softmax")
        self.model.trainable = False
        self._preprocess_input = preprocess_input
        logger.info("Loaded independent ImageNet validator on CPU; weights=%s", weights)

    @property
    def ready(self) -> bool:
        return self.model is not None and len(self._labels) == IMAGENET_LABEL_COUNT

    def _preprocess(self, contents: bytes) -> np.ndarray:
        try:
            with Image.open(BytesIO(contents)) as image:
                image.load()
                rgb = image.convert("RGB").resize(VALIDATOR_IMAGE_SIZE, Image.Resampling.BILINEAR)
                array = np.asarray(rgb, dtype=np.float32)
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("The uploaded file is not a valid image.") from exc
        return self._preprocess_input(np.expand_dims(array, axis=0))

    def validate(self, contents: bytes) -> ValidationResult:
        if not self.ready:
            raise RuntimeError("Image validator is not loaded.")
        probabilities = np.asarray(self.model(self._preprocess(contents), training=False)).reshape(-1)
        indices = probabilities.argsort()[-self.top_k:][::-1]
        decoded = [(str(index), self._labels[str(index)][1], float(probabilities[index])) for index in indices]
        return evaluate_decoded_predictions(decoded, self.min_relevant_probability, self.min_margin)
