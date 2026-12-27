from dataclasses import dataclass
import logging
from pathlib import Path
import shutil

from .lite_runtime import LiteModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    filename: str
    architecture: str
    parameters: int
    metrics: dict[str, float]


MODEL_SPECS = {
    "custom_cnn": ModelSpec(
        "custom_cnn", "Custom CNN", "best_model.keras",
        "Three convolutional blocks with batch normalization, max pooling, dropout, and a dense sigmoid head.",
        10_906_273, {"accuracy": 0.9313, "f1_score": 0.9316, "auc": 0.9813},
    ),
    "mobilenet": ModelSpec(
        "mobilenet", "MobileNetV2", "best_mobilenet.keras",
        "ImageNet MobileNetV2 backbone with global average pooling, a dense head, and fine-tuned upper layers.",
        2_591_297, {"accuracy": 0.9650, "f1_score": 0.9645, "auc": 0.9957},
    ),
}

PRODUCTION_ARTIFACTS = frozenset({"best_model.tflite", "best_mobilenet.tflite"})


class ModelRegistry:
    def __init__(self, model_dir: Path, hf_repo_id: str = "", hf_revision: str = "main", hf_token: str | None = None, inference_format: str = "auto"):
        self.model_dir = model_dir
        self.hf_repo_id, self.hf_revision, self.hf_token = hf_repo_id, hf_revision, hf_token
        self.inference_format = inference_format.lower()
        self.models = {}
        self.load_errors: dict[str, str] = {}

    def _download(self, filename: str) -> Path:
        if filename not in PRODUCTION_ARTIFACTS:
            raise ValueError(f"Refusing to download non-production artifact: {filename}")
        path = self.model_dir / filename
        if path.exists():
            return path
        if not self.hf_repo_id:
            raise FileNotFoundError(f"Model file not found: {path}")
        try:
            from huggingface_hub import hf_hub_download
            downloaded = hf_hub_download(self.hf_repo_id, filename, revision=self.hf_revision, token=self.hf_token or None)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(downloaded, path)
            return path
        except Exception as exc:
            raise RuntimeError(f"Unable to download {filename} from Hugging Face Hub") from exc

    def _ensure_model_file(self, spec: ModelSpec) -> tuple[Path, str]:
        tflite_name = spec.filename.replace(".keras", ".tflite")
        if self.inference_format in {"tflite", "auto"}:
            try:
                return self._download(tflite_name), "tflite"
            except (FileNotFoundError, RuntimeError):
                if self.inference_format == "tflite":
                    raise
        local_keras = self.model_dir / spec.filename
        if local_keras.exists():
            return local_keras, "keras"
        raise FileNotFoundError(f"Production artifact not found: {tflite_name}")

    def load_all(self) -> None:
        for model_id, spec in MODEL_SPECS.items():
            try:
                path, fmt = self._ensure_model_file(spec)
                if fmt == "tflite":
                    self.models[model_id] = LiteModel(path)
                else:
                    import tensorflow as tf
                    self.models[model_id] = tf.keras.models.load_model(path, compile=False)
                    self.models[model_id].trainable = False
                logger.info("Loaded model=%s format=%s path=%s", model_id, fmt, path)
            except Exception as exc:
                self.load_errors[model_id] = str(exc)
                logger.exception("Could not load model=%s", model_id)

    @property
    def ready(self) -> bool:
        return len(self.models) == len(MODEL_SPECS)

    def get(self, model_id: str):
        if model_id not in self.models:
            raise KeyError(model_id)
        return self.models[model_id]
