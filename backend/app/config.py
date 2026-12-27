from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "PawVision AI API"
    environment: str = "development"
    model_dir: Path = Path(__file__).resolve().parents[2] / "weights"
    hf_repo_id: str = "ArishaArif123/pawvision-ai-models"
    hf_revision: str = "main"
    hf_token: str | None = None
    inference_format: str = "auto"
    validator_tflite_filename: str = "validator_mobilenet_v2.tflite"
    validator_labels_filename: str = "imagenet_class_index.json"
    validator_labels_path: str | None = None
    validator_inference_format: str = "auto"
    allowed_origins: str = "http://localhost:5173,http://localhost:4173"
    max_upload_bytes: int = 10 * 1024 * 1024
    log_level: str = "INFO"
    validator_weights_path: str | None = None
    validator_min_relevant_probability: float = 0.20
    validator_min_margin: float = 0.05
    validator_top_k: int = 5

    model_config = SettingsConfigDict(env_file=".env", env_prefix="PAWVISION_", extra="ignore")

    @property
    def origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
