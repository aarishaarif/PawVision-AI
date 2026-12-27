from typing import Literal

from pydantic import BaseModel, Field


ModelName = Literal["custom_cnn", "mobilenet"]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    validator_loaded: bool = False
    available_models: list[str]
    memory_rss_mb: float | None = None


class ModelInfo(BaseModel):
    id: ModelName
    name: str
    input_dimensions: list[int]
    architecture: str
    parameters: int | None = None
    metrics: dict[str, float] | None = None


class Prediction(BaseModel):
    predicted_class: Literal["Cat", "Dog"]
    confidence: float = Field(ge=0, le=1)
    cat_probability: float = Field(ge=0, le=1)
    dog_probability: float = Field(ge=0, le=1)
    model: ModelName
    inference_time_ms: float = Field(ge=0)


class CompareResponse(BaseModel):
    custom_cnn: Prediction
    mobilenet: Prediction
    models_agree: bool
