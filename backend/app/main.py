import logging
from contextlib import asynccontextmanager
import resource

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .image_validator import INVALID_CAT_DOG_MESSAGE, ImageValidator
from .inference import model_catalog, predict
from .model_loader import ModelRegistry
from .preprocessing import InvalidImageError, decode_and_preprocess
from .schemas import CompareResponse, HealthResponse, ModelInfo, ModelName, Prediction

settings = get_settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO), format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("pawvision.api")
registry = ModelRegistry(settings.model_dir, settings.hf_repo_id, settings.hf_revision, settings.hf_token, settings.inference_format)
validator = ImageValidator(settings.validator_weights_path or None, settings.validator_min_relevant_probability, settings.validator_min_margin, settings.validator_top_k, settings.model_dir, settings.hf_repo_id, settings.hf_revision, settings.hf_token, settings.validator_tflite_filename, settings.validator_labels_path, settings.validator_inference_format, settings.validator_labels_filename)


def memory_rss_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(value / (1024 if value < 10_000_000 else 1024 * 1024), 2)


@asynccontextmanager
async def lifespan(_: FastAPI):
    registry.load_all()
    validator.load()
    logger.info("Models and validator loaded; peak process RSS=%.2f MB", memory_rss_mb())
    yield


app = FastAPI(title=settings.app_name, description="Production-ready cat and dog image classification API.", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.origins, allow_credentials=True, allow_methods=["GET", "POST"], allow_headers=["*"])


async def image_bytes(file: UploadFile) -> bytes:
    if not file or not file.filename:
        raise HTTPException(400, "An image file is required.")
    contents = await file.read(settings.max_upload_bytes + 1)
    if len(contents) > settings.max_upload_bytes:
        raise HTTPException(413, f"Image exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB size limit.")
    return contents


def process(contents: bytes):
    try:
        return decode_and_preprocess(contents)
    except InvalidImageError as exc:
        raise HTTPException(415, str(exc)) from exc


def validate_image(contents: bytes) -> None:
    try:
        result = validator.validate(contents)
    except RuntimeError as exc:
        raise HTTPException(503, "Image validation is unavailable. Please try again later.") from exc
    except ValueError as exc:
        raise HTTPException(415, str(exc)) from exc
    logger.info("Image validation accepted=%s reason=%s top_label=%s relevant=%.3f margin=%.3f", result.accepted, result.reason, result.top_label, result.top_relevant_probability, result.top_relevant_probability - result.top_other_probability)
    if not result.accepted:
        raise HTTPException(422, INVALID_CAT_DOG_MESSAGE)


@app.get("/health", response_model=HealthResponse)
def health():
    ready = registry.ready and validator.ready
    return HealthResponse(status="ok" if ready else "degraded", models_loaded=registry.ready, validator_loaded=validator.ready, available_models=list(registry.models), memory_rss_mb=memory_rss_mb())


@app.get("/models", response_model=list[ModelInfo])
def models():
    return model_catalog(registry)


@app.post("/predict", response_model=Prediction)
async def single_predict(model: ModelName = Form(...), file: UploadFile = File(...)):
    contents = await image_bytes(file)
    batch = process(contents)
    validate_image(contents)
    try:
        return predict(registry, model, batch)
    except KeyError as exc:
        raise HTTPException(503, f"Model '{model}' is unavailable.") from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/compare", response_model=CompareResponse)
async def compare(file: UploadFile = File(...)):
    contents = await image_bytes(file)
    batch = process(contents)
    validate_image(contents)
    try:
        cnn, mobile = predict(registry, "custom_cnn", batch), predict(registry, "mobilenet", batch)
    except (KeyError, RuntimeError) as exc:
        raise HTTPException(503, "Both models must be loaded before comparison is available.") from exc
    return CompareResponse(custom_cnn=cnn, mobilenet=mobile, models_agree=cnn.predicted_class == mobile.predicted_class)
