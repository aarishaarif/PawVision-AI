import time

import numpy as np

from .model_loader import MODEL_SPECS, ModelRegistry
from .schemas import Prediction


def predict(registry: ModelRegistry, model_id: str, batch: np.ndarray) -> Prediction:
    model = registry.get(model_id)
    started = time.perf_counter()
    raw = np.asarray(model(batch, training=False)).reshape(-1)
    elapsed = (time.perf_counter() - started) * 1000
    if raw.size == 0 or not np.isfinite(raw[0]):
        raise RuntimeError("The model returned an invalid prediction.")
    dog_probability = float(np.clip(raw[0], 0, 1))
    cat_probability = 1.0 - dog_probability
    predicted_class = "Dog" if dog_probability >= 0.5 else "Cat"
    return Prediction(
        predicted_class=predicted_class,
        confidence=max(cat_probability, dog_probability),
        cat_probability=cat_probability,
        dog_probability=dog_probability,
        model=model_id,
        inference_time_ms=round(elapsed, 2),
    )


def model_catalog(registry: ModelRegistry) -> list[dict]:
    return [{
        "id": spec.id, "name": spec.display_name, "input_dimensions": [150, 150, 3],
        "architecture": spec.architecture, "parameters": spec.parameters, "metrics": spec.metrics,
    } for spec in MODEL_SPECS.values()]
