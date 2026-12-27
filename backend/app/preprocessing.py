from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError


SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
IMAGE_SIZE = (150, 150)


class InvalidImageError(ValueError):
    pass


def decode_and_preprocess(contents: bytes) -> np.ndarray:
    """Match notebook ImageDataGenerator: RGB, resize 150x150, values / 255."""
    try:
        with Image.open(BytesIO(contents)) as image:
            image_format = (image.format or "").upper()
            if image_format not in SUPPORTED_FORMATS:
                raise InvalidImageError("Only JPG, JPEG, PNG, and WEBP images are supported.")
            rgb = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
            array = np.asarray(rgb, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("The uploaded file is not a valid image.") from exc
    return np.expand_dims(array, axis=0)
