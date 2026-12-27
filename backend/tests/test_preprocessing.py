from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from app.preprocessing import InvalidImageError, decode_and_preprocess


def image_bytes(fmt="PNG"):
    output = BytesIO()
    Image.new("RGB", (24, 30), (255, 100, 20)).save(output, format=fmt)
    return output.getvalue()


def test_preprocessing_matches_training_contract():
    batch = decode_and_preprocess(image_bytes())
    assert batch.shape == (1, 150, 150, 3)
    assert batch.dtype == np.float32
    assert np.isclose(batch[0, 0, 0, 0], 1.0)


def test_webp_is_supported():
    assert decode_and_preprocess(image_bytes("WEBP")).shape == (1, 150, 150, 3)


def test_corrupt_image_is_rejected():
    with pytest.raises(InvalidImageError):
        decode_and_preprocess(b"not-an-image")
