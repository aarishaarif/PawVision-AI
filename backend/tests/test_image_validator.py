import json
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from app.image_validator import ImageValidator, category_kind, evaluate_decoded_predictions


def decoded(*items):
    result = []
    for i, item in enumerate(items):
        if len(item) == 2:
            label, score = item
            result.append((f"n{i}", label, score))
        else:
            class_id, label, score = item
            result.append((class_id, label, score))
    return result


def test_imagenet_categories_map_to_cat_and_dog():
    assert category_kind("Egyptian_cat") == "cat"
    assert category_kind("golden_retriever", "207") == "dog"
    assert category_kind("timber_wolf", "269") is None
    assert category_kind("red_fox", "277") is None
    assert category_kind("hot_dog", "934") is None
    assert category_kind("sports_car", "817") is None


def test_clear_cat_or_dog_prediction_is_accepted():
    result = evaluate_decoded_predictions(decoded(("tabby", 0.82), ("tiger_cat", 0.08), ("desk", 0.04)))
    assert result.accepted is True
    assert result.reason == "accepted"


def test_unrelated_and_uncertain_predictions_are_rejected():
    unrelated = evaluate_decoded_predictions(decoded(("sports_car", 0.68), ("desk", 0.11)))
    uncertain = evaluate_decoded_predictions(decoded(("tabby", 0.12), ("desk", 0.10)))
    assert unrelated.accepted is False
    assert unrelated.reason == "unrelated"
    assert uncertain.accepted is False
    assert uncertain.reason == "uncertain"


def test_domestic_cat_and_dog_ids_are_accepted_but_wild_animals_are_rejected():
    cat = evaluate_decoded_predictions(decoded(("281", "tabby", 0.82), ("817", "sports_car", 0.04)))
    dog = evaluate_decoded_predictions(decoded(("207", "golden_retriever", 0.82), ("269", "timber_wolf", 0.04)))
    wolf = evaluate_decoded_predictions(decoded(("269", "timber_wolf", 0.82), ("207", "golden_retriever", 0.04)))
    fox = evaluate_decoded_predictions(decoded(("277", "red_fox", 0.82), ("281", "tabby", 0.04)))
    hotdog = evaluate_decoded_predictions(decoded(("934", "hotdog", 0.82), ("817", "sports_car", 0.04)))
    assert cat.accepted and dog.accepted
    assert not wolf.accepted and not fox.accepted and not hotdog.accepted


def test_imagenet_label_mapping_is_loaded_and_validated(tmp_path):
    labels = {str(i): [f"n{i:08d}", f"label_{i}"] for i in range(1000)}
    path = tmp_path / "imagenet_class_index.json"
    path.write_text(json.dumps(labels), encoding="utf-8")
    validator = ImageValidator(labels_path=str(path))
    validator.load_labels()
    assert validator._labels["281"][1] == "label_281"

    path.write_text(json.dumps({"0": ["n0", "only one"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly class IDs"):
        validator.load_labels()


def test_loaded_labels_are_used_for_human_readable_predictions(tmp_path):
    labels = {str(i): [f"n{i:08d}", f"label_{i}"] for i in range(1000)}
    path = tmp_path / "imagenet_class_index.json"
    path.write_text(json.dumps(labels), encoding="utf-8")
    validator = ImageValidator(labels_path=str(path), top_k=2)
    validator.load_labels()
    probabilities = np.zeros(1000, dtype=np.float32)
    probabilities[281] = 0.90
    probabilities[817] = 0.02
    validator.model = lambda batch, training=False: probabilities
    validator._preprocess_input = lambda array: array
    output = BytesIO()
    Image.new("RGB", (8, 8), (120, 80, 40)).save(output, format="PNG")
    result = validator.validate(output.getvalue())
    assert result.accepted is True
    assert result.top_label == "label 281"
