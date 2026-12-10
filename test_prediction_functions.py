
from pathlib import Path
from PIL import Image
import pytest

from utils.predict import (
    load_tensorflow_model,
    predict_tensorflow_image
)

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_DIRS = [
    PROJECT_DIR / "HAM10000_images_part_1",
    PROJECT_DIR / "HAM10000_images_part_2"
]

MODEL_NAMES = [
    "VGG16",
    "ResNet50",
    "MobileNetV2",
    "DenseNet121",
    "EfficientNetB0",
    "InceptionV3"
]


def find_test_image():
    image_paths = []

    for folder in IMAGE_DIRS:
        if folder.exists():
            image_paths.extend(folder.glob("*.jpg"))

    if not image_paths:
        pytest.skip("No HAM10000 test images found!")

    return image_paths[0]


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_tensorflow_prediction(model_name):

    image_path = find_test_image()
    image = Image.open(image_path).convert("RGB")

    print(f"\nTesting: {model_name}")
    print(f"Test image: {image_path.name}")

    # Load one model
    model = load_tensorflow_model(model_name)

    # Make prediction using shared preprocessing
    result = predict_tensorflow_image(
        image,
        model,
        model_name
    )

    # Basic result validation
    assert result is not None
    assert isinstance(result, dict)

    print(f"{model_name} Result:")
    print(result)

    print(f"{model_name} tested successfully!")
