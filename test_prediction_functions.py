
from pathlib import Path
from PIL import Image

from utils.predict import (
    load_tensorflow_models,
    predict_tensorflow_image
)

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent

# Find a test image
image_dirs = [
    PROJECT_DIR / "HAM10000_images_part_1",
    PROJECT_DIR / "HAM10000_images_part_2"
]

image_paths = []

for folder in image_dirs:
    image_paths.extend(folder.glob("*.jpg"))

if not image_paths:
    raise FileNotFoundError("No test images found!")

image_path = image_paths[0]
image = Image.open(image_path).convert("RGB")

print("Test image:", image_path.name)

# Load both models
mobilenet, densenet = load_tensorflow_models()

# Test MobileNetV2
mobile_result = predict_tensorflow_image(
    image,
    mobilenet,
    "MobileNetV2"
)

# Test DenseNet121
dense_result = predict_tensorflow_image(
    image,
    densenet,
    "DenseNet121"
)

# Display results
print("\nMobileNetV2 Result:")
print(mobile_result)

print("\nDenseNet121 Result:")
print(dense_result)

print("\nPrediction functions tested successfully!")
