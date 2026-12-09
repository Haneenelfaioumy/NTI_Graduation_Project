
import tensorflow as tf
import numpy as np
from pathlib import Path
from PIL import Image

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_DIRS = [
    PROJECT_DIR / "HAM10000_images_part_1",
    PROJECT_DIR / "HAM10000_images_part_2"
]

# Find one real HAM10000 image
image_paths = []

for folder in IMAGE_DIRS:
    image_paths.extend(folder.glob("*.jpg"))

if not image_paths:
    raise FileNotFoundError("No HAM10000 images found!")

image_path = image_paths[0]

print("Test image:", image_path.name)

# Load the same image for both models
image = Image.open(image_path).convert("RGB")

# Load models
mobilenet = tf.keras.models.load_model(
    PROJECT_DIR / "models" / "mobilenet_v2_full_best.keras"
)

densenet = tf.keras.models.load_model(
    PROJECT_DIR / "models" / "densenet121_full_best_fixed.keras"
)

# Load VGG16
vgg16 = tf.keras.models.load_model(
    PROJECT_DIR / "models" / "vgg16_scratch.keras",
    compile=False
)

# Official class mapping
ID_TO_LABEL = {
    0: "akiec",
    1: "bcc",
    2: "bkl",
    3: "df",
    4: "mel",
    5: "nv",
    6: "vasc"
}

# MobileNetV2 preprocessing
mobile_image = image.resize((224, 224))
mobile_array = np.array(mobile_image, dtype=np.float32)
mobile_array = tf.keras.applications.mobilenet_v2.preprocess_input(
    mobile_array
)
mobile_array = np.expand_dims(mobile_array, axis=0)

# DenseNet121 preprocessing
dense_image = image.resize((224, 224))
dense_array = np.array(dense_image, dtype=np.float32)
dense_array = tf.keras.applications.densenet.preprocess_input(
    dense_array
)
dense_array = np.expand_dims(dense_array, axis=0)

# VGG16 preprocessing
vgg_image = image.resize((224, 224))
vgg_array = np.array(vgg_image, dtype=np.float32)
vgg_array = tf.keras.applications.vgg16.preprocess_input(
    vgg_array
)
vgg_array = np.expand_dims(vgg_array, axis=0)

# Predict
mobile_probs = mobilenet.predict(mobile_array, verbose=0)[0]
dense_probs = densenet.predict(dense_array, verbose=0)[0]
vgg_probs = vgg16.predict(vgg_array, verbose=0)[0]

# Display results
for model_name, probabilities in [
    ("VGG16", vgg_probs),
    ("MobileNetV2", mobile_probs),
    ("DenseNet121", dense_probs)
]:
    predicted_id = int(np.argmax(probabilities))

    print(f"\n{model_name}")
    print("Predicted class:", ID_TO_LABEL[predicted_id])
    print("Confidence:", f"{probabilities[predicted_id] * 100:.2f}%")
    print("Probability sum:", f"{probabilities.sum():.4f}")

    print("All class probabilities:")
    for class_id, probability in enumerate(probabilities):
        print(
            f"{ID_TO_LABEL[class_id]}: "
            f"{probability * 100:.2f}%"
        )

print("\nAll three models tested successfully!")