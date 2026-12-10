import tensorflow as tf
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from pathlib import Path
from preprocessing.data_pipeline import MODEL_CONFIG

# Define the Custom CNN Architecture
class SkinCancerCNN(nn.Module):
    def __init__(self, num_classes=7):
        super(SkinCancerCNN, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.fc(x)
        return x


# Load the trained model
def load_model():

    project_dir = Path(__file__).resolve().parents[1]
    model_path = project_dir / "models" / "custom_cnn.pth"

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    label_map = checkpoint["label_map"]

    model = SkinCancerCNN(
        num_classes=len(label_map["label_to_id"])
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, label_map, checkpoint, device


# Predict the class of an uploaded image
def predict_image(image, model, label_map, checkpoint, device):

    input_size = checkpoint["input_size"]
    mean = checkpoint["mean"]
    std = checkpoint["std"]

    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    image = image.convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        predicted_id = torch.argmax(
            probabilities, dim=1
        ).item()

        confidence = probabilities[0][predicted_id].item() * 100

    id_to_label = {
        value: key
        for key, value in label_map["label_to_id"].items()
    }

    predicted_label = id_to_label[predicted_id]

    class_names = label_map.get("class_names", {})
    predicted_name = class_names.get(
        predicted_label, predicted_label
    )

    details = CLASS_DETAILS[predicted_label]

    
    return {
        "predicted_class": predicted_label,
        "predicted_name": details["name"],
        "predicted_name_ar": details["arabic"],
        "confidence": confidence,
        "probabilities": probabilities[0].cpu().numpy().tolist()
    }



# ===============================================================================================
# TensorFlow Models: MobileNetV2 & DenseNet121 & VGG16 & ResNet50 & EfficientNetB0 & InceptionV3
# ===============================================================================================

CLASS_NAMES = {
    0: "akiec",
    1: "bcc",
    2: "bkl",
    3: "df",
    4: "mel",
    5: "nv",
    6: "vasc"
}

CLASS_DETAILS = {
    "akiec": {
        "name": "Actinic Keratoses",
        "arabic": "التقرّنات السفعيّة"
    },
    "bcc": {
        "name": "Basal Cell Carcinoma",
        "arabic": "سرطان الخلايا القاعدية"
    },
    "bkl": {
        "name": "Benign Keratosis-like Lesions",
        "arabic": "آفات جلدية شبيهة بالتقرّن الحميد"
    },
    "df": {
        "name": "Dermatofibroma",
        "arabic": "الورم الليفي الجلدي"
    },
    "mel": {
        "name": "Melanoma",
        "arabic": "الميلانوما"
    },
    "nv": {
        "name": "Melanocytic Nevi",
        "arabic": "الشامات الصبغية"
    },
    "vasc": {
        "name": "Vascular Lesions",
        "arabic": "الآفات الوعائية"
    }
}



def load_tensorflow_models():
    """Load the trained VGG16, ResNet50, EfficientNetB0, InceptionV3, MobileNetV2 and DenseNet121 models."""

    project_dir = Path(__file__).resolve().parents[1]
    models_dir = project_dir / "models"

    vgg16_path = models_dir / "vgg16_scratch.keras"
    mobilenet_path = models_dir / "mobilenet_v2_full_best.keras"
    densenet_path = models_dir / "densenet121_full_best_fixed.keras"
    resnet50_path = models_dir / "resnet50_scratch.keras"
    efficientnet_path = models_dir / "efficientnet_b0_final.keras"
    inceptionv3_path = models_dir / "inception_v3_final.keras"

    vgg16_model = tf.keras.models.load_model(vgg16_path, compile=False)
    mobilenet_model = tf.keras.models.load_model(mobilenet_path, compile=False)
    densenet_model = tf.keras.models.load_model(densenet_path, compile=False)
    resnet50_model = tf.keras.models.load_model(resnet50_path, compile=False)
    efficientnet_model = tf.keras.models.load_model(efficientnet_path, compile=False)
    inceptionv3_model = tf.keras.models.load_model(inceptionv3_path, compile=False)

    return vgg16_model, mobilenet_model, densenet_model, resnet50_model, efficientnet_model, inceptionv3_model


def load_tensorflow_model(model_name):
    """Load only the selected TensorFlow model."""

    project_dir = Path(__file__).resolve().parents[1]
    models_dir = project_dir / "models"

    model_paths = {
        "VGG16": models_dir / "vgg16_scratch.keras",
        "ResNet50": models_dir / "resnet50_scratch.keras",
        "MobileNetV2": models_dir / "mobilenet_v2_full_best.keras",
        "DenseNet121": models_dir / "densenet121_full_best_fixed.keras",
        "EfficientNetB0": models_dir / "efficientnet_b0_final.keras",
        "InceptionV3": models_dir / "inception_v3_final.keras",
    }

    if model_name not in model_paths:
        raise ValueError(f"Unsupported model: {model_name}")

    return tf.keras.models.load_model(
        model_paths[model_name],
        compile=False
    )


def predict_tensorflow_image(image, model, model_name):
    """
    Predict a skin lesion image using one of the supported deep learning models.
    Uses the official preprocessing function of each architecture.
    """

    image = image.convert("RGB")

    # Resize image to the training input size
    image_array = np.array(image, dtype=np.float32)
    image_tensor = tf.convert_to_tensor(image_array)
    model_key = {
        "VGG16": "vgg16",
        "ResNet50": "resnet50",
        "MobileNetV2": "mobilenet_v2",
        "DenseNet121": "densenet121",
        "EfficientNetB0": "efficientnet_b0",
        "InceptionV3": "inception_v3"
    }[model_name]

    img_size, preprocess = MODEL_CONFIG[model_key]

    image_tensor = tf.image.resize(
        image_tensor,
        (img_size, img_size)
    )

    # Apply model-specific preprocessing
    # Apply shared pipeline preprocessing
    image_tensor = preprocess(image_tensor)

    # Add batch dimension
    image_tensor = tf.expand_dims(image_tensor, axis=0)

    # Predict
    probabilities = model.predict(image_tensor, verbose=0)[0]

    predicted_id = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[predicted_id]

    details = CLASS_DETAILS[predicted_class]

    return {
        "predicted_class": predicted_class,
        "predicted_name": details["name"],
        "predicted_name_ar": details["arabic"],
        "confidence": float(probabilities[predicted_id] * 100),
        "probabilities": probabilities.tolist()
    }
