
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from pathlib import Path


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

    return {
        "predicted_class": predicted_label,
        "predicted_name": predicted_name,
        "confidence": confidence
    }
