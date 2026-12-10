
import pytest
import tensorflow as tf
import torch

from utils.predict import (
    load_tensorflow_model,
    load_model
)


# All supported TensorFlow models
TENSORFLOW_MODELS = [
    "VGG16",
    "ResNet50",
    "MobileNetV2",
    "DenseNet121",
    "EfficientNetB0",
    "InceptionV3"
]


# Test loading each TensorFlow model
@pytest.mark.parametrize("model_name", TENSORFLOW_MODELS)
def test_tensorflow_model_loading(model_name):

    model = load_tensorflow_model(model_name)

    assert model is not None
    assert isinstance(model, tf.keras.Model)

    # Check output has 7 classes
    assert model.output_shape[-1] == 7

    print(f"\n{model_name} loaded successfully!")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)


# Test Custom CNN loading
def test_custom_cnn_loading():

    model, label_map, checkpoint, device = load_model()

    assert model is not None
    assert isinstance(model, torch.nn.Module)

    assert len(label_map["label_to_id"]) == 7
    assert model.training is False

    print("\nCustom CNN loaded successfully!")
    print("Device:", device)
    print("Number of classes:", len(label_map["label_to_id"]))
