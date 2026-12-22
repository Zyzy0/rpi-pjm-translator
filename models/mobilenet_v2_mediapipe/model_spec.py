"""MobileNetV2 z klasyfikatorem z MobileNetV2_Training.ipynb.
https://github.com/JaspreetSingh-exe/Sign-Language-Recognition-System
Normalizację ImageNet i harmonogram uczenia zapewnia train_models_v2.py.
"""

from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

SPEC = {
    "id": "mobilenet_v2_mediapipe",
    "group": "mediapipe",
    "view": "mediapipe",
    "input_kind": "image",
    "normalization": "imagenet",
}


def build_model(num_classes: int, input_shape: tuple[int, ...]) -> nn.Module:
    if len(input_shape) != 3 or input_shape[0] != 3:
        raise ValueError(f"Oczekiwano obrazu RGB (3, H, W), otrzymano {input_shape}")
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    # CrossEntropyLoss oczekuje logitów, więc pomijamy końcowy softmax.
    model.classifier = nn.Sequential(
        nn.Linear(model.last_channel, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return model
