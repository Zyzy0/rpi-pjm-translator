from torch import Tensor, nn

SPEC = {
    "id": "simple_cnn_mediapipe",
    "group": "mediapipe",
    "view": "mediapipe",
    "input_kind": "image",
    "normalization": "imagenet",
}


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    def __init__(self, input_channels: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            block(input_channels, 16),
            block(16, 32),
            block(32, 64),
            block(64, 128),
            block(128, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.classifier(self.features(inputs).flatten(1))


def build_model(num_classes: int, input_shape: tuple[int, ...]) -> nn.Module:
    if len(input_shape) != 3 or input_shape[0] != 3:
        raise ValueError(f"Oczekiwano obrazu RGB (3, H, W), otrzymano {input_shape}")
    return SimpleCNN(input_channels=input_shape[0], num_classes=num_classes)
