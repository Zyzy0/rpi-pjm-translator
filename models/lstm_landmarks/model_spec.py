from torch import Tensor, nn


SPEC = {
    "id": "lstm_landmarks",
    "group": "coordinates",
    "view": "coordinates",
    "input_kind": "coordinates",
}

FEATURES_PER_FRAME = 21 * 3


class LandmarkLSTM(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.lstm1 = nn.LSTM(FEATURES_PER_FRAME, 64, batch_first=True)
        self.lstm2 = nn.LSTM(64, 128, batch_first=True)
        self.lstm3 = nn.LSTM(128, 64, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        frames = inputs.reshape(inputs.shape[0], -1, FEATURES_PER_FRAME)
        sequence, _ = self.lstm1(frames)
        sequence, _ = self.lstm2(sequence)
        sequence, _ = self.lstm3(sequence)
        return self.classifier(sequence[:, -1, :])


def build_model(num_classes: int, input_shape: tuple[int, ...]) -> nn.Module:
    if len(input_shape) != 1 or input_shape[0] < FEATURES_PER_FRAME or input_shape[0] % FEATURES_PER_FRAME:
        raise ValueError(f"LSTM oczekuje spłaszczonych klatek po {FEATURES_PER_FRAME} cech, otrzymano {input_shape}.")
    return LandmarkLSTM(num_classes)
