"""CNN emotion model — wraps the trained CNNNetwork state dict."""

import pathlib
import torch
import torch.nn as nn
from .base import EmotionModel

MODEL_PATH = pathlib.Path(__file__).parent.parent / "Model_files" / "emo-cnnnetwork-b50-no_neutral.pt"


class _CNNNetwork(nn.Module):
    """Mirrors toneai/ml/models.py:CNNNetwork exactly (hidden_dim=256, label_num=9)."""

    def __init__(self, label_num: int = 9, hidden_dim: int = 256):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 2), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2))
        self.conv2 = nn.Sequential(nn.Conv2d(16, 32, 3, 1, 2), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
        self.conv3 = nn.Sequential(nn.Conv2d(32, 64, 3, 1, 2), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.conv4 = nn.Sequential(nn.Conv2d(64, 128, 3, 1, 2), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2))
        self.conv5 = nn.Sequential(nn.Conv2d(128, 256, 3, 1, 2), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2))
        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Linear(256 * 15, hidden_dim * 4), nn.ReLU(), nn.Dropout(0.0),
            nn.Linear(hidden_dim * 4, hidden_dim * 2), nn.ReLU(), nn.Dropout(0.0),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(0.0),
            nn.Linear(hidden_dim, label_num),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        return self.classifier(self.flatten(x))


class CNNEmotionModel(EmotionModel):
    """Trained CNN emotion classifier.

    Loads weights from Model_files/emo-cnnnetwork-b50-no_neutral.pt.
    Expects MelSpectrogram input (1, n_mels=64, T) from AudioProcessor.
    """

    def __init__(self, path: pathlib.Path = MODEL_PATH):
        self._net = _CNNNetwork(label_num=9, hidden_dim=256)
        state = torch.load(path, map_location="cpu", weights_only=True)
        self._net.load_state_dict(state)
        self._net.eval()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform from processor: (1, n_mels, T) → add batch dim → (1, 1, n_mels, T)
        return self._net(waveform.unsqueeze(0))
