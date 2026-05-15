"""Bidirectional LSTM intensity model — wraps the trained LSTMModel state dict."""

import pathlib
import torch
import torch.nn as nn

MODEL_PATH = pathlib.Path(__file__).parent.parent / "Model_files" / "inten-lstmmodel-b1.pt"

INTENSITY_LABELS = ["Neutral", "Low", "Medium", "High"]


class _LSTMModel(nn.Module):
    """Mirrors toneai/ml/models.py:LSTMModel (hidden_dim=256, bidirectional, feature_dim=64)."""

    def __init__(self, label_num: int = 4, hidden_dim: int = 256, feature_dim: int = 64):
        super().__init__()
        self.feature_dim = feature_dim
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Linear(hidden_dim * 2, label_num)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 1, n_mels, T) → (N, T, n_mels)
        if x.dim() == 4:
            x = x.squeeze(1)
        if x.dim() == 3 and x.size(1) == self.feature_dim:
            x = x.transpose(1, 2)
        out, _ = self.lstm(x)
        return self.classifier(out.mean(dim=1))


class LSTMIntensityModel:
    """Trained bidirectional LSTM intensity classifier.

    Loads weights from Model_files/inten-lstmmodel-b1.pt.
    Expects the same MelSpectrogram tensor as the emotion model.

    Returns: (intensity_label, confidence) tuple.
    """

    def __init__(self, path: pathlib.Path = MODEL_PATH):
        self._net = _LSTMModel(label_num=4, hidden_dim=256, feature_dim=64)
        state = torch.load(path, map_location="cpu", weights_only=True)
        self._net.load_state_dict(state)
        self._net.eval()

    def predict(self, waveform: torch.Tensor) -> tuple[str, float]:
        with torch.no_grad():
            x = waveform.unsqueeze(0)       # add batch dim → (1, 1, n_mels, T)
            logits = self._net(x).squeeze(0)
            scores = torch.softmax(logits, dim=-1)
            index = int(scores.argmax())
            return INTENSITY_LABELS[index], float(scores[index])
