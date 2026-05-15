"""Abstract emotion model interface for ToneAI demo.

Any model plugged into the demo pipeline must subclass EmotionModel
and implement predict(). This keeps the input and application layers
completely decoupled from the underlying model architecture.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

EMOTION_LABELS = [
    "Neutral", "Joy", "Trust", "Fear",
    "Surprise", "Sadness", "Disgust", "Anger", "Anticipation",
]

# Plutchik petal depth: (primary emotion, intensity) → specific named emotion
PLUTCHIK_PETAL: dict[tuple[str, str], str] = {
    ("Joy",          "Low"):    "Serenity",
    ("Joy",          "Medium"): "Joy",
    ("Joy",          "High"):   "Ecstasy",
    ("Trust",        "Low"):    "Acceptance",
    ("Trust",        "Medium"): "Trust",
    ("Trust",        "High"):   "Admiration",
    ("Fear",         "Low"):    "Apprehension",
    ("Fear",         "Medium"): "Fear",
    ("Fear",         "High"):   "Terror",
    ("Surprise",     "Low"):    "Distraction",
    ("Surprise",     "Medium"): "Surprise",
    ("Surprise",     "High"):   "Amazement",
    ("Sadness",      "Low"):    "Pensiveness",
    ("Sadness",      "Medium"): "Sadness",
    ("Sadness",      "High"):   "Grief",
    ("Disgust",      "Low"):    "Boredom",
    ("Disgust",      "Medium"): "Disgust",
    ("Disgust",      "High"):   "Loathing",
    ("Anger",        "Low"):    "Annoyance",
    ("Anger",        "Medium"): "Anger",
    ("Anger",        "High"):   "Rage",
    ("Anticipation", "Low"):    "Interest",
    ("Anticipation", "Medium"): "Anticipation",
    ("Anticipation", "High"):   "Vigilance",
}


def resolve_petal(emotion: str, intensity: str) -> str:
    """Return the Plutchik petal name for a given emotion + intensity pair."""
    if emotion == "Neutral":
        return "Neutral"
    return PLUTCHIK_PETAL.get((emotion, intensity), emotion)


@dataclass
class Prediction:
    """Result returned by any EmotionModel.

    Attributes:
        label                (str):   Winning primary emotion (e.g. "Joy").
        index                (int):   Index into EMOTION_LABELS.
        confidence           (float): Softmax probability of the winning class [0, 1].
        scores               (list):  Full softmax distribution over all 9 classes.
        intensity            (str):   Intensity label ("Neutral", "Low", "Medium", "High").
        intensity_confidence (float): Softmax probability of the winning intensity class.
        petal_emotion        (str):   Resolved Plutchik petal name (e.g. "Ecstasy").
    """
    label: str
    index: int
    confidence: float
    scores: list[float]
    intensity: str = "—"
    intensity_confidence: float = 0.0
    petal_emotion: str = "—"

    def __str__(self):
        return f"{self.petal_emotion} [{self.label} · {self.intensity}] ({self.confidence:.0%})"


class EmotionModel(ABC):
    """Base class for all demo emotion models.

    Subclasses only need to implement forward(), which receives a
    preprocessed waveform tensor and returns raw logits.
    """

    @abstractmethod
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Run the model on a preprocessed waveform tensor.

        Args:
            waveform: Shape (1, num_samples) or (1, n_mels, time_frames)
                      depending on whether a MelSpectrogram transform is used.

        Returns:
            torch.Tensor: Raw logits of shape (9,) or (1, 9).
        """
        raise NotImplementedError

    def predict(self, waveform: torch.Tensor) -> Prediction:
        """Run inference and return a structured Prediction.

        Args:
            waveform: Preprocessed tensor from AudioProcessor.

        Returns:
            Prediction dataclass with label, index, confidence, and scores.
        """
        with torch.no_grad():
            logits = self.forward(waveform).squeeze(0)  # (9,)
            scores = torch.softmax(logits, dim=-1)
            index = int(scores.argmax())
            return Prediction(
                label=EMOTION_LABELS[index],
                index=index,
                confidence=float(scores[index]),
                scores=scores.tolist(),
            )
