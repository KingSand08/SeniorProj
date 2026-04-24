"""Mock emotion model for pipeline testing.

Returns random logits so the full input → model → application pipeline
can be exercised before a real trained model is available.
"""

import torch
from .base import EmotionModel, EMOTION_LABELS


class MockEmotionModel(EmotionModel):
    """Randomly samples emotion logits — useful for wiring up the demo.

    Args:
        seed (int | None): Optional random seed for reproducible output.
    """

    def __init__(self, seed: int | None = None):
        self._rng = torch.Generator()
        if seed is not None:
            self._rng.manual_seed(seed)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return torch.rand(len(EMOTION_LABELS), generator=self._rng)
