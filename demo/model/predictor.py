"""Predictor — glues AudioProcessor + EmotionModel into one call.

This is the bridge between the input layer and the application layer.
The application only needs to call predictor.run(chunk) and receive
a Prediction; it never touches audio preprocessing or model internals.
"""

from typing import Optional
import numpy as np
from .base import EmotionModel, Prediction, resolve_petal
from .lstm_intensity import LSTMIntensityModel
from ..input.audio_processor import AudioProcessor


class Predictor:
    """Runs the full input → model pipeline on a single audio chunk.

    Args:
        model           (EmotionModel):        Emotion classifier.
        processor       (AudioProcessor):      Configured preprocessor.
        intensity_model (LSTMIntensityModel):  Optional intensity classifier.
    """

    def __init__(
        self,
        model: EmotionModel,
        processor: AudioProcessor,
        intensity_model: Optional[LSTMIntensityModel] = None,
    ):
        self.model = model
        self.processor = processor
        self.intensity_model = intensity_model

    def run(self, chunk: np.ndarray) -> Prediction:
        """Preprocess a raw audio chunk and return a combined prediction.

        Args:
            chunk (np.ndarray): Float32 array of shape (chunk_samples,)
                                as produced by AudioCapture.

        Returns:
            Prediction: Emotion + intensity label, confidence, and full distribution.
        """
        tensor = self.processor.process(chunk)
        prediction = self.model.predict(tensor)

        if self.intensity_model is not None:
            label, conf = self.intensity_model.predict(tensor)
            prediction.intensity = label
            prediction.intensity_confidence = conf

        prediction.petal_emotion = resolve_petal(prediction.label, prediction.intensity)
        return prediction
