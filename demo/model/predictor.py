"""Predictor — glues AudioProcessor + EmotionModel into one call.

This is the bridge between the input layer and the application layer.
The application only needs to call predictor.run(chunk) and receive
a Prediction; it never touches audio preprocessing or model internals.
"""

import numpy as np
from .base import EmotionModel, Prediction
from ..input.audio_processor import AudioProcessor


class Predictor:
    """Runs the full input → model pipeline on a single audio chunk.

    Args:
        model       (EmotionModel):  Any EmotionModel subclass.
        processor   (AudioProcessor): Configured preprocessor.

    Example:
        from demo.input import AudioCapture, AudioProcessor
        from demo.model import MockEmotionModel, Predictor

        processor = AudioProcessor()
        model     = MockEmotionModel()
        predictor = Predictor(model, processor)

        with AudioCapture() as capture:
            for chunk in capture:
                prediction = predictor.run(chunk)
                print(prediction)   # e.g. "Joy (74%)"
    """

    def __init__(self, model: EmotionModel, processor: AudioProcessor):
        self.model = model
        self.processor = processor

    def run(self, chunk: np.ndarray) -> Prediction:
        """Preprocess a raw audio chunk and return an emotion prediction.

        Args:
            chunk (np.ndarray): Float32 array of shape (chunk_samples,)
                                as produced by AudioCapture.

        Returns:
            Prediction: Emotion label, confidence score, and full distribution.
        """
        tensor = self.processor.process(chunk)
        return self.model.predict(tensor)
