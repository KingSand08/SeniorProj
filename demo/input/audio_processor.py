"""Audio preprocessing for ToneAI demo.

Converts a raw numpy audio chunk from the mic into a model-ready tensor,
applying the same pipeline used during training:
  resample → mono → cut/pad → (optional) MelSpectrogram
"""

import numpy as np
import torch
import torchaudio.transforms as T
import torchaudio.functional as F


SAMPLE_RATE = 16_000
NUM_SAMPLES = SAMPLE_RATE * 4  # 64 000 — 4-second window


class AudioProcessor:
    """Preprocesses raw audio chunks into model-ready tensors.

    Args:
        input_sample_rate (int): Sample rate of incoming audio.
            If it differs from SAMPLE_RATE the audio will be resampled.
        transformation (torchaudio transform | None): Optional transform
            (e.g. MelSpectrogram) applied after cut/pad. Pass None to
            return the raw waveform tensor.
        device (str | torch.device): Target device for output tensors.
    """

    def __init__(
        self,
        input_sample_rate: int = SAMPLE_RATE,
        transformation=None,
        device: str | torch.device = "cpu",
    ):
        self.input_sample_rate = input_sample_rate
        self.target_sample_rate = SAMPLE_RATE
        self.num_samples = NUM_SAMPLES
        self.transformation = transformation
        self.device = torch.device(device)

        self._resampler = None
        if self.input_sample_rate != self.target_sample_rate:
            self._resampler = T.Resample(
                orig_freq=self.input_sample_rate,
                new_freq=self.target_sample_rate,
            )

    def process(self, chunk: np.ndarray) -> torch.Tensor:
        """Convert a raw numpy audio chunk to a preprocessed tensor.

        Args:
            chunk (np.ndarray): Float32 audio array of shape (num_samples,)
                captured at input_sample_rate.

        Returns:
            torch.Tensor: Preprocessed tensor.
                - Without transformation: shape (1, num_samples)
                - With MelSpectrogram: shape (1, n_mels, time_frames)
        """
        # numpy → tensor of shape (1, time)
        waveform = torch.from_numpy(chunk).unsqueeze(0)

        waveform = self._resample(waveform)
        waveform = self._cut(waveform)
        waveform = self._right_pad(waveform)

        if self.transformation is not None:
            waveform = self.transformation(waveform)

        return waveform.to(self.device)

    # ------------------------------------------------------------------
    # Internal helpers (mirrors ToneAudioDataset preprocessing)
    # ------------------------------------------------------------------

    def _resample(self, waveform: torch.Tensor) -> torch.Tensor:
        if self._resampler is not None:
            waveform = self._resampler(waveform)
        return waveform

    def _cut(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.shape[1] > self.num_samples:
            waveform = waveform[:, : self.num_samples]
        return waveform

    def _right_pad(self, waveform: torch.Tensor) -> torch.Tensor:
        deficit = self.num_samples - waveform.shape[1]
        if deficit > 0:
            waveform = torch.nn.functional.pad(waveform, (0, deficit))
        return waveform
