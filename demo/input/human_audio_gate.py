from dataclasses import dataclass
import numpy as np


@dataclass
class HumanGateResult:
    accepted: bool
    reason: str
    rms: float
    active_ms: float
    crest_factor: float


class HumanAudioGate:
    """
    Lightweight human-vocal gate.

    This is not a full speech recognizer. It is a pre-filter that rejects
    obvious non-human/transient sounds like slaps, taps, clicks, and bumps
    before the CNN/LSTM models are allowed to classify the chunk.
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        min_rms: float = 0.0008,
        frame_ms: int = 20,
        hop_ms: int = 10,
        min_active_ms: int = 180,
        max_crest_factor: float = 28.0,
    ):
        self.sample_rate = sample_rate
        self.min_rms = min_rms
        self.frame_ms = frame_ms
        self.hop_ms = hop_ms
        self.min_active_ms = min_active_ms
        self.max_crest_factor = max_crest_factor

    def check(self, chunk: np.ndarray) -> HumanGateResult:
        if chunk is None or len(chunk) == 0:
            return HumanGateResult(False, "empty audio", 0.0, 0.0, 0.0)

        audio = np.asarray(chunk, dtype=np.float32).flatten()

        rms = float(np.sqrt(np.mean(audio ** 2)))
        peak = float(np.max(np.abs(audio)))
        crest_factor = peak / max(rms, 1e-8)

        # Keep this low so faint screams can still pass.
        if rms < self.min_rms:
            return HumanGateResult(False, "too quiet", rms, 0.0, crest_factor)

        frame_len = max(1, int(self.sample_rate * self.frame_ms / 1000))
        hop_len = max(1, int(self.sample_rate * self.hop_ms / 1000))

        if len(audio) < frame_len:
            return HumanGateResult(False, "too short", rms, 0.0, crest_factor)

        frame_rms_values = []

        for start in range(0, len(audio) - frame_len + 1, hop_len):
            frame = audio[start : start + frame_len]
            frame_rms = float(np.sqrt(np.mean(frame ** 2)))
            frame_rms_values.append(frame_rms)

        frame_rms_values = np.asarray(frame_rms_values, dtype=np.float32)

        if len(frame_rms_values) == 0:
            return HumanGateResult(False, "no usable frames", rms, 0.0, crest_factor)

        # Relative threshold keeps faint but sustained human sounds alive.
        active_threshold = max(self.min_rms, float(frame_rms_values.max()) * 0.20)
        active = frame_rms_values >= active_threshold

        longest_run = 0
        current_run = 0

        for is_active in active:
            if is_active:
                current_run += 1
                longest_run = max(longest_run, current_run)
            else:
                current_run = 0

        active_ms = longest_run * self.hop_ms

        # Slaps/taps/clicks are usually short transients.
        if active_ms < self.min_active_ms:
            return HumanGateResult(
                False,
                "short transient / likely non-human",
                rms,
                active_ms,
                crest_factor,
            )

        # A very high crest factor usually means one sharp hit dominates.
        # Keep this lenient because screams can also peak sharply.
        if crest_factor > self.max_crest_factor and active_ms < 350:
            return HumanGateResult(
                False,
                "sharp impact-like sound",
                rms,
                active_ms,
                crest_factor,
            )

        return HumanGateResult(True, "human-like sustained vocal audio", rms, active_ms, crest_factor)