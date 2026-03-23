from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import onnxruntime as ort
except Exception as e:  # pragma: no cover
    ort = None  # type: ignore[assignment]
    _ORT_IMPORT_ERROR = e
else:
    _ORT_IMPORT_ERROR = None


@dataclass(frozen=True)
class YamNetONNXConfig:
    model_path: Path
    providers: Optional[list[str]] = None


class YamNetONNX:
    """ONNXRuntime wrapper for a YAMNet ONNX model.

    This wrapper is intentionally minimal: it runs inference and returns the
    embedding output (commonly 1024-d). The exact input/output names depend on
    the exported model.
    """

    def __init__(self, config: YamNetONNXConfig):
        if ort is None:  # pragma: no cover
            raise ImportError(
                "onnxruntime is required for YamNetONNX. "
                "Install with `pip install onnxruntime` or `onnxruntime-gpu`."
            ) from _ORT_IMPORT_ERROR

        model_path = Path(config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"YAMNet ONNX model not found at: {model_path}. "
                "Place the ONNX file there (see toneai/yamnet/assets)."
            )

        self.model_path = model_path
        sess_options = ort.SessionOptions()
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=config.providers or ort.get_available_providers(),
        )

        # We keep this flexible because exported graphs vary.
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

    def run(self, waveform: np.ndarray, sample_rate: int) -> dict[str, np.ndarray]:
        """Run inference.

        Args:
            waveform: 1D float32 numpy array in [-1, 1].
            sample_rate: int sample rate (typically 16000).

        Returns:
            Dict of output_name -> numpy array
        """

        if waveform.ndim != 1:
            raise ValueError("waveform must be 1D")

        x = waveform.astype(np.float32)

        feed = {}
        # Common YAMNet exports use one input (waveform). Others might accept
        # waveform and sample_rate. We'll try to populate what exists.
        if len(self.input_names) >= 1:
            feed[self.input_names[0]] = x
        if len(self.input_names) >= 2:
            # Heuristic: second input might be sample_rate
            feed[self.input_names[1]] = np.asarray(sample_rate, dtype=np.int64)

        outputs = self.session.run(self.output_names, feed)
        return dict(zip(self.output_names, outputs))

    def get_embedding(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """Return a single embedding vector by averaging per-frame embeddings."""

        outputs = self.run(waveform=waveform, sample_rate=sample_rate)

        # Heuristic: choose the last output as embeddings if not obvious.
        emb = outputs[self.output_names[-1]]
        emb = np.asarray(emb)

        # Many YAMNet models output shape: [num_frames, 1024]
        if emb.ndim == 2:
            return emb.mean(axis=0)
        if emb.ndim == 1:
            return emb

        # Fall back: flatten everything
        return emb.reshape(-1)
