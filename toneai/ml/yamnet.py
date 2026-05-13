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


def get_default_yamnet_onnx_path() -> Path:
    """Return the default filesystem path for the YAMNet ONNX model.

    Candidate locations are checked in order to keep compatibility with
    previous layouts.
    """
    module_dir = Path(__file__).resolve().parent
    candidates = [
        module_dir / "assets" / "yamnet.onnx",
        module_dir / "yamnet" / "assets" / "yamnet.onnx",
        module_dir / "tensorflow" / "assets" / "yamnet.onnx",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


@dataclass(frozen=True)
class YamNetONNXConfig:
    """Configuration for YamNetONNX."""

    model_path: Path
    providers: Optional[list[str]] = None


class YamNetONNX:
    """ONNXRuntime wrapper for a YAMNet ONNX model."""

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
                "Place the ONNX file at toneai/assets/yamnet.onnx."
            )

        self.model_path = model_path
        sess_options = ort.SessionOptions()
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=config.providers or ort.get_available_providers(),
        )

        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

    def run(self, waveform: np.ndarray, sample_rate: int) -> dict[str, np.ndarray]:
        """Run YAMNet ONNX inference and return all outputs."""
        if waveform.ndim != 1:
            raise ValueError("waveform must be 1D")

        x = waveform.astype(np.float32)

        feed = {}
        if len(self.input_names) >= 1:
            feed[self.input_names[0]] = x
        if len(self.input_names) >= 2:
            feed[self.input_names[1]] = np.asarray(sample_rate, dtype=np.int64)

        outputs = self.session.run(self.output_names, feed)
        return dict(zip(self.output_names, outputs))

    def get_embedding(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """Compute a single embedding vector for the given audio clip."""
        outputs = self.run(waveform=waveform, sample_rate=sample_rate)
        emb = np.asarray(outputs[self.output_names[-1]])

        if emb.ndim == 2:
            return emb.mean(axis=0)
        if emb.ndim == 1:
            return emb
        return emb.reshape(-1)
