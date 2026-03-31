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
    """Configuration for :class:`YamNetONNX`.

    Attributes:
        model_path: Filesystem path to the YAMNet ONNX model file.
        providers: Optional explicit ONNXRuntime execution providers (e.g.,
            ``["CPUExecutionProvider"]``). If not provided, defaults to
            ``onnxruntime.get_available_providers()``.
    """

    model_path: Path
    providers: Optional[list[str]] = None


class YamNetONNX:
    """ONNXRuntime wrapper for a YAMNet ONNX model.

    This wrapper intentionally stays small and dependency-light. It constructs
    an ONNXRuntime inference session and exposes two convenience methods:

    - :meth:`run` for returning all raw ONNX outputs.
    - :meth:`get_embedding` for returning a single vector embedding per audio
      clip, using a simple mean-pooling strategy over time.

    Notes:
        - YAMNet is originally a TensorFlow model. In this project we use an
          ONNX export so inference can be called from a PyTorch pipeline.
        - Output names and shapes depend on the specific exported ONNX graph.
          This wrapper uses heuristics that work for common exports.

    Attributes:
        model_path: Resolved path to the ONNX model.
        session: The underlying :class:`onnxruntime.InferenceSession`.
        input_names: List of ONNX graph input tensor names.
        output_names: List of ONNX graph output tensor names.

    Raises:
        ImportError: If ``onnxruntime`` is not installed.
        FileNotFoundError: If ``config.model_path`` does not exist.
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
        """Run YAMNet ONNX inference and return all outputs.

        Args:
            waveform: 1D numpy array representing the mono audio waveform.
                Expected dtype is float32 and values are typically normalized
                to ``[-1, 1]``.
            sample_rate: Sampling rate for the waveform (typically 16000).
                Some exports accept this as a second ONNX input; others ignore
                it.

        Returns:
            A dict mapping ONNX output tensor name to its numpy array.

        Raises:
            ValueError: If ``waveform`` is not 1D.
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
        """Compute a single embedding vector for the given audio clip.

        This is a convenience wrapper around :meth:`run`.

        The method chooses the last ONNX output tensor as the embedding (a
        heuristic that matches many YAMNet exports) and then:

        - If the embedding output is 2D (``[frames, dim]``), returns the mean
          across frames (shape ``[dim]``).
        - If the output is already 1D, returns it directly.
        - Otherwise, flattens the output.

        Args:
            waveform: 1D numpy array of audio samples.
            sample_rate: Sampling rate of the waveform.

        Returns:
            A 1D numpy array embedding.
        """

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
