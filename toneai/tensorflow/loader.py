from __future__ import annotations

from pathlib import Path


def get_default_yamnet_onnx_path() -> Path:
    """Return the default filesystem path for the YAMNet ONNX model.

    This project does not automatically download model weights. Instead, the
    ONNX file is expected to be placed at a well-known location inside the
    repository so training notebooks/scripts can resolve it consistently.

    Returns:
        Path: The path ``toneai/yamnet/assets/yamnet.onnx``.
    """

    return Path(__file__).resolve().parent / "assets" / "yamnet.onnx"
