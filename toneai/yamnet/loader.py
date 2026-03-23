from __future__ import annotations

from pathlib import Path


def get_default_yamnet_onnx_path() -> Path:
    """Default location where we expect the YAMNet ONNX file.

    We do not auto-download the model to keep the repo self-contained and avoid
    network requirements.

    Returns:
        Path: Path to `yamnet.onnx` under this package's assets folder.
    """

    return Path(__file__).resolve().parent / "assets" / "yamnet.onnx"
