"""YAMNet integration for ToneAI.

This package provides an ONNXRuntime-backed inference wrapper for YAMNet and a
small set of helpers used by the PyTorch training pipeline.

YAMNet itself is a TensorFlow model; we use an ONNX export as a translation
layer so it can be called from the PyTorch training loop.

Note: ONNXRuntime inference is not differentiable; only downstream PyTorch
layers (e.g., a classifier head) will train.
"""

from .loader import get_default_yamnet_onnx_path
from .onnx import YamNetONNX
