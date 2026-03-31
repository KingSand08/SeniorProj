"""YAMNet integration for ToneAI.

This package provides a small ONNXRuntime-backed inference wrapper for a YAMNet
ONNX export, plus helpers used by the PyTorch training pipeline.

YAMNet itself is a TensorFlow model. ToneAI uses an ONNX export as a
translation layer so embeddings can be extracted from audio waveforms and fed
into downstream PyTorch layers.

Notes:
		- ONNXRuntime inference is not differentiable. When used from a PyTorch
			model, only the downstream PyTorch head trains; gradients do not flow
			through the ONNX graph.
		- The expected ONNX file location is
			``toneai/yamnet/assets/yamnet.onnx`` (see :func:`get_default_yamnet_onnx_path`).
"""

from .loader import get_default_yamnet_onnx_path
from .onnx import YamNetONNX
