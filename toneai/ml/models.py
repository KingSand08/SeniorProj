from torch import nn


class CNNNetwork(nn.Module):
    # CNN Tone AI Class for Emotions and Intensity
    def __init__(self, label_num: int, hidden_dim: int = 128, dropout_p: float = 0.0):
        super().__init__()
        self.conv1=nn.Sequential(
            nn.Conv2d(in_channels=1,out_channels=16,kernel_size=3,stride=1,padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv2=nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=32,kernel_size=3,stride=1,padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv3=nn.Sequential(
            nn.Conv2d(in_channels=32,out_channels=64,kernel_size=3,stride=1,padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv4=nn.Sequential(
            nn.Conv2d(in_channels=64,out_channels=128,kernel_size=3,stride=1,padding=2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv5=nn.Sequential(
            nn.Conv2d(in_channels=128,out_channels=256,kernel_size=3,stride=1,padding=2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.flatten=nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Linear(in_features=256*15, out_features=hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(in_features=hidden_dim * 4, out_features=hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(in_features=hidden_dim * 2, out_features=hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(in_features=hidden_dim, out_features=label_num)
        )

    def forward(self, x):
        x=self.conv1(x)
        x=self.conv2(x)
        x=self.conv3(x)
        x=self.conv4(x)
        x=self.conv5(x)
        x=self.flatten(x)
        logits = self.classifier(x)
        return logits


class SimpleCNNNetwork(nn.Module):
    # CNN Tone AI Class for Emotions and Intensity
    def __init__(self, label_num: int, hidden_dim: int = 128, dropout_p: float = 0.0):
        super().__init__()
        self.conv1=nn.Sequential(
            nn.Conv2d(in_channels=1,out_channels=16,kernel_size=3,stride=1,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv2=nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=32,kernel_size=3,stride=1,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv3=nn.Sequential(
            nn.Conv2d(in_channels=32,out_channels=64,kernel_size=3,stride=1,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv4=nn.Sequential(
            nn.Conv2d(in_channels=64,out_channels=128,kernel_size=3,stride=1,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.flatten=nn.Flatten()
        self.linear1=nn.Linear(in_features=128*5*9,out_features=hidden_dim)
        self.dropout=nn.Dropout(dropout_p)
        self.linear2=nn.Linear(in_features=hidden_dim,out_features=label_num)

    def forward(self, x):
        x=self.conv1(x)
        x=self.conv2(x)
        x=self.conv3(x)
        x=self.conv4(x)
        x=self.flatten(x)
        x=self.linear1(x)
        x=self.dropout(x)
        logits=self.linear2(x)
        return logits


class FNNModel(nn.Module):
    def __init__(self, label_num: int, hidden_dim: int = 128, dropout_p: float = 0.0):
        super().__init__()


        self.net = nn.Sequential(
            nn.LazyLinear(8064),
            nn.LeakyReLU(0.01),
            nn.Linear(8064, 5504),
            nn.LeakyReLU(0.01),
            nn.Linear(5504, hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, label_num),
        )

    def forward(self, x):
        # Flatten melspec to (N, F)
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.net(x)


class RNNModel(nn.Module):
    def __init__(self, label_num: int, hidden_dim: int = 128, dropout_p: float = 0.0, num_layers: int = 2):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=64,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_p if num_layers > 1 else 0,
            nonlinearity='relu'
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim * 4),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, label_num)
        )

    def forward(self, x):
        # x: (batch, 1, n_mels, time) → (batch, time, n_mels)
        x = x.squeeze(1).permute(0, 2, 1)
        out, _ = self.rnn(x)
        out = out[:, -1, :]  # take last timestep
        return self.classifier(out)


class GRUModel(nn.Module):
    """Sequence model over MelSpectrogram time frames.

    Expects batched input from `ToneAudioWaveDataset`:
    - (N, 1, n_mels, time) (default)
    - or (N, n_mels, time)
    - or (N, time, n_mels)
    """

    def __init__(
        self,
        label_num: int,
        hidden_dim: int = 128,
        dropout_p: float = 0.0,
        feature_dim: int = 64,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.bidirectional = bidirectional

        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout_p)
        self.classifier = nn.Linear(out_dim, label_num)

    def forward(self, x):
        # Normalize input to (N, T, F)
        if x.dim() == 4:
            x = x.squeeze(1)  # (N, n_mels, T)
        if x.dim() == 3 and x.size(1) == self.feature_dim:
            x = x.transpose(1, 2)  # (N, T, n_mels)

        if x.dim() != 3:
            raise ValueError(f"GRUModel expected 3D input (N,T,F) after reshape; got shape={tuple(x.shape)}")
        if x.size(-1) != self.feature_dim:
            raise ValueError(
                f"GRUModel feature_dim mismatch: expected {self.feature_dim}, got {x.size(-1)}. "
                "If you changed n_mels in the loader, pass feature_dim=... to the model."
            )

        out, _h = self.gru(x)
        pooled = out.mean(dim=1)
        pooled = self.dropout(pooled)
        return self.classifier(pooled)


class LSTMModel(nn.Module):
    """LSTM variant of the GRU sequence classifier."""

    def __init__(
        self,
        label_num: int,
        hidden_dim: int = 128,
        dropout_p: float = 0.0,
        feature_dim: int = 64,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout_p)
        self.classifier = nn.Linear(out_dim, label_num)

    def forward(self, x):
        # Normalize input to (N, T, F)
        if x.dim() == 4:
            x = x.squeeze(1)  # (N, n_mels, T)
        if x.dim() == 3 and x.size(1) == self.feature_dim:
            x = x.transpose(1, 2)  # (N, T, n_mels)

        if x.dim() != 3:
            raise ValueError(f"LSTMModel expected 3D input (N,T,F) after reshape; got shape={tuple(x.shape)}")
        if x.size(-1) != self.feature_dim:
            raise ValueError(
                f"LSTMModel feature_dim mismatch: expected {self.feature_dim}, got {x.size(-1)}. "
                "If you changed n_mels in the loader, pass feature_dim=... to the model."
            )

        out, _state = self.lstm(x)
        pooled = out.mean(dim=1)
        pooled = self.dropout(pooled)
        return self.classifier(pooled)


class AttentionModel(nn.Module):
    """Lightweight self-attention encoder + pooling classifier."""

    def __init__(
        self,
        label_num: int,
        hidden_dim: int = 128,
        dropout_p: float = 0.0,
        feature_dim: int = 64,
        num_heads: int = 4,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads}).")

        self.feature_dim = feature_dim
        self.input_proj = nn.Linear(feature_dim, hidden_dim)
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_p),
        )
        self.classifier = nn.Linear(hidden_dim, label_num)

    def forward(self, x):
        # Normalize input to (N, T, F)
        if x.dim() == 4:
            x = x.squeeze(1)  # (N, n_mels, T)
        if x.dim() == 3 and x.size(1) == self.feature_dim:
            x = x.transpose(1, 2)  # (N, T, n_mels)

        if x.dim() != 3:
            raise ValueError(f"AttentionModel expected 3D input (N,T,F) after reshape; got shape={tuple(x.shape)}")
        if x.size(-1) != self.feature_dim:
            raise ValueError(
                f"AttentionModel feature_dim mismatch: expected {self.feature_dim}, got {x.size(-1)}. "
                "If you changed n_mels in the loader, pass feature_dim=... to the model."
            )

        x = self.input_proj(x)
        attn_out, _weights = self.attn(x, x, x, need_weights=False)
        x = self.ffn(attn_out)
        pooled = x.mean(dim=1)
        return self.classifier(pooled)


class YamNetHeadModel(nn.Module):
    """YAMNet embeddings (ONNXRuntime) + small PyTorch classifier head.

    This module uses ONNXRuntime to extract a fixed-size embedding from a raw
    audio waveform using a YAMNet ONNX export, then feeds that embedding into a
    lightweight PyTorch MLP head for classification.

    The class is designed to be drop-in compatible with the existing Optuna
    harness, which expects a constructor signature of ``(label_num, hidden_dim,
    dropout_p)``.

    Notes:
        - ONNXRuntime inference is not differentiable, so only the PyTorch head
          trains.
        - The current implementation runs ONNX inference per sample (loops over
          batch dimension). This is simple and reliable but slower than batched
          inference.
        - The embedding dimension is assumed to be 1024, which is typical for
          YAMNet exports.

    Args:
        label_num: Number of output classes.
        hidden_dim: Hidden dimension of the MLP head.
        dropout_p: Dropout probability applied inside the head.

    Attributes:
        sample_rate: Sample rate passed to YAMNet (from ``toneai_config.SAMPLE_RATE``).
        yamnet: ONNXRuntime-backed YAMNet wrapper (:class:`toneai.ml.yamnet.YamNetONNX`).
        embedding_dim: Expected embedding dimensionality (defaults to 1024).
        head: PyTorch classifier head (MLP).

    Raises:
        ImportError: If ``onnxruntime`` is not installed and this model is
            instantiated.
        FileNotFoundError: If the ONNX model file is missing at the expected
            location (see :func:`toneai.ml.yamnet.get_default_yamnet_onnx_path`).
    """

    def __init__(self, label_num: int, hidden_dim: int = 128, dropout_p: float = 0.0):
        super().__init__()

        # Local imports to avoid making ONNX dependencies mandatory for all models.
        import numpy as np
        import torch as pt

        from toneai_config import SAMPLE_RATE
        from toneai.ml.yamnet import YamNetONNX, YamNetONNXConfig, get_default_yamnet_onnx_path

        self._np = np
        self._pt = pt
        self.sample_rate = int(SAMPLE_RATE)

        self.yamnet = YamNetONNX(YamNetONNXConfig(model_path=get_default_yamnet_onnx_path()))

        # Most YAMNet exports use 1024-d embeddings; if different, the first
        # forward pass will raise due to shape mismatch.
        self.embedding_dim = 1024

        self.head = nn.Sequential(
            nn.Linear(self.embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, label_num),
        )

    def forward(self, x):
        """Run a forward pass.

        Args:
            x: A batch of waveforms as a float tensor.
                Supported shapes:
                - ``(N, S)``
                - ``(N, 1, S)`` (will be squeezed to ``(N, S)``)
                where ``S`` is the number of audio samples.

        Returns:
            A tensor of logits with shape ``(N, label_num)``.

        Raises:
            ValueError: If ``x`` does not have shape ``(N,S)`` or ``(N,1,S)``.
        """
        pt = self._pt
        np = self._np

        if x.dim() == 3 and x.size(1) == 1:
            x = x.squeeze(1)
        elif x.dim() == 4 and x.size(1) == 1:
            # Some existing lab pipelines provide mel-spectrogram tensors
            # shaped (N, 1, F, T). Flatten to a 1D vector per sample so the
            # ONNX embedding extractor can still run.
            x = x.reshape(x.size(0), -1)
        if x.dim() != 2:
            raise ValueError(
                "YamNetHeadModel expected (N,S), (N,1,S), or (N,1,F,T) input; "
                f"got shape={tuple(x.shape)}"
            )

        # ONNXRuntime runs on CPU; convert each sample to numpy.
        embeddings = []
        for i in range(x.size(0)):
            wav = x[i]
            if wav.is_cuda or wav.device.type != 'cpu':
                wav = wav.detach().to('cpu')
            wav_np = wav.numpy().astype(np.float32).reshape(-1)
            emb = self.yamnet.get_embedding(waveform=wav_np, sample_rate=self.sample_rate)
            embeddings.append(emb)

        emb_np = np.stack(embeddings, axis=0).astype(np.float32)
        emb_t = pt.from_numpy(emb_np).to(x.device)
        return self.head(emb_t)
