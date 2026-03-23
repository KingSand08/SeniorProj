from torch import nn


class YamNetHeadModel(nn.Module):
    """YAMNet (ONNXRuntime) embeddings + small PyTorch classifier head.

    This model is compatible with the existing Optuna harness, which expects a
    constructor signature of (label_num, hidden_dim, dropout_p).

    Input:
        - waveform tensors from `ToneAudioWaveDataset(transformation=None)`:
          (N, 1, num_samples) or (N, num_samples)
    """

    def __init__(self, label_num: int, hidden_dim: int = 128, dropout_p: float = 0.0):
        super().__init__()

        # Local imports to avoid making ONNX dependencies mandatory for all models.
        import numpy as np
        import torch as pt

        from toneai_config import SAMPLE_RATE
        from toneai.yamnet.loader import get_default_yamnet_onnx_path
        from toneai.yamnet.onnx import YamNetONNX, YamNetONNXConfig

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
        pt = self._pt
        np = self._np

        if x.dim() == 3 and x.size(1) == 1:
            x = x.squeeze(1)
        if x.dim() != 2:
            raise ValueError(f"YamNetHeadModel expected (N,S) or (N,1,S) waveform input; got shape={tuple(x.shape)}")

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


class CNNNetwork(nn.Module):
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

class RNNModel(nn.Module):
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

