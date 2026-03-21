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
            nn.Linear(in_features=256*4*6, out_features=hidden_dim * 4),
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
            nn.BatchNorm1d(hidden_dim * 4),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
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