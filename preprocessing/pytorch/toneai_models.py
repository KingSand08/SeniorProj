from torch import nn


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

<<<<<<<< HEAD:preprocessing/pytorch/toneai_models.py
        # Projects per-time-step feature vector (F) to hidden_dim.
        # LazyLinear lets us avoid hardcoding freq_bins (e.g., 64, 128, etc.)
        self.input_proj = nn.LazyLinear(hidden_dim)

        # GRU = recurrent layer (you can swap to nn.LSTM if you prefer)
        self.rnn = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout_p if dropout_p > 0 else 0.0,
            bidirectional=False,
        )

        self.dropout = nn.Dropout(dropout_p)
        self.linear = nn.Linear(hidden_dim, label_num)

    def forward(self, x):
        # Expected CNN-style input: [B, 1, F, T]
        if x.dim() == 4:
            # Remove channel dim -> [B, F, T]
            x = x.squeeze(1)

            # Convert to sequence format for RNN -> [B, T, F]
            x = x.transpose(1, 2)

        # If already [B, T, F], it will just proceed
        elif x.dim() != 3:
            raise ValueError(f"Expected input shape [B,1,F,T] or [B,T,F], got {tuple(x.shape)}")

        # Project features per timestep: [B, T, F] -> [B, T, hidden_dim]
        x = self.input_proj(x)

        # RNN output: out -> [B, T, hidden_dim]
        out, _ = self.rnn(x)

        # Use last timestep representation
        x = out[:, -1, :]

        x = self.dropout(x)
        logits = self.linear(x)
        return logits
========
        # keep this aligned with your CNN default flatten size:
        # CNN linear1 expects 128*5*9 = 5760 features
        input_dim = 128 * 5 * 9

        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(input_dim, 5504),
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
>>>>>>>> lab/cnn:toneai/pytorch/models.py
