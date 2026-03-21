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
