import torch
import torch.nn as nn
from attention import attentiveConv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AttentionCNN(nn.Module):
    def __init__(self):
        super(AttentionCNN, self).__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.layer1 = nn.Sequential(
            attentiveConv(
                in_channels=64, out_channels=96, k_size=3, dk=32, dv=32, nh=4
            ),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.layer2 = nn.Sequential(
            attentiveConv(
                in_channels=96, out_channels=128, k_size=3, dk=64, dv=32, nh=4
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = 128

    def forward(self, x):
        x = self.downsample(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return x


class TemporalLSTM(nn.Module):
    def __init__(self, input_size=128, hidden_size=512, num_layers=2, num_classes=5):
        super(TemporalLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.5,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.classifier(lstm_out)
        return out


class ContentModerationModel(nn.Module):
    def __init__(self, num_classes=5, seq_len=16):
        super(ContentModerationModel, self).__init__()
        self.cnn = AttentionCNN()
        self.lstm = TemporalLSTM(
            input_size=128, hidden_size=512, num_classes=num_classes
        )
        self.seq_len = seq_len

    def forward(self, x):
        batch, seq_len, C, H, W = x.shape
        x = x.view(batch * seq_len, C, H, W)
        features = self.cnn(x)
        features = features.view(batch, seq_len, -1)
        out = self.lstm(features)
        return out
