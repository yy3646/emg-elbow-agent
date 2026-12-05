"""A causal TCN. Valid convolutions exclude context outside each window."""
import torch
from torch import nn


class AngleTCN(nn.Module):
    def __init__(self, history):
        super().__init__()
        self.history = history
        layers = []
        channels = 1
        for dilation in (1, 2, 4, 8):
            layers.extend([nn.Conv1d(channels, 16, 3, dilation=dilation), nn.ReLU()])
            channels = 16
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Conv1d(32, 1, 1)

    def forward(self, x):
        # A local feature ends at sample 30. Pool only features fully inside the history.
        z = self.encoder(x[:, None, :])
        width = self.history - 30
        mean = nn.functional.avg_pool1d(z, width, stride=1)
        return self.head(torch.cat((mean, z[:, :, width - 1:]), dim=1))[:, 0, :]
