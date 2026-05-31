"""Reference CRNN model structure for cropped technical text lines.

The original private project included additional training, inference,
dataset, and integration code. This file keeps only the public model shape.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class BidirectionalLSTM(nn.Module):
    def __init__(self, n_in: int, n_hidden: int, n_out: int) -> None:
        super().__init__()
        self.rnn = nn.LSTM(n_in, n_hidden, bidirectional=True)
        self.linear = nn.Linear(n_hidden * 2, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        recurrent, _ = self.rnn(x)
        steps, batch, hidden = recurrent.size()
        output = self.linear(recurrent.view(steps * batch, hidden))
        return output.view(steps, batch, -1)


class CRNN(nn.Module):
    """CNN feature extractor followed by sequence modeling for CTC decoding."""

    def __init__(
        self,
        img_h: int,
        num_channels: int,
        num_classes: int,
        hidden_size: int = 256,
    ) -> None:
        super().__init__()
        if img_h % 16 != 0:
            raise ValueError("img_h should be a multiple of 16")

        self.cnn = nn.Sequential(
            nn.Conv2d(num_channels, 64, 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)),
            nn.Conv2d(256, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)),
            nn.Conv2d(512, 512, 2, 1, 0),
            nn.ReLU(True),
        )

        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, hidden_size, hidden_size),
            BidirectionalLSTM(hidden_size, hidden_size, num_classes),
        )
        self._init_output_head()

    def _init_output_head(self) -> None:
        output_linear = self.rnn[-1].linear
        if output_linear.bias is not None:
            nn.init.zeros_(output_linear.bias)
            output_linear.bias.data[0] = -3.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.cnn(x)
        _, _, height, width = conv.size()
        if height != 1:
            conv = F.adaptive_avg_pool2d(conv, (1, width))
        conv = conv.squeeze(2)
        conv = conv.permute(2, 0, 1)
        return self.rnn(conv)
