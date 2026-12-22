"""Direct multi-step recurrent baselines sharing the repository's forecast API."""

from torch import nn


class RecurrentForecast(nn.Module):
    def __init__(self, configs, cell, convolution=False):
        super().__init__()
        hidden = configs.d_model
        self.channels = configs.enc_in
        self.horizon = configs.pred_len
        self.conv = (
            nn.Sequential(nn.Conv1d(self.channels, hidden, kernel_size=3, padding=1), nn.ReLU())
            if convolution
            else None
        )
        self.encoder = cell(
            hidden if convolution else self.channels,
            hidden,
            num_layers=configs.e_layers,
            batch_first=True,
            dropout=configs.dropout if configs.e_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(configs.dropout), nn.Linear(hidden, self.horizon * self.channels)
        )

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        x = x_enc
        if self.conv is not None:
            x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        sequence, _ = self.encoder(x)
        return self.head(sequence[:, -1]).reshape(len(x), self.horizon, self.channels)
