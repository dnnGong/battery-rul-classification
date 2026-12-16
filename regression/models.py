"""Sequence regressors and feature order carried forward from Version 1."""
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    'capacity_ah', 'mean_voltage_v', 'mean_abs_current_a', 'mean_temperature_c',
    'max_temperature_c', 'discharge_duration_s', 'discharge_energy_wh', 'temperature_rise_c',
]
WINDOW = 20
SEEDS = (42, 7, 123)


class Regressor(nn.Module):
    def __init__(self, family, hidden, dropout):
        super().__init__()
        self.family = family
        if family == 'MLP':
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(WINDOW * len(FEATURES), hidden),
                                     nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
            return

        recurrent = {'RNN': nn.RNN, 'GRU': nn.GRU, 'LSTM': nn.LSTM, 'LSTM_attention': nn.LSTM}
        self.recurrent = recurrent[family](len(FEATURES), hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))
        if family == 'LSTM_attention':
            self.key = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        if self.family == 'MLP':
            return self.net(x).squeeze(-1)
        sequence, _ = self.recurrent(x)
        summary = sequence[:, -1]
        if self.family == 'LSTM_attention':
            # Luong general score, with the final hidden state as the query.
            scores = torch.bmm(self.key(sequence), summary.unsqueeze(-1))
            summary = (scores.softmax(dim=1) * sequence).sum(dim=1)
        return self.head(summary).squeeze(-1)


def metrics(y, p):
    return dict(mae=float(mean_absolute_error(y, p)), rmse=float(np.sqrt(mean_squared_error(y, p))),
                bias=float(np.mean(p - y)), n=len(y))
