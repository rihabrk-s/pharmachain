"""Modeles PyTorch : SimpleRNN et LSTM pour la prevision multi-pas.

Les deux partagent une tete MLP configurable : nombre de couches denses,
nombre de neurones par couche et fonction d'activation (ReLU/Tanh/Sigmoid).
La prevision sur l'horizon complet (jusqu'a 5840 pas) est assuree par une
strategie recursive/par blocs (cf. forecasting/forecaster.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn

_ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}


def _build_head(hidden_size, horizon, dense_layers, dense_units, activation, dropout):
    act = _ACTIVATIONS.get(str(activation).lower(), nn.Tanh)
    layers = []
    in_dim = hidden_size
    for _ in range(max(0, int(dense_layers))):
        layers += [nn.Linear(in_dim, dense_units), act(), nn.Dropout(dropout)]
        in_dim = dense_units
    layers.append(nn.Linear(in_dim, horizon))
    return nn.Sequential(*layers)


class SimpleRNNForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1, dropout=0.1,
                 horizon=8, dense_layers=1, dense_units=32, activation="tanh"):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True, nonlinearity="tanh",
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = _build_head(hidden_size, horizon, dense_layers, dense_units,
                                activation, dropout)

    def forward(self, x):                 # x: (B, seq_len, input_size)
        out, _ = self.rnn(x)
        last = self.drop(out[:, -1, :])
        return self.head(last)


class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1, dropout=0.1,
                 horizon=8, dense_layers=1, dense_units=32, activation="tanh"):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = _build_head(hidden_size, horizon, dense_layers, dense_units,
                                activation, dropout)

    def forward(self, x):
        out, _ = self.lstm(x)
        last = self.drop(out[:, -1, :])
        return self.head(last)


def build_model(kind: str, **kwargs) -> nn.Module:
    kind = kind.lower()
    if kind in ("simplernn", "rnn"):
        return SimpleRNNForecaster(**kwargs)
    if kind == "lstm":
        return LSTMForecaster(**kwargs)
    raise ValueError(f"Modele inconnu: {kind}")
