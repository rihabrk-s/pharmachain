"""
Moteur de prevision multi-pas (SimpleRNN / LSTM).

Points cles exiges par le sujet :

* Fenetre d'entree (seq_len) distincte de l'horizon de sortie (horizon).
* Decoupage chronologique train / val / test SANS fuite temporelle
  (le scaler est ajuste uniquement sur le train ; les fenetres de validation
  et de test n'empietent pas sur les periodes anterieures).
* Horizon complet (jusqu'a 5840 pas) atteint par une STRATEGIE RECURSIVE PAR
  BLOCS : le modele predit un bloc de ``horizon`` pas, qui est reinjecte en
  entree pour predire le bloc suivant, et ainsi de suite. Limite documentee :
  accumulation d'erreur sur les horizons lointains (cf. README).

Entrainement volontairement court (quelques epoques) pour rester executable
dans le temps imparti ; tous les hyperparametres sont configurables.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import settings as cfg
from models.rnn_model import build_model
from utils.metrics import all_metrics


def set_seed(seed: int = cfg.RANDOM_SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


class StandardScaler1D:
    """Scaler ajuste sur le train uniquement (evite la fuite)."""

    def __init__(self):
        self.mean_ = 0.0
        self.std_ = 1.0

    def fit(self, x):
        self.mean_ = float(np.mean(x))
        self.std_ = float(np.std(x) + 1e-8)
        return self

    def transform(self, x):
        return (np.asarray(x, float) - self.mean_) / self.std_

    def inverse(self, x):
        return np.asarray(x, float) * self.std_ + self.mean_


def _make_windows(series: np.ndarray, seq_len: int, horizon: int):
    """Construit les paires (fenetre, bloc cible)."""
    X, Y = [], []
    for i in range(len(series) - seq_len - horizon + 1):
        X.append(series[i:i + seq_len])
        Y.append(series[i + seq_len:i + seq_len + horizon])
    X = np.asarray(X, dtype=np.float32)[..., None]  # (N, seq_len, 1)
    Y = np.asarray(Y, dtype=np.float32)             # (N, horizon)
    return X, Y


def split_series(series: np.ndarray, train_ratio: float, val_ratio: float):
    """Decoupage chronologique en indices de coupe."""
    n = len(series)
    i_tr = int(n * train_ratio)
    i_va = int(n * (train_ratio + val_ratio))
    return i_tr, i_va


def prepare_data(series: np.ndarray, seq_len: int, horizon: int,
                 train_ratio: float, val_ratio: float):
    """Prepare les tenseurs train/val/test sans fuite temporelle."""
    i_tr, i_va = split_series(series, train_ratio, val_ratio)

    scaler = StandardScaler1D().fit(series[:i_tr])  # fit sur train seulement
    s = scaler.transform(series)

    # Les fenetres de val/test commencent apres l'indice de coupe (decalage
    # de seq_len pour ne pas melanger les periodes).
    Xtr, Ytr = _make_windows(s[:i_tr], seq_len, horizon)
    Xva, Yva = _make_windows(s[i_tr - seq_len:i_va], seq_len, horizon)
    Xte, Yte = _make_windows(s[i_va - seq_len:], seq_len, horizon)
    return dict(scaler=scaler, splits=(i_tr, i_va),
                train=(Xtr, Ytr), val=(Xva, Yva), test=(Xte, Yte))


def train_model(kind: str, data: dict, config: dict, progress=None,
                patience=None, sample_frac=1.0, stop_event=None, epoch_cb=None):
    """Entraine un modele et retourne (model, history, metrics_test).

    Parametres additionnels (pour la recherche d'hyperparametres rapide) :
      - patience    : early stopping (nb d'epoques sans amelioration val).
      - sample_frac : sous-echantillonnage des fenetres d'entrainement (<1).
      - stop_event  : threading.Event pour interrompre proprement.
      - epoch_cb(epoch, val_loss) : callback par epoque (peut lever une
        exception pour declencher le pruning Optuna).
    """
    set_seed()
    device = "cpu"
    Xtr, Ytr = data["train"]
    Xva, Yva = data["val"]
    Xte, Yte = data["test"]

    # sous-echantillonnage pour accelerer la recherche
    if sample_frac < 1.0 and len(Xtr) > 50:
        rng = np.random.default_rng(cfg.RANDOM_SEED)
        n = max(50, int(len(Xtr) * sample_frac))
        idx = rng.choice(len(Xtr), size=n, replace=False)
        Xtr, Ytr = Xtr[idx], Ytr[idx]

    horizon = config["horizon"]
    model = build_model(
        kind, input_size=1, hidden_size=config["hidden_size"],
        num_layers=config["num_layers"], dropout=config["dropout"],
        horizon=horizon,
        dense_layers=config.get("dense_layers", 1),
        dense_units=config.get("dense_units", 32),
        activation=config.get("activation", "tanh"),
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    loss_fn = nn.MSELoss()

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
        batch_size=config["batch_size"], shuffle=True)
    va_x = torch.from_numpy(Xva)
    va_y = torch.from_numpy(Yva)

    history = dict(train_loss=[], val_loss=[])
    best_val = float("inf")
    best_state = None
    no_improve = 0
    import copy as _copy
    for epoch in range(config["epochs"]):
        if stop_event is not None and stop_event.is_set():
            break
        model.train()
        ep_loss = 0.0
        for xb, yb in tr_loader:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(xb)
        ep_loss /= len(tr_loader.dataset)

        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(va_x), va_y).item()
        history["train_loss"].append(ep_loss)
        history["val_loss"].append(vloss)
        if progress:
            progress(epoch + 1, config["epochs"], ep_loss, vloss)
        if epoch_cb is not None:
            epoch_cb(epoch, vloss)   # peut lever (pruning)

        # early stopping + conservation du meilleur etat
        if vloss < best_val - 1e-6:
            best_val = vloss
            best_state = _copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if patience is not None and no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    scaler = data["scaler"]
    model.eval()
    with torch.no_grad():
        pred_te = model(torch.from_numpy(Xte)).numpy()
    metrics = all_metrics(scaler.inverse(Yte).ravel(),
                          scaler.inverse(pred_te).ravel())
    return model, history, metrics


def block_forecast_region(model, series: np.ndarray, scaler: StandardScaler1D,
                          seq_len: int, horizon: int, start_idx: int):
    """Prevision par blocs sur la region [start_idx:] du serie.

    Pour chaque bloc de ``horizon`` pas (ex: une journee), la fenetre d'entree
    est constituee des ``seq_len`` pas REELS precedents (strategie Direct
    Multi-Horizon journaliere, sans fuite : seules les valeurs anterieures au
    bloc predit sont utilisees). Retourne (preds, trues) alignes, en echelle
    d'origine.
    """
    import torch
    model.eval()
    s = scaler.transform(series)
    preds, trues = [], []
    i = max(start_idx, seq_len)
    with torch.no_grad():
        while i + horizon <= len(series):
            x = torch.tensor(s[i - seq_len:i], dtype=torch.float32)[None, :, None]
            block = model(x).numpy().ravel()
            preds.extend(block.tolist())
            trues.extend(s[i:i + horizon].tolist())
            i += horizon
    preds = scaler.inverse(np.array(preds))
    trues = scaler.inverse(np.array(trues))
    return preds, trues


def recursive_forecast(model, series: np.ndarray, scaler: StandardScaler1D,
                       seq_len: int, horizon: int, n_steps: int) -> np.ndarray:
    """Prevision recursive par blocs sur ``n_steps`` pas.

    Part de la derniere fenetre connue, predit un bloc de ``horizon`` pas, le
    reinjecte, et repete jusqu'a couvrir ``n_steps``. Retourne un vecteur en
    echelle d'origine.
    """
    model.eval()
    s = scaler.transform(series)
    window = list(s[-seq_len:])
    preds = []
    with torch.no_grad():
        while len(preds) < n_steps:
            x = torch.tensor(np.array(window[-seq_len:], dtype=np.float32))[None, :, None]
            block = model(x).numpy().ravel()
            preds.extend(block.tolist())
            window.extend(block.tolist())
    preds = np.array(preds[:n_steps])
    return scaler.inverse(preds)
