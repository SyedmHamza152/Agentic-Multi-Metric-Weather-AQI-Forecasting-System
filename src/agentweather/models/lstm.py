"""Deep learning: an LSTM (PyTorch) that reads the last `lstm_seq_len` hourly steps and outputs all 24 horizons.

Leakage controls
  - the feature scaler (median fill, mean, std) is fitted on rows up to the last TRAINING origin only;
  - early stopping uses the last `lstm_es_frac` of the training period (with a 24 h gap), never the validation set;
  - each input window ends at its origin hour.
Regularisation: dropout before the output layer, weight decay, gradient clipping, early stopping.
Missing inputs are replaced by the training median (then scaled), which is documented as a limitation.
Needs the `torch` package.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from agentweather.models.base import ForecastModel, ModelUnavailable
from agentweather.models.data import feature_columns, target_matrix
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)
COLUMN_COVERAGE = 0.5


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ModelUnavailable("torch is not installed (pip install torch)") from exc
    return torch, nn


def _make_net(nn, n_features: int, hidden: int, out: int, dropout: float):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden, out)

        def forward(self, x):
            seq, _ = self.lstm(x)
            return self.fc(self.drop(seq[:, -1, :]))
    return Net()


class LstmModel(ForecastModel):
    family = "lstm"

    # ---- scaling and windows ----
    def _scaled_matrix(self, table: pd.DataFrame) -> np.ndarray:
        A = table[self.feature_cols].to_numpy(dtype=float)
        A = np.where(np.isnan(A), self.scaler["median"], A)
        return (A - self.scaler["mean"]) / self.scaler["std"]

    def _windows(self, table: pd.DataFrame, origins: pd.DatetimeIndex):
        A = self._scaled_matrix(table)
        L = self.cfg.lstm_seq_len
        pos = table.index.get_indexer(origins)
        ok = (pos >= L - 1)
        X = np.full((len(origins), L, A.shape[1]), np.nan, dtype=np.float32)
        for i in np.nonzero(ok)[0]:
            X[i] = A[pos[i] - L + 1: pos[i] + 1]
        return X, ok

    def fit(self, table: pd.DataFrame, train_origins: pd.DatetimeIndex) -> Dict[str, Any]:
        torch, nn = _torch()
        cfg = self.cfg
        torch.manual_seed(cfg.random_seed); np.random.seed(cfg.random_seed)
        cols = feature_columns(table, sequence=True)
        fit_rows = table.loc[table.index <= train_origins.max(), cols]      # scaler uses training period only
        keep = [c for c in cols if fit_rows[c].notna().mean() >= COLUMN_COVERAGE]
        if not keep:
            raise ModelUnavailable("no feature has enough data in the training rows")
        self.feature_cols = keep
        sub = fit_rows[keep]
        std = sub.std().replace(0, 1.0).fillna(1.0)
        self.scaler = {"median": sub.median().fillna(0.0).to_numpy(), "mean": sub.mean().fillna(0.0).to_numpy(),
                       "std": std.to_numpy()}

        X, ok = self._windows(table, train_origins)
        Y = self.codec.encode(target_matrix(table, self.metric, train_origins, self.horizon))
        keep_rows = ok & ~np.isnan(Y).any(axis=1)
        origins = train_origins[keep_rows]; X, Y = X[keep_rows], Y[keep_rows]
        n_es = int(len(origins) * cfg.lstm_es_frac)
        if n_es < 8 or len(origins) - n_es - cfg.gap_hours < 24:
            raise ModelUnavailable("too few rows for an early-stopping holdout inside the training period")
        cut = origins[len(origins) - n_es - 1]
        fit_mask = origins <= cut - pd.Timedelta(hours=cfg.gap_hours)
        es_mask = origins > cut
        self.is_prob = self.metric == "rain_probability"
        if self.is_prob:
            self.y_mean, self.y_std = np.zeros(Y.shape[1]), np.ones(Y.shape[1])
        else:
            self.y_mean, self.y_std = Y[fit_mask].mean(axis=0), np.where(Y[fit_mask].std(axis=0) == 0, 1.0, Y[fit_mask].std(axis=0))
        Yn = (Y - self.y_mean) / self.y_std

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = _make_net(nn, X.shape[2], cfg.lstm_hidden, Y.shape[1], cfg.lstm_dropout).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=cfg.lstm_lr, weight_decay=cfg.lstm_weight_decay)
        loss_fn = nn.BCEWithLogitsLoss() if self.is_prob else nn.MSELoss()
        tx = torch.tensor(X[fit_mask], device=device)
        ty = torch.tensor(Yn[fit_mask], dtype=torch.float32, device=device)
        ex = torch.tensor(X[es_mask], device=device)
        ey = torch.tensor(Yn[es_mask], dtype=torch.float32, device=device)
        gen = torch.Generator().manual_seed(cfg.random_seed)
        best, best_state, bad, history = float("inf"), None, 0, []
        for epoch in range(cfg.lstm_epochs):
            net.train()
            perm = torch.randperm(len(tx), generator=gen)
            for i in range(0, len(tx), cfg.lstm_batch_size):
                idx = perm[i:i + cfg.lstm_batch_size].to(device)
                opt.zero_grad()
                loss = loss_fn(net(tx[idx]), ty[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                es_loss = float(loss_fn(net(ex), ey))
            history.append(es_loss)
            if es_loss < best - 1e-6:
                best, bad = es_loss, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg.lstm_patience:
                    break
        net.load_state_dict(best_state)
        self.net = net.eval()
        self.params = {"seq_len": cfg.lstm_seq_len, "hidden": cfg.lstm_hidden, "dropout": cfg.lstm_dropout,
                       "weight_decay": cfg.lstm_weight_decay, "lr": cfg.lstm_lr, "epochs_run": len(history),
                       "best_epoch": int(np.argmin(history)) + 1, "best_es_loss": best}
        return {"best_params": self.params, "n_fit_rows": int(fit_mask.sum()), "n_es_rows": int(es_mask.sum()),
                "es_loss_history": history}

    def predict(self, table: pd.DataFrame, origins: pd.DatetimeIndex) -> np.ndarray:
        torch, _ = _torch()
        X, ok = self._windows(table, origins)
        out = np.full((len(origins), self.horizon), np.nan)
        if ok.any():
            device = next(self.net.parameters()).device
            with torch.no_grad():
                raw = self.net(torch.tensor(X[ok], device=device)).cpu().numpy()
            if self.is_prob:
                raw = 1.0 / (1.0 + np.exp(-raw))
            else:
                raw = raw * self.y_std + self.y_mean
            out[ok] = self.codec.decode(raw)
        return out

    def save(self, path: Path) -> None:
        torch, _ = _torch()
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path / "weights.pt")
        arrays = {k: v.tolist() for k, v in self.scaler.items()}
        self._write_info(path, {"scaler": arrays, "y_mean": self.y_mean.tolist(), "y_std": self.y_std.tolist(),
                                "is_prob": self.is_prob, "n_out": len(self.y_mean),
                                "seq_len": self.cfg.lstm_seq_len, "hidden": self.cfg.lstm_hidden})

    @classmethod
    def load(cls, path: Path) -> "LstmModel":
        torch, nn = _torch()
        from agentweather.config.settings import TrainingConfig
        info = cls._read_info(path)
        m = cls(info["metric"], TrainingConfig(lstm_seq_len=info["seq_len"], lstm_hidden=info["hidden"]), info["horizon"])
        m.feature_cols, m.params = info["feature_cols"], info["params"]
        m.scaler = {k: np.asarray(v, dtype=float) for k, v in info["scaler"].items()}
        m.y_mean, m.y_std, m.is_prob = np.asarray(info["y_mean"]), np.asarray(info["y_std"]), info["is_prob"]
        net = _make_net(nn, len(m.feature_cols), info["hidden"], info["n_out"], 0.0)
        net.load_state_dict(torch.load(Path(path) / "weights.pt", map_location="cpu"))
        m.net = net.eval()
        return m
