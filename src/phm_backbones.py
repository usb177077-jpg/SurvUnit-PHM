"""Four diverse, domain-authentic PHM prognostics backbones supporting IPCW sample weights.

1. QuantileHGB: Histogram Gradient-Boosted Quantile Regression Trees (tabular SOTA).
2. DeepEnsembleMLP: 5-member heteroscedastic MLP ensemble with Gaussian NLL (Basora et al. 2025 RESS).
3. CNNGRUQuantile: Sliding-window 1D-CNN + GRU sequence model trained with multi-quantile pinball loss.
4. BiLSTMQuantile: Sliding-window Bidirectional LSTM with temporal attention & multi-quantile pinball loss.

All backbones produce both:
- central two-sided quantiles (q_lo_2s at alpha/2, y_med at 0.50, q_hi_2s at 1 - alpha/2), AND
- safety-critical one-sided lower quantile (q_lo_1s at alpha),
and run cleanly and reproducibly across CPU and GPU platforms (`SURVUNIT_DEVICE` env override; defaults to `"cpu"` for safe multiprocessing).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from data_loader import UnitRecord


@dataclass
class DualPredictionBundle:
    y_true: np.ndarray
    y_point: np.ndarray
    q_lo_2s: np.ndarray    # alpha / 2 quantile
    q_hi_2s: np.ndarray    # 1 - alpha / 2 quantile
    q_lo_1s: np.ndarray    # alpha quantile (for one-sided safety lower bound)
    unit_ids: np.ndarray
    cycles: np.ndarray
    stage_proxy: np.ndarray  # strictly causal proxy (elapsed cycle)


def stack_units_weighted(
    units: List[UnitRecord],
    unit_weights: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stack tabular unit features with optional IPCW/equal-unit sample weights."""
    Xs, ys, uids, cycs, sw = [], [], [], [], []
    for u in units:
        m = len(u.rul)
        Xs.append(u.features)
        ys.append(u.rul)
        uids.append(np.full(m, u.unit_id, dtype=object))
        cycs.append(u.cycles)
        w_u = 1.0 if unit_weights is None else float(unit_weights.get(u.unit_id, 1.0))
        # Equalize weight per unit divided across its cycles, scaled by IPCW weight w_u
        sw.append(np.full(m, w_u / max(m, 1), dtype=np.float64))
    sample_w = np.concatenate(sw)
    sample_w = sample_w / max(float(sample_w.mean()), 1e-12)
    return (
        np.vstack(Xs),
        np.concatenate(ys),
        np.concatenate(uids),
        np.concatenate(cycs),
        sample_w,
    )


def build_sequence_windows(
    units: List[UnitRecord],
    window: int = 30,
    scaler: Optional[StandardScaler] = None,
    unit_weights: Optional[Dict[str, float]] = None,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Build strictly causal left-padded sliding windows of length W for each unit."""
    if scaler is None:
        all_X = np.vstack([u.features for u in units])
        scaler = StandardScaler().fit(all_X)

    seqs, ys, uids, cycs, sw = [], [], [], [], []
    for u in units:
        Xs = np.clip(scaler.transform(u.features), -10.0, 10.0).astype(np.float32)
        T, D = Xs.shape
        # Left-pad with first cycle so every cycle t >= 1 has a causal window of length W
        pad = np.repeat(Xs[:1], window - 1, axis=0)
        Xp = np.vstack([pad, Xs])
        idx_list = list(range(0, T, stride))
        if idx_list[-1] != T - 1:
            idx_list.append(T - 1)
        u_seqs = np.stack([Xp[i : i + window] for i in idx_list], axis=0)
        u_y = u.rul[idx_list]
        u_c = u.cycles[idx_list]
        w_u = 1.0 if unit_weights is None else float(unit_weights.get(u.unit_id, 1.0))
        seqs.append(u_seqs)
        ys.append(u_y)
        uids.append(np.full(len(idx_list), u.unit_id, dtype=object))
        cycs.append(u_c)
        sw.append(np.full(len(idx_list), w_u / max(len(idx_list), 1), dtype=np.float64))

    sample_w = np.concatenate(sw)
    sample_w = sample_w / max(float(sample_w.mean()), 1e-12)
    return (
        np.concatenate(seqs, axis=0),
        np.concatenate(ys),
        np.concatenate(uids),
        np.concatenate(cycs),
        sample_w,
        scaler,
    )


# ---------------------------------------------------------------------------
# Backbone 1: Quantile HGB (Gradient Boosted Trees)
# ---------------------------------------------------------------------------

class QuantileHGB:
    def __init__(self, alpha: float = 0.10, max_iter: int = 140, max_depth: int = 6, seed: int = 42):
        self.alpha = alpha
        self.m_med = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.50, max_iter=max_iter,
            max_depth=max_depth, learning_rate=0.06, random_state=seed,
        )
        self.m_lo2 = HistGradientBoostingRegressor(
            loss="quantile", quantile=alpha / 2.0, max_iter=max_iter,
            max_depth=max_depth, learning_rate=0.06, random_state=seed + 1,
        )
        self.m_hi2 = HistGradientBoostingRegressor(
            loss="quantile", quantile=1.0 - alpha / 2.0, max_iter=max_iter,
            max_depth=max_depth, learning_rate=0.06, random_state=seed + 2,
        )
        self.m_lo1 = HistGradientBoostingRegressor(
            loss="quantile", quantile=alpha, max_iter=max_iter,
            max_depth=max_depth, learning_rate=0.06, random_state=seed + 3,
        )

    def fit(self, train_units: List[UnitRecord], unit_weights: Optional[Dict[str, float]] = None) -> "QuantileHGB":
        X, y, _, _, sw = stack_units_weighted(train_units, unit_weights)
        self.m_med.fit(X, y, sample_weight=sw)
        self.m_lo2.fit(X, y, sample_weight=sw)
        self.m_hi2.fit(X, y, sample_weight=sw)
        self.m_lo1.fit(X, y, sample_weight=sw)
        return self

    def predict_units(self, units: List[UnitRecord]) -> DualPredictionBundle:
        X, y, uids, cycs, _ = stack_units_weighted(units, None)
        med = np.maximum(0.0, self.m_med.predict(X))
        lo2 = np.maximum(0.0, np.minimum(self.m_lo2.predict(X), med))
        hi2 = np.maximum(med, self.m_hi2.predict(X))
        lo1 = np.maximum(0.0, np.minimum(self.m_lo1.predict(X), med))
        return DualPredictionBundle(
            y_true=y, y_point=med, q_lo_2s=lo2, q_hi_2s=hi2, q_lo_1s=lo1,
            unit_ids=uids, cycles=cycs, stage_proxy=cycs,
        )


# ---------------------------------------------------------------------------
# Backbone 2: Deep Heteroscedastic Ensemble MLP (5 members, Gaussian NLL)
# ---------------------------------------------------------------------------

class _HeteroMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.mu = nn.Linear(hidden, 1)
        self.log_var = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu = self.mu(h).squeeze(-1)
        lv = torch.clamp(self.log_var(h).squeeze(-1), -6.0, 6.0)
        return mu, lv


class DeepEnsembleMLP:
    def __init__(
        self,
        alpha: float = 0.10,
        n_members: int = 5,
        hidden: int = 64,
        epochs: int = 25,
        batch_size: int = 512,
        lr: float = 3e-3,
        seed: int = 42,
    ):
        self.alpha = alpha
        self.n_members = n_members
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.device = torch.device(os.environ.get("SURVUNIT_DEVICE", "cpu"))
        self.scaler: Optional[StandardScaler] = None
        self.y_scale: float = 1.0
        self.models: List[_HeteroMLP] = []

    def fit(self, train_units: List[UnitRecord], unit_weights: Optional[Dict[str, float]] = None) -> "DeepEnsembleMLP":
        X, y, _, _, sw = stack_units_weighted(train_units, unit_weights)
        self.scaler = StandardScaler().fit(X)
        Xs = np.clip(self.scaler.transform(X), -10.0, 10.0).astype(np.float32)
        self.y_scale = max(float(np.std(y)), 1.0)
        ys = (y / self.y_scale).astype(np.float32)
        sw_t = torch.tensor(sw.astype(np.float32), device=self.device)
        Xt = torch.tensor(Xs, device=self.device)
        yt = torch.tensor(ys, device=self.device)

        self.models = []
        n = len(Xs)
        for m in range(self.n_members):
            torch.manual_seed(self.seed + 101 * m)
            rng = np.random.default_rng(self.seed + 101 * m)
            net = _HeteroMLP(Xs.shape[1], self.hidden).to(self.device)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
            net.train()
            for _ in range(self.epochs):
                perm = rng.permutation(n)
                for start in range(0, n, self.batch_size):
                    idx = perm[start : start + self.batch_size]
                    xb, yb, wb = Xt[idx], yt[idx], sw_t[idx]
                    mu, lv = net(xb)
                    nll = 0.5 * (lv + (yb - mu) ** 2 * torch.exp(-lv))
                    loss = (nll * wb).mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
            net.eval()
            self.models.append(net)
        return self

    def predict_units(self, units: List[UnitRecord]) -> DualPredictionBundle:
        X, y, uids, cycs, _ = stack_units_weighted(units, None)
        Xs = np.clip(self.scaler.transform(X), -10.0, 10.0).astype(np.float32)
        Xt = torch.tensor(Xs, device=self.device)
        mus, vars_ = [], []
        with torch.no_grad():
            for net in self.models:
                mu, lv = net(Xt)
                mus.append(mu.detach().cpu().numpy() * self.y_scale)
                vars_.append(np.exp(lv.detach().cpu().numpy()) * (self.y_scale ** 2))
        mus_arr = np.stack(mus, axis=0)
        vars_arr = np.stack(vars_, axis=0)
        mean = np.maximum(0.0, mus_arr.mean(axis=0))
        total_var = vars_arr.mean(axis=0) + mus_arr.var(axis=0)
        std = np.sqrt(np.maximum(total_var, 1.0))

        z2 = float(norm.ppf(1.0 - self.alpha / 2.0))
        z1 = float(norm.ppf(1.0 - self.alpha))
        lo2 = np.maximum(0.0, mean - z2 * std)
        hi2 = np.maximum(mean, mean + z2 * std)
        lo1 = np.maximum(0.0, mean - z1 * std)
        return DualPredictionBundle(
            y_true=y, y_point=mean, q_lo_2s=lo2, q_hi_2s=hi2, q_lo_1s=lo1,
            unit_ids=uids, cycles=cycs, stage_proxy=cycs,
        )


# ---------------------------------------------------------------------------
# Multi-Quantile Pinball Loss Helper for Sequence Models
# ---------------------------------------------------------------------------

def _multi_quantile_loss(
    preds: torch.Tensor, target: torch.Tensor, quantiles: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    # preds: (B, Q), target: (B,), quantiles: (Q,), weights: (B,)
    diff = target.unsqueeze(1) - preds
    pinball = torch.maximum(quantiles * diff, (quantiles - 1.0) * diff)
    return (pinball.mean(dim=1) * weights).mean()


# ---------------------------------------------------------------------------
# Backbone 3: 1D-CNN + GRU Multi-Quantile Sequence Network
# ---------------------------------------------------------------------------

class _CNNGRUNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 48, n_quantiles: int = 4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, D)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(h)
        return self.head(out[:, -1, :])


class CNNGRUQuantile:
    def __init__(
        self,
        alpha: float = 0.10,
        window: int = 30,
        hidden: int = 48,
        epochs: int = 18,
        batch_size: int = 256,
        lr: float = 2e-3,
        train_stride: int = 2,
        seed: int = 42,
    ):
        self.alpha = alpha
        self.window = window
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.train_stride = train_stride
        self.seed = seed
        self.quantiles = [alpha / 2.0, alpha, 0.50, 1.0 - alpha / 2.0]
        self.scaler: Optional[StandardScaler] = None
        self.y_scale: float = 1.0
        self.net: Optional[_CNNGRUNet] = None
        self.device = torch.device(os.environ.get("SURVUNIT_DEVICE", "cpu"))

    def fit(self, train_units: List[UnitRecord], unit_weights: Optional[Dict[str, float]] = None) -> "CNNGRUQuantile":
        seqs, y, _, _, sw, self.scaler = build_sequence_windows(
            train_units, window=self.window, scaler=None,
            unit_weights=unit_weights, stride=self.train_stride,
        )
        self.y_scale = max(float(np.std(y)), 1.0)
        ys = (y / self.y_scale).astype(np.float32)

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = _CNNGRUNet(seqs.shape[2], self.hidden, len(self.quantiles)).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        q_t = torch.tensor(self.quantiles, dtype=torch.float32, device=self.device)

        n = len(seqs)
        self.net.train()
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = torch.tensor(seqs[idx], device=self.device)
                yb = torch.tensor(ys[idx], device=self.device)
                wb = torch.tensor(sw[idx].astype(np.float32), device=self.device)
                pred = self.net(xb)
                loss = _multi_quantile_loss(pred, yb, q_t, wb)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
        self.net.eval()
        return self

    def predict_units(self, units: List[UnitRecord]) -> DualPredictionBundle:
        seqs, y, uids, cycs, _, _ = build_sequence_windows(
            units, window=self.window, scaler=self.scaler, unit_weights=None, stride=1,
        )
        preds_all = []
        with torch.no_grad():
            for start in range(0, len(seqs), 512):
                xb = torch.tensor(seqs[start : start + 512], device=self.device)
                preds_all.append(self.net(xb).cpu().numpy() * self.y_scale)
        P = np.vstack(preds_all)
        med = np.maximum(0.0, P[:, 2])
        lo2 = np.maximum(0.0, np.minimum(P[:, 0], med))
        lo1 = np.maximum(0.0, np.minimum(P[:, 1], med))
        hi2 = np.maximum(med, P[:, 3])
        return DualPredictionBundle(
            y_true=y, y_point=med, q_lo_2s=lo2, q_hi_2s=hi2, q_lo_1s=lo1,
            unit_ids=uids, cycles=cycs, stage_proxy=cycs,
        )


# ---------------------------------------------------------------------------
# Backbone 4: Bidirectional LSTM with Temporal Attention Pooling
# ---------------------------------------------------------------------------

class _BiLSTMAttnNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 40, n_quantiles: int = 4):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        w = torch.softmax(self.attn(out), dim=1)
        ctx = (out * w).sum(dim=1)
        return self.head(ctx)


class BiLSTMQuantile:
    def __init__(
        self,
        alpha: float = 0.10,
        window: int = 30,
        hidden: int = 40,
        epochs: int = 18,
        batch_size: int = 256,
        lr: float = 2e-3,
        train_stride: int = 2,
        seed: int = 42,
    ):
        self.alpha = alpha
        self.window = window
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.train_stride = train_stride
        self.seed = seed
        self.quantiles = [alpha / 2.0, alpha, 0.50, 1.0 - alpha / 2.0]
        self.scaler: Optional[StandardScaler] = None
        self.y_scale: float = 1.0
        self.net: Optional[_BiLSTMAttnNet] = None
        self.device = torch.device(os.environ.get("SURVUNIT_DEVICE", "cpu"))

    def fit(self, train_units: List[UnitRecord], unit_weights: Optional[Dict[str, float]] = None) -> "BiLSTMQuantile":
        seqs, y, _, _, sw, self.scaler = build_sequence_windows(
            train_units, window=self.window, scaler=None,
            unit_weights=unit_weights, stride=self.train_stride,
        )
        self.y_scale = max(float(np.std(y)), 1.0)
        ys = (y / self.y_scale).astype(np.float32)

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = _BiLSTMAttnNet(seqs.shape[2], self.hidden, len(self.quantiles)).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        q_t = torch.tensor(self.quantiles, dtype=torch.float32, device=self.device)

        n = len(seqs)
        self.net.train()
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = torch.tensor(seqs[idx], device=self.device)
                yb = torch.tensor(ys[idx], device=self.device)
                wb = torch.tensor(sw[idx].astype(np.float32), device=self.device)
                pred = self.net(xb)
                loss = _multi_quantile_loss(pred, yb, q_t, wb)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
        self.net.eval()
        return self

    def predict_units(self, units: List[UnitRecord]) -> DualPredictionBundle:
        seqs, y, uids, cycs, _, _ = build_sequence_windows(
            units, window=self.window, scaler=self.scaler, unit_weights=None, stride=1,
        )
        preds_all = []
        with torch.no_grad():
            for start in range(0, len(seqs), 512):
                xb = torch.tensor(seqs[start : start + 512], device=self.device)
                preds_all.append(self.net(xb).cpu().numpy() * self.y_scale)
        P = np.vstack(preds_all)
        med = np.maximum(0.0, P[:, 2])
        lo2 = np.maximum(0.0, np.minimum(P[:, 0], med))
        lo1 = np.maximum(0.0, np.minimum(P[:, 1], med))
        hi2 = np.maximum(med, P[:, 3])
        return DualPredictionBundle(
            y_true=y, y_point=med, q_lo_2s=lo2, q_hi_2s=hi2, q_lo_1s=lo1,
            unit_ids=uids, cycles=cycs, stage_proxy=cycs,
        )
