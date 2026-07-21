"""Uncertainty quantification (Task 10): MC-Dropout (default) or ensemble.

MC-Dropout: keep Dropout layers in train mode at inference, run T stochastic
forward passes, report mean prediction and std as the epistemic uncertainty.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import config as C
from src.hftm.train import get_device


def _enable_dropout_only(model: nn.Module):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


@torch.no_grad()
def mc_dropout_predict(model, X, y_scaler=None, T=None, batch=8192,
                       seed=123, basis=None, k=None):
    """Returns (mean (N,6), std (N,6)) in physical units.

    Two calling conventions:
      - y_scaler given, basis/k None : model(X) -> standardized output,
        inverse-transformed with y_scaler (the old direct-regression head).
      - basis and k given : model(X, basis, k) -> already-physical output
        (PhysicsTBNN's tensor-basis reconstruction head); y_scaler unused.
    """
    T = C.MC_PASSES if T is None else T
    device = get_device()
    model = model.to(device)
    _enable_dropout_only(model)
    torch.manual_seed(seed)
    sums = np.zeros((len(X), 6))
    sq = np.zeros((len(X), 6))
    for _ in range(T):
        outs = []
        for i in range(0, len(X), batch):
            xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32,
                                 device=device)
            if basis is not None:
                Bb = torch.as_tensor(basis[i:i + batch], dtype=torch.float32,
                                     device=device)
                kb = torch.as_tensor(k[i:i + batch, None], dtype=torch.float32,
                                     device=device)
                outs.append(model(xb, Bb, kb).cpu().numpy())
            else:
                outs.append(model(xb).cpu().numpy())
        y = np.concatenate(outs, axis=0)
        if basis is None:
            y = y_scaler.inverse_transform(y)
        sums += y
        sq += y ** 2
    mean = sums / T
    var = np.maximum(sq / T - mean ** 2, 0.0)
    model.eval()
    return mean, np.sqrt(var)


def coverage(y_true, mean, std, n_sigma=2.0) -> np.ndarray:
    """% of true values inside mean +/- n_sigma*std, per component."""
    inside = np.abs(y_true - mean) <= n_sigma * std
    return 100.0 * inside.mean(axis=0)
