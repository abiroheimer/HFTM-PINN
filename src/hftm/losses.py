"""Composite physics-informed loss (Eq. 6-10 of the paper).

  L = lambda_data * L_data + lambda_phys * L_phys + lambda_real * L_real

L_data : component-weighted MSE in *standardized* target space (keeps the
         six components balanced regardless of their raw magnitudes).
L_phys : turbulence-kinetic-energy consistency, (tr(tau) - 2k)^2, evaluated
         in PHYSICAL units on the un-standardized prediction, with k taken
         from the reference stresses (k = tr(tau_ref)/2).
L_real : realizability penalties, tau_ii >= 0 and tau_ij^2 <= tau_ii*tau_jj,
         also in physical units.

Because L_phys / L_real live in physical units while L_data is standardized,
each physics term is divided by a fixed normalizer computed once on the
training set (mean (2k)^2 for the trace term; mean k^2 and mean k^4 for the
realizability terms). This makes lambda_phys = 0.1 and lambda_real = 0.05
meaningful, dataset-independent weights. State this normalization in the
paper's methodology (one sentence).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import config as C


class TargetScalerTorch:
    """Inverse-transform standardized predictions back to physical tau."""

    def __init__(self, mean: np.ndarray, scale: np.ndarray, device):
        self.mean = torch.tensor(mean, dtype=torch.float32, device=device)
        self.scale = torch.tensor(scale, dtype=torch.float32, device=device)

    def inverse(self, y_scaled: torch.Tensor) -> torch.Tensor:
        return y_scaled * self.scale + self.mean


def physics_normalizers(y_train_raw: np.ndarray) -> dict:
    """Fixed constants from TRAIN targets (physical units)."""
    k = 0.5 * y_train_raw[:, C.DIAG_IDX].sum(axis=1)
    k2 = float(np.mean(k ** 2) + 1e-30)
    return {"trace": float(np.mean((2.0 * k) ** 2) + 1e-30),
            "pos": k2, "schwarz": float(np.mean(k ** 4) + 1e-30)}


class CompositeLoss:
    def __init__(self, y_scaler_mean, y_scaler_scale, norms: dict, device,
                 lambda_data=None, lambda_phys=None, lambda_real=None,
                 component_weights=None):
        T = C.TRAIN
        self.ld = T.lambda_data if lambda_data is None else lambda_data
        self.lp = T.lambda_phys if lambda_phys is None else lambda_phys
        self.lr = T.lambda_real if lambda_real is None else lambda_real
        w = T.component_weights if component_weights is None else component_weights
        self.w = torch.tensor(w, dtype=torch.float32, device=device)
        self.inv = TargetScalerTorch(y_scaler_mean, y_scaler_scale, device)
        self.norms = norms

    # -- individual terms -------------------------------------------------
    def data_term(self, pred_s, target_s):
        per = F.mse_loss(pred_s, target_s, reduction="none")  # (B,6)
        return (per * self.w).mean()

    def phys_term(self, tau_pred, tau_true):
        k_ref = 0.5 * tau_true[:, C.DIAG_IDX].sum(dim=1)
        trace = tau_pred[:, C.DIAG_IDX].sum(dim=1)
        return torch.mean((trace - 2.0 * k_ref) ** 2) / self.norms["trace"]

    def real_term(self, tau_pred):
        pos = sum(F.relu(-tau_pred[:, i]) ** 2 for i in C.DIAG_IDX)
        pos = torch.mean(pos) / self.norms["pos"]
        sch = 0.0
        for ij, ii, jj in C.OFFDIAG:
            viol = F.relu(tau_pred[:, ij] ** 2
                          - tau_pred[:, ii] * tau_pred[:, jj])
            sch = sch + torch.mean(viol ** 2)
        sch = sch / self.norms["schwarz"]
        return pos + sch

    # -- combined ----------------------------------------------------------
    def __call__(self, pred_s, target_s):
        """pred_s/target_s are in standardized space. Returns
        (total, data, phys, real) as tensors (phys/real zero-weighted terms
        are still reported for the loss-curve figure)."""
        data = self.data_term(pred_s, target_s)
        tau_p = self.inv.inverse(pred_s)
        tau_t = self.inv.inverse(target_s)
        phys = self.phys_term(tau_p, tau_t)
        real = self.real_term(tau_p)
        total = self.ld * data + self.lp * phys + self.lr * real
        return total, data.detach(), phys.detach(), real.detach()
