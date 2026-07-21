"""Train/evaluate the TBNN baseline (Ling et al. 2016) on the same split.

TBNN predicts the anisotropy b_ij = sum_n g^(n)(lambda) T^(n) and the
Reynolds stress is reconstructed with the *RANS* kinetic energy,
tau = 2 k_RANS (b + I/3), so no reference quantity leaks into the
prediction (a fair a-priori comparison in tau-space against your PINN).
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import config as C
from src.hftm.models import TBNN
from src.hftm.train import get_device, set_seed


def make_tbnn_loaders(lam, B, k, y, idx_tr, idx_va, batch=None, seed=42):
    batch = C.TBNN.batch_size if batch is None else batch

    def tensors(m):
        return (torch.as_tensor(lam[m], dtype=torch.float32),
                torch.as_tensor(B[m], dtype=torch.float32),
                torch.as_tensor(k[m, None], dtype=torch.float32),
                torch.as_tensor(y[m], dtype=torch.float32))

    g = torch.Generator().manual_seed(seed)
    tr = DataLoader(TensorDataset(*tensors(idx_tr)), batch_size=batch,
                    shuffle=True, generator=g)
    va = DataLoader(TensorDataset(*tensors(idx_va)), batch_size=4096)
    return tr, va


def train_tbnn(train_loader, val_loader, epochs=None, verbose=True):
    cfg = C.TBNN
    epochs = cfg.epochs if epochs is None else epochs
    set_seed(cfg.seed)
    device = get_device()
    model = TBNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5,
                                                       patience=5)
    # tau components span very different magnitudes -> normalize the MSE
    # per component using train std so tau_23 is not ignored.
    with torch.no_grad():
        ys = torch.cat([b[3] for b in train_loader], dim=0)
        # pure inverse-variance weights: loss = variance-normalized MSE,
        # O(1) by construction (~ sum_c (1 - R^2_c)), dataset-independent
        w = (1.0 / (ys.var(dim=0) + 1e-12)).to(device)

    hist = {"train": [], "val": []}
    best, best_state = float("inf"), None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, nb = 0.0, 0
        for lam, B, k, y in train_loader:
            lam, B, k, y = (t.to(device) for t in (lam, B, k, y))
            opt.zero_grad()
            pred = model(lam, B, k)
            loss = (((pred - y) ** 2) * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item()
            nb += 1
        model.eval()
        va_loss, nv = 0.0, 0
        with torch.no_grad():
            for lam, B, k, y in val_loader:
                lam, B, k, y = (t.to(device) for t in (lam, B, k, y))
                va_loss += (((model(lam, B, k) - y) ** 2) * w).mean().item()
                nv += 1
        tr_loss, va_loss = tr_loss / max(nb, 1), va_loss / max(nv, 1)
        sched.step(va_loss)
        hist["train"].append(tr_loss)
        hist["val"].append(va_loss)
        if va_loss < best:
            best = va_loss
            best_state = {k_: v.detach().cpu().clone()
                          for k_, v in model.state_dict().items()}
        if verbose and (ep % max(1, epochs // 10) == 0 or ep == 1):
            print(f"[TBNN] epoch {ep:3d}/{epochs}  train {tr_loss:.4e}  "
                  f"val {va_loss:.4e}")
    hist["train_seconds"] = time.perf_counter() - t0
    if best_state:
        model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict_tbnn(model, lam, B, k, batch=8192):
    device = get_device()
    model = model.to(device).eval()
    outs = []
    for i in range(0, len(lam), batch):
        outs.append(model(
            torch.as_tensor(lam[i:i + batch], dtype=torch.float32, device=device),
            torch.as_tensor(B[i:i + batch], dtype=torch.float32, device=device),
            torch.as_tensor(k[i:i + batch, None], dtype=torch.float32,
                            device=device)).cpu().numpy())
    return np.concatenate(outs, axis=0)
