"""Train the flagship model: PhysicsTBNN (exact PINN trunk + tensor-basis
reconstruction head) with the same CompositeLoss (data + physics +
realizability) used throughout the paper.

See models.PhysicsTBNN docstring and paper/architecture_fix_note.md for
why this replaced a direct invariants->raw-components regression head.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import config as C
from src.hftm.losses import CompositeLoss
from src.hftm.models import PhysicsTBNN
from src.hftm.train import get_device, set_seed


def make_ptb_loaders(X_tr, B_tr, k_tr, y_tr, X_va, B_va, k_va, y_va,
                     batch=None, seed=42):
    batch = C.TRAIN.batch_size if batch is None else batch

    def ds(X, B, k, y):
        return TensorDataset(
            torch.as_tensor(X, dtype=torch.float32),
            torch.as_tensor(B, dtype=torch.float32),
            torch.as_tensor(k[:, None], dtype=torch.float32),
            torch.as_tensor(y, dtype=torch.float32))

    g = torch.Generator().manual_seed(seed)
    tr = DataLoader(ds(X_tr, B_tr, k_tr, y_tr), batch_size=batch,
                    shuffle=True, generator=g, drop_last=False)
    va = DataLoader(ds(X_va, B_va, k_va, y_va), batch_size=4096,
                    shuffle=False)
    return tr, va


def train_ptb(model: PhysicsTBNN, loss_fn: CompositeLoss, train_loader,
             val_loader, y_scaler_mean, y_scaler_scale, epochs=None,
             lr=None, weight_decay=None, ckpt_path=None, verbose=True,
             tag="pinn"):
    """Mirrors src.hftm.train.train_model exactly (Adam + Plateau, grad
    clip, best-val checkpoint) but the model needs 3 inputs per batch and
    returns PHYSICAL-unit tau, so predictions are standardized in-loop
    before being handed to the (standardized-space) CompositeLoss."""
    T = C.TRAIN
    epochs = T.epochs if epochs is None else epochs
    lr = T.lr if lr is None else lr
    wd = T.weight_decay if weight_decay is None else weight_decay
    device = get_device()
    model = model.to(device)
    mean = torch.tensor(y_scaler_mean, dtype=torch.float32, device=device)
    scale = torch.tensor(y_scaler_scale, dtype=torch.float32, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=T.plateau_factor, patience=T.plateau_patience)

    hist = {k: [] for k in
            ("train_total", "train_data", "train_phys", "train_real",
             "val_total", "val_data", "val_phys", "val_real", "lr")}
    best = float("inf")
    ckpt_path = Path(ckpt_path) if ckpt_path else C.CKPT / f"{tag}_best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        agg, nb = np.zeros(4), 0
        for xb, Bb, kb, yb in train_loader:
            xb, Bb, kb, yb = (t.to(device) for t in (xb, Bb, kb, yb))
            opt.zero_grad()
            tau_phys = model(xb, Bb, kb)
            pred_s = (tau_phys - mean) / scale
            total, d, p, r = loss_fn(pred_s, yb)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T.grad_clip)
            opt.step()
            agg += [total.item(), d.item(), p.item(), r.item()]
            nb += 1
        tr_vals = agg / max(nb, 1)

        model.eval()
        agg, nb = np.zeros(4), 0
        with torch.no_grad():
            for xb, Bb, kb, yb in val_loader:
                xb, Bb, kb, yb = (t.to(device) for t in (xb, Bb, kb, yb))
                tau_phys = model(xb, Bb, kb)
                pred_s = (tau_phys - mean) / scale
                total, d, p, r = loss_fn(pred_s, yb)
                agg += [total.item(), d.item(), p.item(), r.item()]
                nb += 1
        va_vals = agg / max(nb, 1)

        sched.step(va_vals[0])
        for i, name in enumerate(("total", "data", "phys", "real")):
            hist[f"train_{name}"].append(float(tr_vals[i]))
            hist[f"val_{name}"].append(float(va_vals[i]))
        hist["lr"].append(opt.param_groups[0]["lr"])

        if va_vals[0] < best:
            best = va_vals[0]
            torch.save(model.state_dict(), ckpt_path)
        if verbose and (ep % max(1, epochs // 10) == 0 or ep == 1):
            print(f"[{tag}] epoch {ep:3d}/{epochs}  "
                  f"train {tr_vals[0]:.5f}  val {va_vals[0]:.5f}  "
                  f"(data {va_vals[1]:.5f} phys {va_vals[2]:.5f} "
                  f"real {va_vals[3]:.5f})  lr {hist['lr'][-1]:.2e}")

    hist["train_seconds"] = time.perf_counter() - t0
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model, hist


@torch.no_grad()
def predict_ptb(model: PhysicsTBNN, X, B, k, batch=8192):
    """Standardized X + raw basis/k -> physical-unit tau (N,6). Unlike
    src.hftm.train.predict, no inverse_transform is applied: the model
    already outputs physical units."""
    device = get_device()
    model = model.to(device).eval()
    outs = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=device)
        Bb = torch.as_tensor(B[i:i + batch], dtype=torch.float32, device=device)
        kb = torch.as_tensor(k[i:i + batch, None], dtype=torch.float32,
                             device=device)
        outs.append(model(xb, Bb, kb).cpu().numpy())
    return np.concatenate(outs, axis=0)
