"""Training loop, prediction, and artifact I/O shared by all experiments."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import config as C
from src.hftm.losses import CompositeLoss


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loaders(X_tr, y_tr, X_va, y_va, batch_size=None, seed=42):
    bs = C.TRAIN.batch_size if batch_size is None else batch_size
    g = torch.Generator().manual_seed(seed)
    tr = DataLoader(TensorDataset(torch.as_tensor(X_tr, dtype=torch.float32),
                                  torch.as_tensor(y_tr, dtype=torch.float32)),
                    batch_size=bs, shuffle=True, generator=g, drop_last=False)
    va = DataLoader(TensorDataset(torch.as_tensor(X_va, dtype=torch.float32),
                                  torch.as_tensor(y_va, dtype=torch.float32)),
                    batch_size=4096, shuffle=False)
    return tr, va


def train_model(model, loss_fn: CompositeLoss, train_loader, val_loader,
                epochs=None, lr=None, weight_decay=None, ckpt_path=None,
                verbose=True, tag="model"):
    """Adam + ReduceLROnPlateau(patience=5, factor=0.5), grad-clip 1.0,
    best-val checkpointing. Returns (model, history dict)."""
    T = C.TRAIN
    epochs = T.epochs if epochs is None else epochs
    lr = T.lr if lr is None else lr
    wd = T.weight_decay if weight_decay is None else weight_decay
    device = get_device()
    model = model.to(device)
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
        agg = np.zeros(4)
        nb = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            total, d, p, r = loss_fn(model(xb), yb)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T.grad_clip)
            opt.step()
            agg += [total.item(), d.item(), p.item(), r.item()]
            nb += 1
        tr_vals = agg / max(nb, 1)

        model.eval()
        agg = np.zeros(4)
        nb = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                total, d, p, r = loss_fn(model(xb), yb)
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
def predict(model, X, y_scaler, batch=8192):
    """Standardized X -> physical-unit tau predictions (N,6)."""
    device = get_device()
    model = model.to(device).eval()
    outs = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=device)
        outs.append(model(xb).cpu().numpy())
    y_s = np.concatenate(outs, axis=0)
    return y_scaler.inverse_transform(y_s)


# ---------------------------------------------------------------------------
# Artifact I/O -- every experiment saves to outputs/artifacts so downstream
# scripts (figures, realizability, per-case) never retrain.
# ---------------------------------------------------------------------------
def save_history(hist: dict, name: str):
    (C.ART / f"{name}_history.json").write_text(json.dumps(hist, indent=1))


def load_history(name: str) -> dict:
    return json.loads((C.ART / f"{name}_history.json").read_text())


def save_preds(name: str, **arrays):
    np.savez_compressed(C.ART / f"{name}.npz",
                        **{k: np.asarray(v) for k, v in arrays.items()})


def load_preds(name: str) -> dict:
    p = C.ART / f"{name}.npz"
    if not p.exists():
        raise FileNotFoundError(
            f"Missing artifact {p}. Run the prerequisite script first "
            f"(see README 'Run order').")
    with np.load(p, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}
