"""Model definitions: the PINN regressor (exact architecture for the paper)
and the Tensor Basis Neural Network baseline (Ling et al., 2016)."""
from __future__ import annotations

import torch
import torch.nn as nn

import config as C


def _init_xavier(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


class PINNRegressor(nn.Module):
    """Fully connected network: input -> 6 Reynolds-stress components.

    Architecture (state exactly in the paper):
      hidden = (256, 256, 256, 128, 128, 64), GELU activations,
      LayerNorm after every hidden Linear, Dropout p = 0.10,
      Xavier-normal weight init, zero biases.
    The same class (with the composite loss switched off) is the
    'plain MLP' in the ablation study, so architecture is held constant.
    """

    def __init__(self, n_features: int, hidden=None, dropout=None,
                 layernorm=None, out_dim: int = 6):
        super().__init__()
        hidden = C.TRAIN.hidden if hidden is None else hidden
        dropout = C.TRAIN.dropout if dropout is None else dropout
        layernorm = C.TRAIN.layernorm if layernorm is None else layernorm
        layers, d = [], n_features
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if layernorm:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)
        self.apply(_init_xavier)

    def forward(self, x):
        return self.net(x)


def model_summary(model: nn.Module, n_features: int) -> str:
    """Layer-by-layer summary + parameter count (Task 3 documentation)."""
    lines = [f"{'#':<3} {'Layer':<28} {'Output':<10} {'Params':>10}"]
    lines.append("-" * 55)
    total, d = 0, n_features
    i = 0
    for m in model.net:
        name = m.__class__.__name__
        if isinstance(m, nn.Linear):
            p = m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)
            d = m.out_features
        elif isinstance(m, nn.LayerNorm):
            p = sum(q.numel() for q in m.parameters())
        else:
            p = 0
        total += p
        lines.append(f"{i:<3} {name:<28} {d:<10} {p:>10,}")
        i += 1
    lines.append("-" * 55)
    lines.append(f"Total trainable parameters: {total:,}")
    return "\n".join(lines)


_I3_VOIGT = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])


class TBNN(nn.Module):
    """Tensor Basis Neural Network (Ling, Kurzawski & Templeton, JFM 2016).

    Inputs : 5 scalar invariants lambda_1..lambda_5 (standardized).
    Outputs: 10 scalar coefficients g^(n).
    Prediction: b_ij = sum_n g^(n) T^(n)_ij ;  tau = 2 k_RANS (b + I/3).
    Embedding the bases guarantees rotational invariance of the mapping.
    """

    _I3_VOIGT = _I3_VOIGT

    def __init__(self, hidden=None, dropout=None):
        super().__init__()
        cfg = C.TBNN
        hidden = cfg.hidden if hidden is None else hidden
        dropout = cfg.dropout if dropout is None else dropout
        layers, d = [], 5
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, 10))
        self.g = nn.Sequential(*layers)
        self.apply(_init_xavier)

    def forward(self, lam, basis, k):
        """lam (B,5); basis (B,10,6); k (B,1) RANS TKE. Returns tau (B,6)."""
        g = self.g(lam)                             # (B,10)
        b = torch.einsum("bn,bnc->bc", g, basis)    # (B,6) anisotropy
        eye = self._I3_VOIGT.to(b.device, b.dtype)
        return 2.0 * k * (b + eye / 3.0)


class PhysicsTBNN(nn.Module):
    """The flagship model: the EXACT PINN architecture from the master
    prompt (6 hidden layers [256,256,256,128,128,64], GELU, LayerNorm,
    dropout 0.1, Xavier-normal, see PINNRegressor) but with a tensor-basis
    reconstruction head instead of a raw 6-component output.

    Why: a network that maps rotation-invariant scalars directly to raw
    tau components is mathematically underdetermined -- two flow states
    with identical invariants can require opposite-sign stress components
    depending on the physical orientation of S and R (see
    paper/architecture_fix_note.md for a worked numerical example). The
    fix, used by TBNN (Ling et al. 2016) and Pope's general effective-
    viscosity hypothesis, is to output scalar coefficients g^(n) on a
    tensor basis T^(n) built from the *actual* (frame-consistent) S, R at
    each point; g^(n) itself remains a pure function of invariants, so
    rotational invariance is preserved end to end.

    Inputs : x (B, n_features) standardized invariant features (the same
             8 used elsewhere in the paper -- I1..I5 plus q6,q7,q8; the
             classical 5-lambda TBNN uses only I1..I5, this model gets the
             extra 3 as additional conditioning for g^(n)).
             basis (B,10,6) Pope tensor basis, k (B,1) RANS TKE.
    Output : tau (B,6) in PHYSICAL units (not standardized) -- callers
             must standardize before feeding CompositeLoss and must NOT
             call TargetScalerTorch.inverse on it again.
    The basis contraction adds zero trainable parameters.
    """

    def __init__(self, n_features: int, hidden=None, dropout=None,
                 layernorm=None):
        super().__init__()
        self.trunk = PINNRegressor(n_features, hidden=hidden,
                                   dropout=dropout, layernorm=layernorm,
                                   out_dim=10)

    def forward(self, x, basis, k):
        g = self.trunk(x)                            # (B,10)
        b = torch.einsum("bn,bnc->bc", g, basis)     # (B,6) anisotropy
        eye = _I3_VOIGT.to(b.device, b.dtype)
        return 2.0 * k * (b + eye / 3.0)             # physical-unit tau
