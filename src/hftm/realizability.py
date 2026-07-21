"""Realizability violation rates (Task 7) -- the key physics result.

Constraints checked on every test sample:
  (a) tau_ii >= 0                for i in {11, 22, 33}
  (b) tau_ij^2 <= tau_ii tau_jj  for (12), (13), (23)  [Cauchy-Schwarz]

A tiny relative tolerance avoids flagging floating-point noise as a
violation; tighten/loosen REL_TOL if your reviewer asks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C

REL_TOL = 1e-9


def violation_rates(tau: np.ndarray) -> pd.Series:
    """Percentage of samples violating each constraint."""
    n = len(tau)
    k = 0.5 * np.abs(tau[:, C.DIAG_IDX]).sum(axis=1) + 1e-30
    out = {}
    for idx, name in zip(C.DIAG_IDX, ("tau_11>=0", "tau_22>=0", "tau_33>=0")):
        out[name] = 100.0 * np.mean(tau[:, idx] < -REL_TOL * k)
    for (ij, ii, jj), name in zip(
            C.OFFDIAG, ("CS_12", "CS_13", "CS_23")):
        lhs = tau[:, ij] ** 2
        rhs = tau[:, ii] * tau[:, jj]
        out[name] = 100.0 * np.mean(lhs > rhs + REL_TOL * k ** 2)
    s = pd.Series(out)
    s["Any positivity"] = 100.0 * np.mean(
        (tau[:, C.DIAG_IDX] < -REL_TOL * k[:, None]).any(axis=1))
    cs_any = np.zeros(n, dtype=bool)
    for ij, ii, jj in C.OFFDIAG:
        cs_any |= tau[:, ij] ** 2 > tau[:, ii] * tau[:, jj] + REL_TOL * k ** 2
    s["Any Cauchy-Schwarz"] = 100.0 * np.mean(cs_any)
    s["Any violation"] = 100.0 * np.mean(
        (tau[:, C.DIAG_IDX] < -REL_TOL * k[:, None]).any(axis=1) | cs_any)
    return s


def violation_table(preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """Rows = models (e.g. RANS / plain MLP / PINN), cols = constraints (%)"""
    return pd.DataFrame({name: violation_rates(tau)
                         for name, tau in preds.items()}).T
