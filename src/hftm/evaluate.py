"""R^2 evaluation utilities and table writers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import config as C


def r2_components(y_true: np.ndarray, y_pred: np.ndarray) -> pd.Series:
    vals = [r2_score(y_true[:, i], y_pred[:, i]) for i in range(6)]
    return pd.Series(vals, index=C.COMPONENTS)


def metrics_components(y_true, y_pred) -> pd.DataFrame:
    rows = {}
    for i, name in enumerate(C.COMPONENTS):
        rows[name] = {
            "R2": r2_score(y_true[:, i], y_pred[:, i]),
            "RMSE": float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))),
            "MAE": mean_absolute_error(y_true[:, i], y_pred[:, i]),
        }
    return pd.DataFrame(rows).T


def r2_table(y_true: np.ndarray, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """Rows = models, columns = 6 components + Overall."""
    out = {}
    for name, yp in preds.items():
        s = r2_components(y_true, yp)
        s["Overall"] = r2_score(y_true, yp)
        out[name] = s
    return pd.DataFrame(out).T


def per_case_r2(cases: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
                ) -> pd.DataFrame:
    """R^2 per test case per component (rows=case, cols=components).
    Near-constant components inside a case give low/negative R^2 --
    that is informative, not a bug (this is exactly the tau_23 story)."""
    rows = {}
    for case in pd.unique(cases):
        m = cases == case
        if m.sum() < 10:
            continue
        rows[str(case)] = [r2_score(y_true[m, i], y_pred[m, i])
                           for i in range(6)]
    return pd.DataFrame(rows, index=C.COMPONENTS).T.sort_index()


def mean_std_across_cases(pc: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"mean": pc.mean(axis=0), "std": pc.std(axis=0)})


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, float_fmt="%.4f",
               index_label=None, caption=None):
    """Write csv + markdown + LaTeX versions into outputs/tables/."""
    C.TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TAB / f"{name}.csv", float_format=float_fmt,
              index_label=index_label)
    try:
        (C.TAB / f"{name}.md").write_text(
            df.to_markdown(floatfmt=float_fmt.replace("%", "")))
    except Exception:
        pass
    ncols = df.shape[1] + 1
    latex = df.to_latex(float_format=lambda v: float_fmt % v,
                        column_format="l" + "r" * (ncols - 1), escape=True)
    if caption:
        latex = ("\\begin{table}[t]\n\\centering\n\\caption{" + caption
                 + "}\n" + latex + "\\end{table}\n")
    (C.TAB / f"{name}.tex").write_text(latex)
    print(f"  table saved: outputs/tables/{name}.{{csv,md,tex}}")
