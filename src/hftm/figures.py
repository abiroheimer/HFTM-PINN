"""All paper figures (Task 11). Reads cached artifacts -- never retrains.

fig1  training+validation loss curves        (needs: pinn history)
fig2  parity tau_12  RANS vs PINN            (needs: pinn artifact)
fig3  parity tau_11                          (needs: pinn artifact)
fig4  error distribution tau_11              (needs: pinn artifact)
fig5  R^2 all models bar chart               (needs: pinn [+ trees, tbnn])
fig6  ablation study                         (needs: ablation results)
fig7  realizability violation rates          (needs: realizability table)
fig8  per-case R^2 heatmap                   (needs: pinn artifact)
fig9  wall-normal profiles, 3 test cases     (needs: pinn artifact)
fig10 SHAP feature importance                (made by scripts/13_shap.py)
fig11 tau_23 failure analysis                (needs: pinn artifact)
fig12 parity with MC-Dropout uncertainty     (needs: uq artifact)
fig13 2D contour maps true/pred/error        (needs coords in the CSV)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from src.hftm import evaluate as ev
from src.hftm.train import load_history, load_preds

COLORS = {"RANS": "#E2725B", "PINN": "#2E6F9E", "MLP": "#8C8C8C",
          "TBNN": "#6AA84F", "RF": "#B08AC2", "XGB": "#C9A227",
          "true": "#222222"}
TEX = {"tau_11": r"$\tau_{11}$", "tau_12": r"$\tau_{12}$",
       "tau_13": r"$\tau_{13}$", "tau_22": r"$\tau_{22}$",
       "tau_23": r"$\tau_{23}$", "tau_33": r"$\tau_{33}$"}


def _style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False,
    })


def _save(fig, name):
    C.FIG.mkdir(parents=True, exist_ok=True)
    path = C.FIG / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  figure saved: outputs/figures/{name}")
    return path


def _sub(n, size, seed=0):
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=min(size, n), replace=False)


# ---------------------------------------------------------------------------
def fig1_loss_curves(name="pinn"):
    h = load_history(name)
    ep = np.arange(1, len(h["train_total"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(ep, h["train_total"], color=COLORS["PINN"], label="Training")
    ax.plot(ep, h["val_total"], color=COLORS["RANS"], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Total loss", yscale="log",
           title="Composite loss")
    ax.legend()
    ax = axes[1]
    for key, c, lab in (("data", "#2E6F9E", r"$L_{data}$"),
                        ("phys", "#6AA84F", r"$L_{phys}$"),
                        ("real", "#C9A227", r"$L_{real}$")):
        ax.plot(ep, h[f"val_{key}"], color=c, label=lab)
    ax.set(xlabel="Epoch", ylabel="Validation loss term", yscale="log",
           title="Loss components (validation)")
    ax.legend()
    return _save(fig, "fig1_training_validation_loss.png")


def _parity(ax, y_true, preds: dict, comp_idx, n_show=40000):
    idx = _sub(len(y_true), n_show)
    lo = min(y_true[idx, comp_idx].min(),
             *[p[idx, comp_idx].min() for p in preds.values()])
    hi = max(y_true[idx, comp_idx].max(),
             *[p[idx, comp_idx].max() for p in preds.values()])
    for name, p in preds.items():
        ax.scatter(y_true[idx, comp_idx], p[idx, comp_idx], s=4, alpha=0.25,
                   color=COLORS.get(name, None), label=name, edgecolors="none")
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, label="Perfect")
    comp = C.COMPONENTS[comp_idx]
    ax.set(xlabel=f"DNS/LES {TEX[comp]} [m$^2$/s$^2$]",
           ylabel=f"Predicted {TEX[comp]} [m$^2$/s$^2$]")
    ax.legend(markerscale=3)


def fig2_parity_tau12(name="pinn"):
    a = load_preds(name)
    fig, ax = plt.subplots(figsize=(6, 6))
    _parity(ax, a["y_true"], {"RANS": a["rans"], "PINN": a["y_pred"]}, 1)
    ax.set_title(r"Parity plot, $\tau_{12}$ (test cases)")
    return _save(fig, "fig2_parity_tau12.png")


def fig3_parity_tau11(name="pinn"):
    a = load_preds(name)
    fig, ax = plt.subplots(figsize=(6, 6))
    _parity(ax, a["y_true"], {"RANS": a["rans"], "PINN": a["y_pred"]}, 0)
    ax.set_title(r"Parity plot, $\tau_{11}$ (test cases)")
    return _save(fig, "fig3_parity_tau11.png")


def fig4_error_distribution(name="pinn"):
    a = load_preds(name)
    err_p = a["y_pred"][:, 0] - a["y_true"][:, 0]
    err_r = a["rans"][:, 0] - a["y_true"][:, 0]
    lim = np.percentile(np.abs(np.concatenate([err_p, err_r])), 99.5)
    bins = np.linspace(-lim, lim, 80)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(err_r, bins=bins, alpha=0.55, color=COLORS["RANS"], label="RANS")
    ax.hist(err_p, bins=bins, alpha=0.65, color=COLORS["PINN"], label="PINN")
    ax.axvline(0, color="k", ls="--", lw=1.2)
    ax.set(xlabel=r"Prediction error, $\tau_{11}$ [m$^2$/s$^2$]",
           ylabel="Frequency", yscale="log",
           title=r"$\tau_{11}$ error distribution (test cases)")
    ax.legend()
    return _save(fig, "fig4_error_distribution_tau11.png")


def _grouped_bars(ax, table: pd.DataFrame, colors=None, ylim=(-0.1, 1.05)):
    comps = [c for c in C.COMPONENTS if c in table.columns]
    x = np.arange(len(comps))
    n = len(table)
    w = 0.8 / n
    for i, (name, row) in enumerate(table.iterrows()):
        vals = row[comps].to_numpy(dtype=float)
        ax.bar(x + (i - (n - 1) / 2) * w, np.clip(vals, ylim[0], None), w,
               label=str(name),
               color=(colors or {}).get(str(name), None))
        for xi, v in zip(x + (i - (n - 1) / 2) * w, vals):
            ax.text(xi, max(v, 0) + 0.015, f"{v:.2f}", ha="center",
                    va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x, [TEX[c] for c in comps])
    ax.set_ylim(*ylim)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel(r"$R^2$ (test cases)")
    ax.legend(ncol=min(len(table), 5), loc="lower left", fontsize=9)


def fig5_r2_all_models():
    a = load_preds("pinn")
    preds = {"RANS": a["rans"]}
    try:
        t = load_preds("trees")
        preds["RF"] = t["rf_pred"]
        preds["XGB"] = t["xgb_pred"]
    except FileNotFoundError:
        print("  (fig5) trees artifact missing -- run scripts/06 first for "
              "RF/XGB bars")
    try:
        preds["TBNN"] = load_preds("tbnn")["y_pred"]
    except FileNotFoundError:
        print("  (fig5) tbnn artifact missing -- run scripts/05 first for "
              "TBNN bars")
    preds["PINN"] = a["y_pred"]
    table = ev.r2_table(a["y_true"], preds)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    _grouped_bars(ax, table[C.COMPONENTS], colors=COLORS)
    ax.set_title(r"Component-wise $R^2$: all models on held-out test cases")
    return _save(fig, "fig5_r2_comparison_all_models.png")


def fig6_ablation():
    path = C.TAB / "ablation_r2.csv"
    if not path.exists():
        print("  (fig6) run scripts/04_ablation.py first -- skipped")
        return None
    table = pd.read_csv(path, index_col=0)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    _grouped_bars(ax, table[C.COMPONENTS])
    ax.set_title("Ablation study: contribution of features and loss terms")
    return _save(fig, "fig6_ablation_study.png")


def fig7_realizability():
    path = C.TAB / "realizability_violations.csv"
    if not path.exists():
        print("  (fig7) run scripts/07_realizability.py first -- skipped")
        return None
    t = pd.read_csv(path, index_col=0)
    cols = ["Any positivity", "Any Cauchy-Schwarz"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(cols))
    n = len(t)
    w = 0.8 / n
    floor = 1e-4
    for i, (name, row) in enumerate(t.iterrows()):
        vals = np.maximum(row[cols].to_numpy(dtype=float), floor)
        ax.bar(x + (i - (n - 1) / 2) * w, vals, w, label=str(name),
               color=COLORS.get(str(name), None))
        for xi, v in zip(x + (i - (n - 1) / 2) * w,
                         row[cols].to_numpy(dtype=float)):
            ax.text(xi, max(v, floor) * 1.15, f"{v:.3g}%", ha="center",
                    fontsize=8)
    ax.set_xticks(x, ["Positivity\n" + r"$\tau_{ii}\geq 0$",
                      "Cauchy-Schwarz\n" + r"$\tau_{ij}^2\leq\tau_{ii}\tau_{jj}$"])
    ax.set_yscale("log")
    ax.set_ylabel("Samples violating (%)")
    ax.set_title("Realizability violation rate on test cases")
    ax.legend()
    return _save(fig, "fig7_realizability_violations.png")


def fig8_per_case_heatmap(name="pinn"):
    a = load_preds(name)
    pc = ev.per_case_r2(a["cases"].astype(str), a["y_true"], a["y_pred"])
    fig, ax = plt.subplots(figsize=(1.0 + 0.85 * len(pc), 4.2))
    im = ax.imshow(pc.T.to_numpy(dtype=float), vmin=-0.2, vmax=1.0,
                   cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(pc.index)), pc.index, rotation=45, ha="right",
                  fontsize=8)
    ax.set_yticks(range(6), [TEX[c] for c in C.COMPONENTS])
    for i in range(len(pc.index)):
        for j in range(6):
            v = pc.iloc[i, j]
            ax.text(i, j, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="black")
    fig.colorbar(im, ax=ax, label=r"$R^2$")
    ax.set_title(r"PINN $R^2$ per held-out test case")
    ax.grid(False)
    return _save(fig, "fig8_per_case_heatmap.png")


def fig9_wall_profiles(name="pinn", n_cases=3, n_bins=40):
    a = load_preds(name)
    cases = a["cases"].astype(str)
    d = a["wallDistance"].astype(float)
    u1 = a["U1"].astype(float)
    uniq = pd.unique(cases)[:n_cases]
    if len(uniq) == 0:
        print("  (fig9) no test cases in artifact -- skipped")
        return None
    fig, axes = plt.subplots(len(uniq), 2, figsize=(11, 3.2 * len(uniq)),
                             squeeze=False)

    def binned(x, y, edges):
        idx = np.digitize(x, edges) - 1
        out = np.full(len(edges) - 1, np.nan)
        for b in range(len(edges) - 1):
            m = idx == b
            if m.sum() > 3:
                out[b] = np.median(y[m])
        return out

    for r, case in enumerate(uniq):
        m = cases == case
        dn = d[m] / (d[m].max() + 1e-30)
        edges = np.linspace(0, 1, n_bins + 1)
        mid = 0.5 * (edges[1:] + edges[:-1])
        axU, axT = axes[r]
        axU.plot(binned(dn, u1[m], edges), mid, color=COLORS["true"])
        axU.set(xlabel=r"$U_1$ [m/s]", ylabel=r"$d/d_{max}$",
                title=f"{case}: mean velocity")
        for lab, arr, c in (("DNS/LES", a["y_true"], COLORS["true"]),
                            ("RANS", a["rans"], COLORS["RANS"]),
                            ("PINN", a["y_pred"], COLORS["PINN"])):
            axT.plot(binned(dn, arr[m][:, 1], edges), mid, label=lab,
                     color=c, lw=1.8 if lab != "DNS/LES" else 2.4,
                     ls="-" if lab != "RANS" else "--")
        axT.set(xlabel=TEX["tau_12"] + r" [m$^2$/s$^2$]",
                ylabel=r"$d/d_{max}$", title=f"{case}: shear stress profile")
        if r == 0:
            axT.legend()
    fig.tight_layout()
    return _save(fig, "fig9_wall_normal_profiles.png")


def fig11_tau23_analysis(name="pinn"):
    a = load_preds(name)
    yt, yp = a["y_true"], a["y_pred"]
    cases = a["cases"].astype(str)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
    # (a) magnitude distributions
    ax = axes[0, 0]
    bins = np.linspace(0, np.percentile(np.abs(yt[:, 1]), 99.5), 60)
    ax.hist(np.abs(yt[:, 1]), bins=bins, alpha=0.6, label=TEX["tau_12"],
            color=COLORS["PINN"])
    ax.hist(np.abs(yt[:, 4]), bins=bins, alpha=0.6, label=TEX["tau_23"],
            color=COLORS["RANS"])
    ax.set(yscale="log", xlabel=r"$|\tau_{ij}|$ [m$^2$/s$^2$]",
           ylabel="Frequency", title="(a) Reference magnitude distribution")
    ax.legend()
    # (b) per-component variance
    ax = axes[0, 1]
    var = yt.var(axis=0)
    ax.bar(range(6), var, color=[COLORS["RANS"] if i == 4 else COLORS["PINN"]
                                 for i in range(6)])
    ax.set_xticks(range(6), [TEX[c] for c in C.COMPONENTS])
    ax.set(yscale="log", ylabel=r"Var($\tau_{ij}$)",
           title="(b) Signal variance per component")
    # (c) per-case R^2 for tau_23
    ax = axes[1, 0]
    pc = ev.per_case_r2(cases, yt, yp)["tau_23"].sort_values()
    ax.barh(range(len(pc)), np.clip(pc.to_numpy(dtype=float), -1, 1),
            color=COLORS["RANS"])
    ax.set_yticks(range(len(pc)), pc.index, fontsize=8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel=r"$R^2(\tau_{23})$",
           title="(c) Per-case skill (clipped at -1)")
    # (d) parity tau_23
    ax = axes[1, 1]
    _parity(ax, yt, {"RANS": a["rans"], "PINN": yp}, 4, n_show=25000)
    ax.set_title(r"(d) Parity, $\tau_{23}$")
    fig.tight_layout()
    return _save(fig, "fig11_tau23_analysis.png")


def fig12_uncertainty_parity():
    try:
        u = load_preds("uq")
    except FileNotFoundError:
        print("  (fig12) run scripts/10_uncertainty.py first -- skipped")
        return None
    yt, mu, sd = u["y_true"], u["mean"], u["std"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    for ax, ci in zip(axes, (0, 1)):
        idx = _sub(len(yt), 600, seed=7)
        ax.errorbar(yt[idx, ci], mu[idx, ci], yerr=2 * sd[idx, ci], fmt="o",
                    ms=2.5, lw=0.7, alpha=0.55, color=COLORS["PINN"],
                    ecolor="#9DB8CC", label=r"PINN $\pm 2\sigma$ (MC-Dropout)")
        lo, hi = yt[idx, ci].min(), yt[idx, ci].max()
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.4, label="Perfect")
        comp = C.COMPONENTS[ci]
        ax.set(xlabel=f"DNS/LES {TEX[comp]}", ylabel=f"Predicted {TEX[comp]}",
               title=f"Parity with uncertainty, {TEX[comp]}")
        ax.legend()
    fig.tight_layout()
    return _save(fig, "fig12_uncertainty_parity.png")


def fig13_contours(name="pinn", comp_idx=1, max_tries=6):
    a = load_preds(name)
    if "cx" not in a or a["cx"].size == 0:
        print("  (fig13) no coordinate columns detected in the CSV -- "
              "contour maps skipped (all other figures unaffected)")
        return None
    cases = a["cases"].astype(str)
    candidates = pd.unique(cases)[:max_tries]

    for case in candidates:
        m = cases == case
        x, y = a["cx"][m].astype(float), a["cy"][m].astype(float)
        # de-duplicate coincident points (a common qhull failure cause)
        _, uniq_idx = np.unique(np.stack([x, y], axis=1), axis=0,
                                return_index=True)
        if len(uniq_idx) < 4:
            continue
        m_idx = np.flatnonzero(m)[uniq_idx]
        xu, yu = a["cx"][m_idx].astype(float), a["cy"][m_idx].astype(float)
        # skip near-collinear point clouds (e.g. flat-plate 1-D profiles):
        # qhull cannot triangulate them and raises 'input inconsistency'
        P = np.stack([xu - xu.mean(), yu - yu.mean()], axis=1)
        sv = np.linalg.svd(P, compute_uv=False)
        if sv[0] <= 0 or sv[1] / sv[0] < 1e-6:
            print(f"  (fig13) case {case!r} is a ~1-D point cloud "
                  "(collinear coordinates) -- trying another case")
            continue
        fields = {"DNS/LES": a["y_true"][m_idx, comp_idx],
                  "PINN": a["y_pred"][m_idx, comp_idx],
                  "|error|": np.abs(a["y_pred"][m_idx, comp_idx]
                                    - a["y_true"][m_idx, comp_idx])}
        vmin = min(fields["DNS/LES"].min(), fields["PINN"].min())
        vmax = max(fields["DNS/LES"].max(), fields["PINN"].max())
        try:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
            for ax, (lab, f) in zip(axes, fields.items()):
                kw = dict(cmap="viridis") if lab == "|error|" else dict(
                    cmap="RdBu_r", vmin=vmin, vmax=vmax)
                tc = ax.tricontourf(xu, yu, f, levels=40, **kw)
                fig.colorbar(tc, ax=ax, shrink=0.85)
                ax.set(title=f"{lab}: {TEX[C.COMPONENTS[comp_idx]]} ({case})",
                       xlabel="x", ylabel="y")
                ax.grid(False)
            fig.tight_layout()
            return _save(fig, "fig13_contour_tau12.png")
        except (RuntimeError, ValueError) as e:
            plt.close(fig)
            print(f"  (fig13) triangulation failed for case {case!r}: "
                  f"{e} -- trying another case")
            continue

    print(f"  (fig13) triangulation failed for all {len(candidates)} "
          "candidate cases tried -- skipped (all other figures unaffected; "
          "this usually means the coordinate columns are ~collinear, e.g. "
          "a structured 1D wall-normal profile rather than a 2D field)")
    return None


ALL_FIGS = [fig1_loss_curves, fig2_parity_tau12, fig3_parity_tau11,
            fig4_error_distribution, fig5_r2_all_models, fig6_ablation,
            fig7_realizability, fig8_per_case_heatmap, fig9_wall_profiles,
            fig11_tau23_analysis, fig12_uncertainty_parity, fig13_contours]


def generate_all():
    _style()
    made = []
    for fn in ALL_FIGS:
        try:
            p = fn()
            if p:
                made.append(p.name)
        except Exception as e:
            print(f"  ({fn.__name__}) SKIPPED due to error: "
                  f"{type(e).__name__}: {e}")
    if not (C.FIG / "fig10_feature_importance_shap.png").exists():
        print("  fig10 is produced by scripts/13_shap.py")
    return made