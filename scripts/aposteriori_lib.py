"""Reusable a-posteriori comparison machinery for the periodic-hills study.

Single source of truth for OpenFOAM field parsing, DNS interpolation, and the
per-station streamwise-velocity L2 error vs DNS. Every phase of the study
(gamma sweep, solver sensitivity, iterative coupling, multi-case) imports from
here so the L2 numbers are always computed the same way (Rule R4).

The reference implementation is the original compare_aposteriori.py; this module
reproduces its logic exactly (same stations, same HALF_WIDTH band, same
np.interp DNS-onto-CFD-y interpolation, same U/Ub normalization).

Functions
---------
read_foam_vector(path)          -> (N,3) internalField nonuniform List<vector>
read_foam_scalar(path)          -> (N,)  internalField (uniform or nonuniform)
read_dns(path)                  -> (x, y, U)  DNS mean_files.dat columns
station_l2(xc, yc, U, xd, yd, Ud, xs) -> (l2, y, U_cfd, U_dns_on_cfd) for one station
evaluate_field(C, U, dns, Ub)   -> dict: per-station L2 array + overall mean
compare(C, U_rans, U_ml, dns, Ub, out_prefix) -> writes csv+png, returns summary

All L2 values are on U/Ub. Ub defaults to the case's own meanVelocityForce Ubar.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Standard periodic-hills stations (x/h) and gathering band, matching the
# original compare_aposteriori.py exactly.
STATIONS = [0.05, 0.5, 1, 2, 3, 4, 5, 6, 7, 8]
HALF_WIDTH = 0.15


# ---------------------------------------------------------------------------
# OpenFOAM field parsers
# ---------------------------------------------------------------------------
def read_foam_vector(path) -> np.ndarray:
    """Parse an OpenFOAM internalField nonuniform List<vector>. Returns (N,3)."""
    txt = Path(path).read_text()
    i = txt.index("internalField")
    lp = txt.index("(", i)
    close = txt.index("\n)", lp)
    body = txt[lp + 1:close]
    vals = []
    for line in body.splitlines():
        s = line.strip()
        if not s or s[0] != "(":
            continue
        nums = s.strip("()").split()
        if len(nums) == 3:
            vals.append([float(x) for x in nums])
    return np.array(vals)


def read_foam_scalar(path) -> np.ndarray:
    """Parse an OpenFOAM internalField scalar field (uniform OR nonuniform).

    Returns a 1-D array. For a uniform field the single value is returned as a
    length-1 array (caller broadcasts if it knows the cell count).
    """
    txt = Path(path).read_text()
    i = txt.index("internalField")
    firstline = txt[i:txt.index("\n", i)]
    if "nonuniform" not in firstline and "uniform" in firstline:
        val = float(firstline.split("uniform")[1].split(";")[0].strip())
        return np.array([val])
    lp = txt.index("(", i)
    close = txt.index("\n)", lp)
    body = txt[lp + 1:close]
    vals = []
    for line in body.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            vals.append(float(s))
        except ValueError:
            continue
    return np.array(vals)


def read_foam_tensor6(path) -> np.ndarray:
    """Parse an OpenFOAM internalField nonuniform List<symmTensor>. Returns (N,6)
    in (xx xy xz yy yz zz) order."""
    txt = Path(path).read_text()
    i = txt.index("internalField")
    lp = txt.index("(", i)
    close = txt.index("\n)", lp)
    body = txt[lp + 1:close]
    vals = []
    for line in body.splitlines():
        s = line.strip()
        if not s or s[0] != "(":
            continue
        nums = s.strip("()").split()
        if len(nums) == 6:
            vals.append([float(x) for x in nums])
    return np.array(vals)


def read_foam_tensor9(path) -> np.ndarray:
    """Parse an OpenFOAM internalField nonuniform List<tensor>. Returns (N,9)
    in (xx xy xz yx yy yz zx zy zz) order."""
    txt = Path(path).read_text()
    i = txt.index("internalField")
    lp = txt.index("(", i)
    close = txt.index("\n)", lp)
    body = txt[lp + 1:close]
    vals = []
    for line in body.splitlines():
        s = line.strip()
        if not s or s[0] != "(":
            continue
        nums = s.strip("()").split()
        if len(nums) == 9:
            vals.append([float(x) for x in nums])
    return np.array(vals)


def read_dns(path):
    """DNS mean_files.dat: whitespace columns x y U V (+more). Returns x,y,U."""
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1], data[:, 2]


# ---------------------------------------------------------------------------
# Per-station L2
# ---------------------------------------------------------------------------
def _profile_at(xc, yc, U, xs, half=HALF_WIDTH):
    m = np.abs(xc - xs) < half
    if m.sum() < 3:
        return None, None
    order = np.argsort(yc[m])
    return yc[m][order], U[m][order]


def station_l2(xc, yc, U_cfd, xd, yd, Ud, xs, half=HALF_WIDTH):
    """L2 of (U_cfd - DNS)/Ub already applied by caller. Returns
    (l2, y, U_cfd_profile, U_dns_on_cfd) or (None, None, None, None)."""
    y, Up = _profile_at(xc, yc, U_cfd, xs, half)
    if y is None:
        return None, None, None, None
    md = np.abs(xd - xs) < half
    if md.sum() < 3:
        xs_near = xd[np.argmin(np.abs(xd - xs))]
        md = np.abs(xd - xs_near) < 1e-6
    yy, UU = yd[md], Ud[md]
    o = np.argsort(yy)
    yy, UU = yy[o], UU[o]
    Ud_on = np.interp(y, yy, UU)
    l2 = float(np.sqrt(np.mean((Up - Ud_on) ** 2)))
    return l2, y, Up, Ud_on


def evaluate_field(C_path, U_path, dns_path, Ub, stations=STATIONS):
    """Per-station and overall L2 of a single velocity field vs DNS.

    Returns dict with keys: 'stations', 'l2' (list aligned to stations that had
    cells), 'l2_by_station' (dict xs->l2), 'overall' (mean over valid stations).
    """
    C = read_foam_vector(C_path)
    xc, yc = C[:, 0], C[:, 1]
    Ux = read_foam_vector(U_path)[:, 0] / Ub
    xd, yd, Ud = read_dns(dns_path)
    l2s, valid, by = [], [], {}
    for xs in stations:
        l2, *_ = station_l2(xc, yc, Ux, xd, yd, Ud, xs)
        if l2 is None:
            continue
        l2s.append(l2)
        valid.append(xs)
        by[xs] = l2
    return {"stations": valid, "l2": l2s, "l2_by_station": by,
            "overall": float(np.mean(l2s))}


def compare(C_path, U_rans_path, U_ml_path, dns_path, Ub,
            out_prefix, title="", stations=STATIONS):
    """Full RANS-vs-ML-vs-DNS comparison: writes <out_prefix>_l2.csv and
    <out_prefix>_profiles.png, returns a summary dict."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = read_foam_vector(C_path)
    xc, yc = C[:, 0], C[:, 1]
    U_rans = read_foam_vector(U_rans_path)[:, 0] / Ub
    U_ml = read_foam_vector(U_ml_path)[:, 0] / Ub
    xd, yd, Ud = read_dns(dns_path)

    ncol = 5
    nrow = int(np.ceil(len(stations) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 3.2 * nrow),
                             sharey=True)
    axes = np.atleast_1d(axes).ravel()

    rows, l2r_all, l2m_all = [], [], []
    for ax, xs in zip(axes, stations):
        l2r, yr, Ur, Ud_r = station_l2(xc, yc, U_rans, xd, yd, Ud, xs)
        l2m, ym, Um, _ = station_l2(xc, yc, U_ml, xd, yd, Ud, xs)
        if l2r is None:
            ax.set_title(f"x/h={xs} (no cells)")
            continue
        l2r_all.append(l2r)
        l2m_all.append(l2m)
        rows.append((xs, l2r, l2m, 100 * (l2r - l2m) / l2r if l2r > 0 else 0))
        ax.plot(Ur, yr, "r--", lw=1.3, label="RANS")
        ax.plot(Um, ym, "b-", lw=1.3, label="ML-corrected")
        ax.plot(Ud_r, yr, "k-", lw=1.6, label="DNS")
        ax.set_title(f"x/h = {xs}")
        ax.set_xlabel(r"$U/U_b$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("y/h")
    axes[0].legend(fontsize=8, loc="best")
    for ax in axes[len(stations):]:
        ax.axis("off")
    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    png = Path(f"{out_prefix}_profiles.png")
    fig.savefig(png, dpi=160, bbox_inches="tight")
    plt.close(fig)

    l2r_m = float(np.mean(l2r_all))
    l2m_m = float(np.mean(l2m_all))
    csv = Path(f"{out_prefix}_l2.csv")
    with csv.open("w") as f:
        f.write("x_over_h,L2_RANS,L2_ML,pct_reduction\n")
        for xs, a, b, p in rows:
            f.write(f"{xs},{a:.5f},{b:.5f},{p:.1f}\n")
        f.write(f"OVERALL,{l2r_m:.5f},{l2m_m:.5f},"
                f"{100*(l2r_m-l2m_m)/l2r_m:.1f}\n")
    return {"rans": l2r_m, "ml": l2m_m,
            "pct": 100 * (l2r_m - l2m_m) / l2r_m,
            "rows": rows, "csv": str(csv), "png": str(png)}


# ---------------------------------------------------------------------------
# Reattachment length (Phase 6.4)
# ---------------------------------------------------------------------------
def _near_wall_profile(xp, yp, up, nbins=120, x_lo=0.0, x_hi=None):
    """Bottom-wall near-wall streamwise velocity vs x. Periodic hills have a
    CURVED lower wall (elevated over the hills), so we bin x and take the cell
    with the smallest y in each bin — that is the near-wall cell just above the
    wall at that station, whatever the local wall height. Returns (x_bin, u_wall)."""
    if x_hi is None:
        x_hi = xp.max()
    edges = np.linspace(x_lo, x_hi, nbins + 1)
    xb, ub = [], []
    for i in range(nbins):
        m = (xp >= edges[i]) & (xp < edges[i + 1])
        if m.sum() == 0:
            continue
        j = np.argmin(yp[m])
        xb.append(0.5 * (edges[i] + edges[i + 1]))
        ub.append(up[m][j])
    return np.array(xb), np.array(ub)


def _first_sign_change(xs, us, x_lo, x_hi):
    """Most-upstream x in (x_lo,x_hi) where u crosses from <0 to >=0 (reattach)."""
    win = (xs > x_lo) & (xs < x_hi)
    xs, us = xs[win], us[win]
    if len(xs) < 5:
        return None
    for i in range(1, len(xs)):
        if us[i - 1] < 0 <= us[i]:
            x0, x1, u0, u1 = xs[i - 1], xs[i], us[i - 1], us[i]
            return x0 + (0 - u0) * (x1 - x0) / (u1 - u0)
    return None


def reattachment_length(C_path, U_path, x_lo=0.3, x_hi=None):
    """Bottom-wall reattachment x_r from a CFD run: near-wall Ux sign change
    (negative recirculation -> positive) downstream of the hill. Returns x_r."""
    C = read_foam_vector(C_path)
    Ux = read_foam_vector(U_path)[:, 0]
    if x_hi is None:
        x_hi = C[:, 0].max() - 0.5
    xb, ub = _near_wall_profile(C[:, 0], C[:, 1], Ux, x_lo=0.0, x_hi=C[:, 0].max())
    return _first_sign_change(xb, ub, x_lo, x_hi)


def reattachment_from_dns(dns_path, x_lo=0.3, x_hi=None):
    """Reattachment x_r from the DNS point cloud. The rectilinear DNS grid has
    masked (U=0) points below the curved wall; per x-bin we take the lowest y
    among points with |U|>tiny (the first real fluid cell above the wall)."""
    x, y, U = read_dns(dns_path)
    valid = np.abs(U) > 1e-9
    x, y, U = x[valid], y[valid], U[valid]
    if x_hi is None:
        x_hi = x.max() - 0.5
    xb, ub = _near_wall_profile(x, y, U, x_lo=0.0, x_hi=x.max())
    return _first_sign_change(xb, ub, x_lo, x_hi)
