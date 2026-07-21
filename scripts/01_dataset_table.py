"""Task 1 -- Dataset documentation.

Produces:
  outputs/tables/case_table.{csv,md,tex}   (all cases: type, Re, n, split)
  outputs/tables/flow_type_summary.csv
  outputs/figures/fig0_reynolds_coverage.png
  paper/split_justification.md             (paragraph for the paper)
and prints the explicit train/val/test case lists to pin in config.py.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import prepare  # noqa: F401 (bootstraps sys.path)
import config as C
from src.hftm import data as D
from src.hftm.evaluate import save_table


def main(split="random", ood_prefix=None):
    C.ensure_dirs()
    df = D.load_merged()
    splits = D.split_cases(df, mode=split, ood_prefix=ood_prefix)
    table = D.case_table(df, splits)
    save_table(table.set_index(C.CASE_COL), "case_table", float_fmt="%.0f",
               caption="All flow cases: type, Reynolds number, number of "
                       "points, and train/val/test assignment.")

    summ = table.groupby("flow_type").agg(
        cases=("Case", "count"), points=("n_points", "sum"),
        Re_min=("Re_parsed", "min"), Re_max=("Re_parsed", "max"))
    save_table(summ, "flow_type_summary", float_fmt="%.0f")
    print("\n", summ, sep="")

    # Reynolds-number coverage
    re_vals = table["Re_parsed"].dropna().to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    if len(re_vals):
        ax.hist(re_vals, bins=np.logspace(np.log10(max(re_vals.min(), 100)),
                                          np.log10(re_vals.max() * 1.1), 15),
                color="#2E6F9E", edgecolor="white")
        ax.set_xscale("log")
    ax.set(xlabel="Reynolds number (parsed from case name)",
           ylabel="Number of cases", title="Reynolds-number coverage")
    fig.savefig(C.FIG / "fig0_reynolds_coverage.png", dpi=300,
                bbox_inches="tight")
    print("  figure saved: outputs/figures/fig0_reynolds_coverage.png")
    n_nan = table["Re_parsed"].isna().sum()
    if n_nan:
        print(f"  NOTE: Re could not be parsed for {n_nan} cases -- fill "
              "those cells in outputs/tables/case_table.csv by hand "
              "(e.g. from the McConkey et al. 2021 paper, Table 2).")

    # Explicit split lists -> paste into config.py to pin the paper split
    print("\nPaste into config.py to freeze this split for the paper:\n")
    for name in ("train", "val", "test"):
        print(f"EXPLICIT_{name.upper()}_CASES = {sorted(splits[name])!r}\n")

    (C.ROOT / "paper" / "split_justification.md").write_text(
        SPLIT_JUSTIFICATION.format(
            n_cases=df[C.CASE_COL].nunique(),
            n_train=len(splits["train"]), n_val=len(splits["val"]),
            n_test=len(splits["test"])))
    print("paper/split_justification.md written (paste into Sec. IV.A).")


SPLIT_JUSTIFICATION = """\
# Train/test split justification (paste into the paper)

The dataset is partitioned at the level of entire flow cases rather than
individual mesh points. Adjacent points inside one simulation are strongly
spatially correlated; a random point-wise split would place near-duplicate
samples in both training and test sets and inflate the reported accuracy.
Splitting by case guarantees that every test point belongs to a simulation
the network has never seen, so the reported R^2 measures generalization to
unseen flow conditions rather than interpolation within a known field. Of
the {n_cases} cases, {n_train} are used for training, {n_val} for
validation (model selection, early stopping, and learning-rate scheduling),
and {n_test} are held out for testing. The assignment was made once with a
fixed random seed (42) and kept frozen for every model and baseline in this
paper, so all methods are compared on identical data. In addition, an
out-of-distribution experiment holds out one entire flow geometry (all
periodic-hill cases) to test structural generalization (Section on OOD).
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="random",
                    choices=["random", "explicit", "ood"])
    ap.add_argument("--ood-prefix", default=None)
    a = ap.parse_args()
    main(a.split, a.ood_prefix)
