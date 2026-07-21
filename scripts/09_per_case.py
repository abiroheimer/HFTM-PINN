"""Task 9 -- Per-case R^2 breakdown.

Aggregate R^2 can hide the fact that one geometry works and another
fails. This produces the per-case table for PINN and RANS, the
mean +/- std across cases, and names the hardest cases.

Saves outputs/tables/per_case_r2_pinn.*, per_case_r2_rans.*,
per_case_mean_std.*  (heatmap fig8 comes from scripts/11_figures.py).
"""
from _common import ROOT  # noqa: F401

import pandas as pd

import config as C
from src.hftm.evaluate import mean_std_across_cases, per_case_r2, save_table
from src.hftm.train import load_preds


def main():
    a = load_preds("pinn")
    cases = a["cases"].astype(str)
    pc_p = per_case_r2(cases, a["y_true"], a["y_pred"])
    pc_r = per_case_r2(cases, a["y_true"], a["rans"])
    save_table(pc_p, "per_case_r2_pinn", float_fmt="%.3f",
               caption="PINN $R^2$ per held-out test case.")
    save_table(pc_r, "per_case_r2_rans", float_fmt="%.3f",
               caption="RANS baseline $R^2$ per held-out test case.")

    ms = pd.concat({"PINN": mean_std_across_cases(pc_p),
                    "RANS": mean_std_across_cases(pc_r)}, axis=1)
    save_table(ms, "per_case_mean_std", float_fmt="%.3f",
               caption="Mean $\\pm$ std of per-case $R^2$ across test "
                       "cases (robust alternative to pooled $R^2$).")
    print("\nPINN per-case R^2:\n", pc_p.round(3), sep="")
    print("\nMean +/- std across cases:\n", ms.round(3), sep="")

    hardest = pc_p.mean(axis=1).sort_values().head(3)
    note = ("Hardest test cases for the PINN (lowest mean R^2 over "
            "components):\n" +
            "\n".join(f"  {c}: {v:.3f}" for c, v in hardest.items()) +
            "\nDiscuss these in Sec. Results (typically separation/"
            "reattachment-dominated cases or Reynolds numbers at the edge "
            "of the training range).")
    (C.ROOT / "paper" / "per_case_notes.md").write_text(note)
    print("\n" + note)


if __name__ == "__main__":
    main()
