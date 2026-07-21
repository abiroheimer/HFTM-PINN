"""Task 11 -- Regenerate every figure from saved artifacts (fast, no
training). Figures that are missing their artifact are skipped with a
message telling you which script to run. fig10 (SHAP) is produced by
scripts/13_shap.py; fig0 (Reynolds coverage) by scripts/01."""
from _common import ROOT  # noqa: F401

from src.hftm.figures import generate_all

if __name__ == "__main__":
    generate_all()
