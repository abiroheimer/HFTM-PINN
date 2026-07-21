# HFTM-PINN: paper-revision pipeline

Complete, modular pipeline for the revision of *"High-Fidelity Turbulence
Modeling: Enhancing Accuracy through PINN-Driven AI"* -- implements all 15
master-prompt tasks plus the faculty-review items (ablation, TBNN/RF/XGB
baselines, realizability, per-case analysis, tau_23 study, MC-Dropout UQ,
SHAP, 14 figures, LaTeX tables, and the paper text blocks).

```
hftm-pinn/
  config.py            <- every hyperparameter & column name (edit here)
  run_all.py           <- run the whole pipeline
  scripts/00..13_*.py  <- one numbered script per paper task
  scripts/tune_grid.py <- optional hyperparameter grid
  src/hftm/            <- library code (data, features, models, losses...)
  tools/make_synthetic_data.py  <- fake data for smoke-testing
  paper/               <- ready-to-paste text blocks (+ auto-written findings)
  outputs/             <- figures/ tables/ artifacts/ checkpoints/
  CHECKLIST.md         <- task -> file map + remaining manual items
```

## 0. If you already ran this pipeline once

See `CHECKLIST.md` -> "IMPORTANT -- architecture fix" at the top. Short
version: rerun `python run_all.py --from-step 03` to get corrected PINN
results (steps 00-02 don't need to be rerun).

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
GPU strongly recommended for the full run (any CUDA PyTorch build works;
the code auto-detects). No GPU? Use a free Kaggle/Colab GPU notebook:
upload this folder, `pip install -r requirements.txt`, run the same
commands.

## 2. Getting the data (two options)

The dataset is **McConkey et al. 2021**, Kaggle slug
`ryleymcconkey/ml-turbulence-dataset` (~1.6 GB). You need `komega.csv`
and `REF.csv` placed in `./data/`.

**Option A -- Kaggle API (recommended: scriptable, citable in the
reproducibility statement):**
```bash
pip install kaggle
# one-time: kaggle.com -> Account -> Create API token -> save kaggle.json
#   Linux/Mac: ~/.kaggle/kaggle.json   Windows: C:\Users\<you>\.kaggle\
kaggle datasets download -d ryleymcconkey/ml-turbulence-dataset -p data --unzip
# then move/rename so that data/komega.csv and data/REF.csv exist
```

**Option B -- manual:** download from the dataset's Kaggle page in the
browser, unzip, copy `komega.csv` and `REF.csv` into `data/`.

If the unzipped files are named differently (e.g. per-case files or
`komega_data.csv`), either rename them or point `KOMEGA_CSV`/`REF_CSV`
in `config.py` at the right paths -- then run step 0 below, which
verifies every required column and tells you exactly what to fix.

## 3. Smoke test first (5-15 min, no dataset needed)

```bash
python tools/make_synthetic_data.py     # fake data with the real schema
python run_all.py --quick               # end-to-end pipeline check
```
All figures/tables appear under `outputs/` -- with meaningless numbers.
Delete `data/*.csv` and `outputs/` before the real run.

## 4. Real run

```bash
python scripts/00_validate_data.py      # schema check -- run this FIRST
python run_all.py                       # full pipeline
python scripts/03_train_pinn.py --split ood --tag pinn_ood   # OOD test
```
Rough timings: on a T4/RTX GPU each network (PINN, 4 ablation runs,
TBNN, tau_23 reweight) trains in ~10-25 min at 50 epochs -> full
pipeline a few hours. On a laptop CPU expect several hours **per
network** -- use `--epochs 25` or a cloud GPU. Steps 07/09/11/12 only
read cached artifacts and rerun in seconds; `run_all.py --from-step 07`
resumes after a crash.

After the run, `scripts/01` prints the frozen case lists -- paste them
into `EXPLICIT_*_CASES` in `config.py` and keep them for the paper.

## 5. Where the paper content comes from

Open **CHECKLIST.md**: it maps every task/faculty item to its output
file and lists the (few) remaining manual steps -- pasting the
`paper/*.md` blocks, filling `[XX]` numbers from the tables, adding the
Wu-2018 citation, and the optional a posteriori OpenFOAM study.

## Notes on modeling choices (already reflected in the paper text blocks)

* The flagship PINN uses only the 8 invariant features; the raw 23-column
  feature set exists solely as ablation condition A.
* Physics and realizability penalties are computed in *physical* units
  (predictions un-standardized inside the loss) and divided by fixed
  train-set normalizers, so lambda_phys=0.1 / lambda_real=0.05 are
  meaningful relative weights -- state this in Methodology.
* Trees are trained on a 250k-row subsample (`TREE_TRAIN_CAP`) because
  RF on 540k x 8 does not fit laptop RAM; the test set is never
  subsampled.
