"""
Central configuration for the HFTM PINN paper-revision pipeline.

Everything the faculty review asks you to *state exactly* lives here:
architecture, initialization, regularization, batch size, learning rate,
scheduler, and the loss weights (lambda_data, lambda_phys, lambda_real).

Edit DATA_DIR if your CSVs live somewhere else.
"""
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"            # put komega.csv and REF.csv here
OUT = ROOT / "outputs"
ART = OUT / "artifacts"             # cached predictions / histories
TAB = OUT / "tables"                # csv / markdown / latex tables
FIG = OUT / "figures"               # all paper figures (300 dpi)
CKPT = OUT / "checkpoints"          # model weights

KOMEGA_CSV = DATA_DIR / "komega.csv"
REF_CSV = DATA_DIR / "REF.csv"

# ---------------------------------------------------------------------------
# Column schema (matches your claude.ipynb exactly)
# ---------------------------------------------------------------------------
CASE_COL = "Case"

TARGET_COLS = [
    "REF_tau_11", "REF_tau_12", "REF_tau_13",
    "REF_tau_22", "REF_tau_23", "REF_tau_33",
]
COMPONENTS = ["tau_11", "tau_12", "tau_13", "tau_22", "tau_23", "tau_33"]
DIAG_IDX = [0, 3, 5]                      # tau_11, tau_22, tau_33
OFFDIAG = [(1, 0, 3), (2, 0, 5), (4, 3, 5)]  # (idx_ij, idx_ii, idx_jj)

RANS_TAU_COLS = [
    "komega_turbR_11", "komega_turbR_12", "komega_turbR_13",
    "komega_turbR_22", "komega_turbR_23", "komega_turbR_33",
]

K_COL = "komega_k"
EPS_COL = "komega_epsilon"
OMEGA_COL = "komega_omega"
NUT_COL = "komega_nut"
WALLDIST_COL = "komega_wallDistance"
U_COLS = ["komega_U_1", "komega_U_2", "komega_U_3"]
S_COLS = ["komega_S_11", "komega_S_12", "komega_S_13",
          "komega_S_22", "komega_S_23", "komega_S_33"]
R_COLS = ["komega_R_12", "komega_R_13", "komega_R_23"]

# "Raw RANS" feature set = the 23 features used in your original notebook
# (NOT rotationally invariant -> used only for ablation condition A).
RAW_FEATURES = ([K_COL, EPS_COL, OMEGA_COL, NUT_COL, WALLDIST_COL]
                + U_COLS + S_COLS + R_COLS + RANS_TAU_COLS)

# Candidate coordinate columns (auto-detected; used only for contour plots).
COORD_CANDIDATES = [
    ("komega_C_1", "komega_C_2"), ("komega_Cx", "komega_Cy"),
    ("C_1", "C_2"), ("Cx", "Cy"), ("komega_x", "komega_y"), ("x", "y"),
]

# ---------------------------------------------------------------------------
# Invariant feature set (8 features) -- see src/hftm/features.py
# All are Galilean invariant and invariant under rotations/reflections.
# ---------------------------------------------------------------------------
INVARIANT_FEATURES = [
    "I1_trS2",      # tr(S_hat^2)          strain-rate intensity
    "I2_trR2",      # tr(R_hat^2)          rotation intensity (<= 0)
    "I3_trS3",      # tr(S_hat^3)          strain topology (axisymm. expansion/contraction)
    "I4_trR2S",     # tr(R_hat^2 S_hat)    strain-rotation interaction
    "I5_trR2S2",    # tr(R_hat^2 S_hat^2)  higher-order coupling
    "q6_PoverEps",  # P_k / eps = 2 nu_t S:S / eps  production-to-dissipation ratio
    "q7_ReWall",    # sqrt(k) * d / nu_t   wall-distance turbulence Reynolds number
    "q8_dOverLt",   # d * eps / k^{3/2}    wall distance / turbulence length scale
]

# ---------------------------------------------------------------------------
# Case-level train/val/test split (reproduces your notebook: shuffle with
# numpy seed 42, then 60/20/20 by case). To PIN the split for the paper,
# fill EXPLICIT_* lists after running scripts/01_dataset_table.py once --
# the script prints them ready to paste.
# ---------------------------------------------------------------------------
SPLIT_SEED = 42
SPLIT_FRACS = (0.6, 0.2, 0.2)
EXPLICIT_TRAIN_CASES: list[str] | None = None
EXPLICIT_VAL_CASES: list[str] | None = None
EXPLICIT_TEST_CASES: list[str] | None = None

# Out-of-distribution split: hold out one entire flow geometry.
# Flow-family keys matched as substrings of the upper-cased case name.
# Covers BOTH the real dataset naming (case_0p5, fp_1000, h20, convdiv12600,
# cbfs13700, squareDuctAve_Re_1100) and the synthetic smoke-test naming
# (PHLL_case_0p5, DUCT_1100, BUMP_h20, CNDV_12600). Bump cases named 'h20',
# 'h42' etc. are handled by a regex special case in src/hftm/data.py.
FLOW_PREFIXES = {
    "CASE_": "Periodic hills",              # real: case_0p5 ... case_1p5
    "PHLL": "Periodic hills",               # synthetic naming
    "CONVDIV": "Converging-diverging channel",  # real: convdiv12600/20580
    "CNDV": "Converging-diverging channel",     # synthetic naming
    "CBFS": "Curved backward-facing step",
    "FBFS": "Forward/backward-facing step",
    "DUCT": "Square duct",                  # matches squareDuctAve_Re_*
    "BUMP": "Parametric bump",              # synthetic; real h20..h42 via regex
    "FP_": "Flat plate boundary layer",     # real: fp_1000 ... fp_4060
    "CHAN": "Channel flow",
}
OOD_HOLDOUT_PREFIX = "CASE_"  # used when --split ood: holds out all
                              # periodic-hill cases (works for real and
                              # synthetic data alike)

# ---------------------------------------------------------------------------
# Model / training hyperparameters (state these EXACTLY in the paper)
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    hidden: tuple = (256, 256, 256, 128, 128, 64)
    activation: str = "GELU"
    layernorm: bool = True
    dropout: float = 0.10
    init: str = "xavier_normal"          # biases zero
    optimizer: str = "Adam"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    epochs: int = 50
    scheduler: str = "ReduceLROnPlateau"
    plateau_patience: int = 5
    plateau_factor: float = 0.5
    grad_clip: float = 1.0
    # Composite loss  L = ld*L_data + lp*L_phys + lr*L_real
    lambda_data: float = 1.0
    lambda_phys: float = 0.1
    lambda_real: float = 0.05
    # per-component data-loss weights [11,12,13,22,23,33]
    component_weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    seed: int = 42

TRAIN = TrainConfig()

# TBNN (Ling et al. 2016) baseline: 5 invariants -> 10 coefficients g^(n)
@dataclass
class TBNNConfig:
    hidden: tuple = (64, 64, 64, 64)     # ~Ling used 8x30; this is comparable capacity
    activation: str = "GELU"
    dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    epochs: int = 50
    seed: int = 42

TBNN = TBNNConfig()

# Traditional-ML baselines
RF_PARAMS = dict(n_estimators=200, max_depth=None, min_samples_leaf=2,
                 n_jobs=-1, random_state=42)
XGB_PARAMS = dict(n_estimators=600, max_depth=8, learning_rate=0.08,
                  subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                  random_state=42, n_jobs=-1)
# RF/XGB train on at most this many rows (subsampled) to stay tractable:
TREE_TRAIN_CAP = 250_000

# MC-Dropout uncertainty
MC_PASSES = 10

# Numerical guards
EPS_FLOOR = 1e-10          # avoid division by ~0 dissipation
FEATURE_CLIP_SIGMA = 12.0  # clip standardized features to +/- this many sigma


def ensure_dirs():
    for p in (OUT, ART, TAB, FIG, CKPT):
        p.mkdir(parents=True, exist_ok=True)