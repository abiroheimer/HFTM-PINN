# Limitations (paste as its own section before Conclusion; ~200 words)

This study has several limitations. First, all training and evaluation
data come from canonical two-dimensional-mean, incompressible,
low-to-moderate Reynolds-number flows (periodic hills, ducts, bumps,
converging-diverging channels); performance on strongly
three-dimensional, separated, compressible, or high-Re industrial flows
is untested, and our out-of-distribution experiment shows accuracy
degrades when an entire geometry family is withheld. Second, the model
requires high-fidelity DNS/LES labels for training, which limits
applicability to regimes where such data exist. Third, evaluation is
a priori: we compare predicted stresses against DNS at frozen RANS
inputs, but do not inject the corrected stresses back into a CFD solver,
so a posteriori stability and mean-flow improvement remain future work.
Fourth, the near-zero spanwise shear component tau_23 is not predicted
reliably (R^2 ~ [0.23]); as shown in Section [tau23], this reflects a
signal-to-noise limit of the dataset rather than an optimization
failure, but it means the method is validated only for the dynamically
significant components. Fifth, although invariant inputs, physics
constraints, and SHAP analysis improve interpretability, the network
remains a black box relative to algebraic closures. Finally, MC-Dropout
provides only approximate uncertainty, with coverage of [fill from
Table uq_coverage]% at +/-2 sigma.
