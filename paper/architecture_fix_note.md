# Architecture note: why the flagship model reconstructs tau through a tensor basis (paste into Methods, and optionally Discussion)

An early version of this model mapped the 8 rotation-invariant scalar
features directly to the 6 Reynolds-stress components through a fully
connected head. On the real dataset this direct-regression head badly
underperformed RANS itself (overall test R^2 = 0.156 vs 0.415 for RANS),
and even underperformed an otherwise-identical network trained on the raw,
non-invariant RANS features (R^2 = 0.812), despite the raw-feature network
having no explicit invariance guarantee at all.

The reason is a representational limitation, not an optimization failure.
Scalar invariants of the strain-rate and rotation-rate tensors (S, R) are,
by construction, blind to the physical orientation of the flow: two flow
states related by a rotation Q share identical invariants (I1 ... I5, q6,
q7, q8) but generally require Reynolds-stress components of different
sign. Concretely, for a simple shear S_12 = 0.5 rotated by 90 degrees about
the wall-normal axis, both states have the identical invariant fingerprint
[0.5, -0.5, 0, 0, -0.125, 0.09, 11.11, 1.0], yet a Boussinesq-consistent
closure requires tau_12 = -0.09 in one orientation and +0.09 in the other.
A network that receives only the invariants as input cannot distinguish
these cases and is forced toward an averaged (near-zero) prediction,
discarding the directional content of the target -- consistent with the
observed collapse in R^2.

We therefore replaced the direct regression head with a tensor-basis
reconstruction, following Pope's general effective-viscosity hypothesis
and the TBNN architecture of Ling, Kurzawski & Templeton (JFM 2016): the
network still consumes only the 8 rotation-invariant scalars and outputs
10 scalar coefficients g^(n), but the anisotropy tensor is reconstructed
as b = sum_n g^(n) T^(n), where the T^(n) are the (frame-consistent) Pope
tensor bases built from the actual S and R at each point. Because g^(n)
remains a function of invariants only, the mapping is still exactly
rotationally and Galilean invariant end to end; because T^(n) carries the
orientation information the invariants themselves lack, the model can now
recover the correct sign and direction of the stress tensor. The trunk
network (6 hidden layers, GELU, LayerNorm, dropout 0.1, Xavier-normal
init) and the full physics-informed loss (data + trace-consistency +
realizability terms) are otherwise unchanged; the basis contraction adds
zero trainable parameters.

The feature-set/loss ablation (Sec. Ablation, conditions A-D) intentionally
keeps the original direct-regression head so that it continues to document
this failure mode: conditions B-D (invariant features, with and without
the physics terms) all collapse to a similarly low R^2 regardless of the
loss configuration, showing that the missing tensor basis -- not the
physics/realizability terms -- is the binding constraint. All other
results in this paper (parity plots, per-case breakdown, uncertainty
quantification, SHAP analysis, computational cost) use the corrected
tensor-basis architecture.
