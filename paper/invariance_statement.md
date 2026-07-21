# Invariance statement (paste into Methodology; faculty item)

All eight network inputs are scalar invariants constructed from the
non-dimensionalized mean strain-rate tensor S-hat = (k/eps) S and
rotation-rate tensor R-hat = (k/eps) R, together with the scalars k, eps,
nu_t, and wall distance d. Because every feature is either a tensor trace
(I1 = tr(S-hat^2), I2 = tr(R-hat^2), I3 = tr(S-hat^3), I4 = tr(R-hat^2
S-hat), I5 = tr(R-hat^2 S-hat^2)) or a ratio of frame-independent scalars
(P_k/eps, sqrt(k) d / nu_t, d eps / k^{3/2}), the input representation is
exactly invariant under Galilean transformations (no raw velocities enter
the model) and under arbitrary rotations and reflections of the
coordinate frame. We verified this numerically: applying a random 3-D
rotation Q to the input tensors (S -> Q S Q^T, R -> Q R Q^T) changes
every feature by at most [INSERT worst-case value printed by
scripts/02_features.py, typically ~1e-15] of its natural magnitude scale
(||S-hat||^p ||R-hat||^q for the matching tensor powers), i.e. machine
precision.

One honest caveat to state alongside this (the reviewers will otherwise
raise it): the *outputs* are the six Cartesian stress components, so the
end-to-end mapping is invariant in its inputs but not equivariant in its
outputs, unlike a TBNN whose tensor-basis expansion is fully
frame-equivariant. We accept this trade-off deliberately: direct
component regression avoids the ill-conditioning of the basis expansion
near zero strain and empirically achieves higher accuracy (Table
[ablation/TBNN comparison]), while the invariant inputs still remove the
dominant source of frame dependence that afflicts raw-feature models.
