# Abstract + contribution statement (Task 15)

## Abstract (148 words -- update bracketed numbers after the full run)

Reynolds-averaged Navier-Stokes (RANS) solvers remain the workhorse of
industrial CFD, but their linear eddy-viscosity closures mispredict
Reynolds stresses in separated and anisotropic flows. We present a
physics-informed neural network that corrects k-omega Reynolds stresses
toward DNS/LES fidelity using only frame-invariant inputs: five tensor
invariants of the normalized strain- and rotation-rate tensors plus
three physics-based scalars. The loss combines data fidelity with a
trace-consistency term and differentiable realizability penalties. On
902,812 samples from 38 canonical flow cases (McConkey et al., 2021),
with entire cases held out, the model raises R^2 for the shear stress
tau_12 from 0.726 (RANS) to 0.954 and for tau_11 from 0.536 to 0.902,
outperforming TBNN, random-forest, and gradient-boosting baselines,
while reducing realizability violations from [XX]% to [XX]%. Ablations
isolate the contribution of invariant inputs and each physics term, and
MC-Dropout supplies calibrated-checked uncertainty estimates.

## Contribution statement (3 sentences -- paste at end of Introduction)

This paper makes three contributions: (1) a physics-informed
Reynolds-stress correction network whose inputs are Galilean- and
rotationally-invariant tensor invariants and whose loss enforces trace
consistency and realizability through differentiable penalties; (2) a
controlled ablation and baseline study -- against a plain MLP, TBNN
(Ling et al., 2016), random forests, and XGBoost on identical case-level
splits -- that isolates where the accuracy gains come from; and (3) an
honest characterization of the method's boundaries, including a
signal-to-noise explanation of the tau_23 failure mode, per-case
generalization analysis, out-of-distribution tests on withheld
geometries, and MC-Dropout uncertainty with empirical coverage checks.
