# Feature-importance finding (paste into Discussion)

SHAP analysis on a Random-Forest surrogate and permutation importance on
the PINN itself agree on the dominant inputs. The most influential
feature is I2_trR2 (tr(R^2): rotation intensity (always <= 0; swirl strength)), followed by q7_ReWall (sqrt(k) d / nu_t: wall-distance turbulence Reynolds number (distinguishes near-wall from outer flow)) and I4_trR2S (tr(R^2 S): lowest-order strain-rotation interaction). This
matches turbulence-physics expectations: the anisotropic Reynolds
stresses are driven primarily by the local mean strain (through I1 and
I3), modulated by rotation (I2, I4, I5) and by wall proximity (q7, q8),
while the production-to-dissipation ratio q6 signals departure from
equilibrium. The consistency between an interpretable surrogate and the
network's own sensitivity supports that the PINN has learned a
physically meaningful mapping rather than a spurious statistical
shortcut, partially mitigating the black-box criticism of neural
turbulence closures.
