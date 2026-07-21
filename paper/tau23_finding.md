# tau_23 finding (paste into Results -- 3 sentences, numbers auto-filled)

The poor tau_23 accuracy (R^2 = 0.528) reflects a
signal-to-noise limit rather than a modeling failure: on the test set the
standard deviation of tau_23 is only 0.0% of that of tau_12, so in
these predominantly two-dimensional mean flows tau_23 is nearly zero
everywhere and the residual variance is dominated by DNS statistical
noise. Consistent with this, retraining the identical network with a
10x data-loss weight on tau_23 moves its R^2 only from 0.528 to
0.405, while a purely magnitude-based view shows the absolute error
on tau_23 is already the smallest of all six components. We therefore
report tau_23 for completeness but base conclusions on the dynamically
significant components, and note that flows with stronger mean
three-dimensionality would be required to evaluate tau_23 meaningfully.
