# Train/test split justification (paste into the paper)

The dataset is partitioned at the level of entire flow cases rather than
individual mesh points. Adjacent points inside one simulation are strongly
spatially correlated; a random point-wise split would place near-duplicate
samples in both training and test sets and inflate the reported accuracy.
Splitting by case guarantees that every test point belongs to a simulation
the network has never seen, so the reported R^2 measures generalization to
unseen flow conditions rather than interpolation within a known field. Of
the 38 cases, 22 are used for training, 8 for
validation (model selection, early stopping, and learning-rate scheduling),
and 8 are held out for testing. The assignment was made once with a
fixed random seed (42) and kept frozen for every model and baseline in this
paper, so all methods are compared on identical data. In addition, an
out-of-distribution experiment holds out one entire flow geometry (all
periodic-hill cases) to test structural generalization (Section on OOD).
