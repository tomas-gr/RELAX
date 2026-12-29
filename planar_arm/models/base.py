class Model:
    """Interface of every model in the benchmark.

    Arrays are numpy: angles q (n, n_joints) in radians, tips (n, 2) in cm.
    Hyperparameters are keyword arguments of __init__, filled from [models.<name>] in the config.

    Learned models should work with tips divided by `scale`, i.e. on the arm rescaled to a total
    length of 1: then errors, gradients and good hyperparameters don't depend on the arm's size.
    Energies are in those rescaled units, one value per sample.
    `limits` are the joint limits, a (n_joints, 2) array or None; reaching must keep q within them.
    """

    def __init__(self, lengths, seed=0, limits=None):
        self.lengths = list(lengths)
        self.n_joints = len(self.lengths)
        self.scale = sum(self.lengths)
        self.seed = seed
        self.limits = limits

    def fit(self, train, val):
        """Learn from the (q, tip) splits. Returns one dict per epoch (or an empty list)."""
        return []

    def predict(self, q):
        """Predicted tips for angles q."""
        raise NotImplementedError

    def free_energy(self, q, tip):
        """Energy of each (q, tip) pair with both clamped, or None if the model has no energy."""
        return None

    def reach(self, targets, q0, record):
        """Angles that bring the tip to `targets`, starting from q0, using only what the model learned.

        Returns (q, energy) after each number of steps in `record`: q has shape
        (len(record), n, n_joints) and energy, the energy each target is descending,
        (len(record), n), or None.
        """
        raise NotImplementedError

    def save(self, path):
        """Optional: write the learned weights. Models that save must also define load."""

    def load(self, path):
        raise NotImplementedError
