class Model:
    """Interface of every model in the benchmark.

    Arrays are numpy: angles q (n, n_joints) in radians, tips (n, 2) in cm.
    Hyperparameters are keyword arguments of __init__, filled from [models.<name>] in the config.

    Learned models should work with tips divided by `scale`, i.e. on the arm rescaled to a total
    length of 2: then errors, gradients and good hyperparameters don't depend on the arm's size.
    """

    def __init__(self, lengths, seed=0):
        self.lengths = list(lengths)
        self.n_joints = len(self.lengths)
        self.scale = sum(self.lengths) / 2
        self.seed = seed

    def fit(self, train, val):
        """Learn from the (q, tip) splits. Returns one dict per epoch (or an empty list)."""
        return []

    def predict(self, q):
        """Predicted tips for angles q."""
        raise NotImplementedError

    def reach(self, targets, q0, record):
        """Angles that bring the tip to `targets`, starting from q0, using only what the model learned.

        Returns q after each number of steps in `record`, shape (len(record), n, n_joints).
        """
        raise NotImplementedError

    def save(self, path):
        """Optional: write whatever is needed to reload the model."""
