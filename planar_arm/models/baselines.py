"""Reference models that are not learned networks."""
import numpy as np

from ..arm import tip
from .base import Model
from .torch_utils import as_tensor, output_energy, relax


def features(q):
    """Angles as cos/sin, so that -pi and pi are neighbours."""
    return np.concatenate([np.cos(q), np.sin(q)], axis=-1)


def nearest(queries, points, chunk=500):
    """Index of the nearest point for each query (squared Euclidean distance), `chunk` queries at a
    time so that memory stays small with large training sets."""
    norms = (points ** 2).sum(1)
    return np.concatenate([((q ** 2).sum(1)[:, None] - 2 * q @ points.T + norms).argmin(axis=1)
                           for q in np.array_split(queries, max(1, -(-len(queries) // chunk)))])


class Nearest(Model):
    """Lookup table of the training set: predicts the tip of the closest training posture and
    reaches by jumping to the training posture whose tip is closest to the target (training
    postures respect the joint limits)."""

    def fit(self, train, val):
        self.q, self.tip = train
        return []

    def predict(self, q):
        return self.tip[nearest(features(q), features(self.q))]

    def reach(self, targets, q0, record):
        q = self.q[nearest(np.asarray(targets), self.tip)]
        return np.stack([q0 if step == 0 else q for step in record]).astype(float), None


class ExactArm(Model):
    """The true kinematics: zero forward error, and reaching by gradient descent on the exact
    tip position. An upper bound for gradient-based reaching with the same step size."""

    def __init__(self, lengths, seed=0, limits=None, reach_lr_q=0.2):
        super().__init__(lengths, seed, limits)
        self.reach_lr_q = reach_lr_q

    def predict(self, q):
        return tip(q, self.lengths)

    def free_energy(self, q, tips):
        return np.zeros(len(q))

    def reach(self, targets, q0, record):
        target = as_tensor(targets / self.scale)
        return relax(q0, record, lambda q: output_energy(tip(q, self.lengths) / self.scale, target),
                     self.reach_lr_q, limits=self.limits)
