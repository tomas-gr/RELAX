"""Datasets of (angles, tip) pairs and reaching problems.

Postures always respect the arm's joint limits (None: every joint turns freely).
To add a way of sampling postures, write `f(rng, n, lengths, limits, **options)` returning
(n, n_joints) angles and register it in SAMPLERS. Extra keys in the [data] config are passed as
options.
"""
import numpy as np

from .arm import tip


def uniform(rng, n, lengths, limits=None):
    """Angles uniform within the limits."""
    low, high = (-np.pi, np.pi) if limits is None else limits.T
    return rng.uniform(low, high, (n, len(lengths)))


def uniform_space(rng, n, lengths, limits=None, pool=1_000_000, bins=50):
    """Postures whose tips cover the workspace evenly, without inverse kinematics.

    Draws `pool` uniform postures, lays a bins x bins grid over the workspace and keeps n of them,
    each with probability 1 / (tips in its cell). Every occupied cell then gets the same share.
    With many joints the outer edge stays thin (almost straight postures are rare): raise `pool`.
    """
    q = uniform(rng, max(pool, n), lengths, limits)
    x = tip(q, lengths)
    edges = np.linspace(-sum(lengths), sum(lengths), bins + 1)
    cell = np.digitize(x[:, 0], edges) * (bins + 2) + np.digitize(x[:, 1], edges)
    _, inverse, counts = np.unique(cell, return_inverse=True, return_counts=True)
    weights = 1 / counts[inverse]
    return q[rng.choice(len(q), n, replace=False, p=weights / weights.sum())]


SAMPLERS = {"uniform": uniform, "uniform_space": uniform_space}


def make_dataset(data_cfg, lengths, seed, limits=None):
    """{"train", "val", "test"} -> (q, tip) numpy arrays. Noise is added to train and val tips only."""
    options = dict(data_cfg)
    sampler = SAMPLERS[options.pop("sampler", "uniform")]
    sizes = [(name, options.pop("n_" + name)) for name in ("train", "val", "test")]
    noise = options.pop("noise", 0.0)
    rng = np.random.default_rng(seed)
    splits = {}
    for name, size in sizes:
        q = sampler(rng, size, lengths, limits, **options)
        splits[name] = (q, tip(q, lengths))
    if noise:
        for name in ("train", "val"):
            q, x = splits[name]
            splits[name] = (q, x + rng.normal(0.0, noise, x.shape))
    return splits


def make_reach_problem(reach_cfg, lengths, seed, limits=None):
    """Targets are tips of postures from a sampler without options, so they are reachable within
    the limits. Starts are random or all zero (moved inside the limits)."""
    rng = np.random.default_rng(seed)
    n = reach_cfg["n_targets"]
    targets = tip(SAMPLERS[reach_cfg.get("targets", "uniform")](rng, n, lengths, limits), lengths)
    starts = reach_cfg.get("starts", "random")
    if starts == "random":
        q0 = uniform(rng, n, lengths, limits)
    elif starts == "zero":
        q0 = np.zeros((n, len(lengths)))
        if limits is not None:
            q0 = np.clip(q0, limits[:, 0], limits[:, 1])
    else:
        raise ValueError(f"Unknown starts: {starts!r}")
    return targets, q0
