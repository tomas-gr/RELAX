"""Datasets of (angles, tip) pairs and reaching problems.

Postures always respect the arm's joint limits (None: every joint turns freely).
To add a way of sampling postures, write `f(rng, n, lengths, limits, **options)` returning
(n, n_joints) angles and register it in SAMPLERS. Extra keys in the [data] config are passed as
options.
"""
import numpy as np

from .arm import as_limits, tip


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
    """{"train", "val", "test"} -> (q, tip) numpy arrays. Noise is added to train and val tips only.

    The test split can be fixed (`test_sampler`, with its default options, and `test_limits`): it
    is then drawn from its own random stream, so that models trained on different data or with
    different joint limits are tested on exactly the same postures.
    """
    options = dict(data_cfg)
    name = options.pop("sampler", "uniform")
    fixed_test = "test_sampler" in options or "test_limits" in options
    test_name = options.pop("test_sampler", name)
    test_limits = as_limits(options.pop("test_limits"), len(lengths)) if "test_limits" in options else limits
    sizes = [(split, options.pop("n_" + split)) for split in ("train", "val", "test")]
    noise = options.pop("noise", 0.0)
    rng = np.random.default_rng(seed)
    splits = {}
    for split, size in sizes:
        if split == "test" and fixed_test:
            q = SAMPLERS[test_name](np.random.default_rng([seed, 1]), size, lengths, test_limits,
                                    **(options if test_name == name else {}))
        else:
            q = SAMPLERS[name](rng, size, lengths, limits, **options)
        splits[split] = (q, tip(q, lengths))
    if noise:
        for name in ("train", "val"):
            q, x = splits[name]
            splits[name] = (q, x + rng.normal(0.0, noise, x.shape))
    return splits


def make_reach_problem(reach_cfg, lengths, seed, limits=None):
    """Targets are tips of postures from a sampler without options, drawn within `limits` of the
    [reach] config (default: the arm's limits), so the same targets can be given to arms with
    different limits. Starts are random within those limits or all zero, and then moved inside
    the arm's limits."""
    rng = np.random.default_rng(seed)
    n = reach_cfg["n_targets"]
    postures = as_limits(reach_cfg["limits"], len(lengths)) if "limits" in reach_cfg else limits
    targets = tip(SAMPLERS[reach_cfg.get("targets", "uniform")](rng, n, lengths, postures), lengths)
    starts = reach_cfg.get("starts", "random")
    if starts == "random":
        q0 = uniform(rng, n, lengths, postures)
    elif starts == "zero":
        q0 = np.zeros((n, len(lengths)))
    else:
        raise ValueError(f"Unknown starts: {starts!r}")
    if limits is not None:
        q0 = np.clip(q0, limits[:, 0], limits[:, 1])
    return targets, q0
