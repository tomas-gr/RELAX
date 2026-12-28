"""Datasets of (angles, tip) pairs and reaching problems.

To add a way of sampling postures, write `f(rng, n, n_joints, **options)` returning (n, n_joints)
angles and register it in SAMPLERS. Extra keys in the [data] config are passed as options.
"""
import numpy as np

from .arm import tip


def uniform(rng, n, n_joints):
    return rng.uniform(-np.pi, np.pi, (n, n_joints))


def limited(rng, n, n_joints, limits):
    low, high = np.asarray(limits, dtype=float).T
    return rng.uniform(low, high, (n, n_joints))


SAMPLERS = {"uniform": uniform, "limited": limited}


def make_dataset(data_cfg, lengths, seed):
    """{"train", "val", "test"} -> (q, tip) numpy arrays. Noise is added to train and val tips only."""
    options = dict(data_cfg)
    sampler = SAMPLERS[options.pop("sampler", "uniform")]
    sizes = [(name, options.pop("n_" + name)) for name in ("train", "val", "test")]
    noise = options.pop("noise", 0.0)
    rng = np.random.default_rng(seed)
    splits = {}
    for name, size in sizes:
        q = sampler(rng, size, len(lengths), **options)
        splits[name] = (q, tip(q, lengths))
    if noise:
        for name in ("train", "val"):
            q, x = splits[name]
            splits[name] = (q, x + rng.normal(0.0, noise, x.shape))
    return splits


def make_reach_problem(reach_cfg, lengths, seed):
    """Targets are tips of random postures (always reachable); starts are random or all zero."""
    rng = np.random.default_rng(seed)
    n, n_joints = reach_cfg["n_targets"], len(lengths)
    targets = tip(uniform(rng, n, n_joints), lengths)
    starts = reach_cfg.get("starts", "random")
    if starts == "random":
        q0 = uniform(rng, n, n_joints)
    elif starts == "zero":
        q0 = np.zeros((n, n_joints))
    else:
        raise ValueError(f"Unknown starts: {starts!r}")
    return targets, q0
