"""Models for the benchmark. To add one, subclass Model (see base.py) and register it here."""
from .base import Model
from .baselines import ExactArm, Nearest
from .mlp import MLPModel
from .pc import PCModel

MODELS = {"pc": PCModel, "mlp": MLPModel, "nearest": Nearest, "exact": ExactArm}


def build(params, lengths, seed, limits=None):
    """Model from a [models.<name>] table: `type` picks the class, the rest are its keyword arguments."""
    params = dict(params)
    return MODELS[params.pop("type")](lengths, seed=seed, limits=limits, **params)
