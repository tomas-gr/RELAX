"""Modelos disponibles y carga de modelos externos ("enchufar" una red nueva)."""

import importlib

from .base import ForwardModel
from .backprop import BackpropForward
from .baselines import NearestNeighbor, RandomPosture
from .pc import PCForward

REGISTRY = {
    "pc": PCForward,
    "backprop": BackpropForward,
    "nearest": NearestNeighbor,
    "random": RandomPosture,
}


def load_model_class(spec):
    """'pc' → modelo registrado; 'paquete.modulo:Clase' → cualquier ForwardModel importable."""
    if ":" in spec:
        module, _, name = spec.partition(":")
        cls = getattr(importlib.import_module(module), name)
    elif spec in REGISTRY:
        cls = REGISTRY[spec]
    else:
        raise ValueError(f"Modelo desconocido '{spec}'. Registrados: {sorted(REGISTRY)}; "
                         "o usar 'modulo:Clase'.")
    if not (isinstance(cls, type) and issubclass(cls, ForwardModel)):
        raise TypeError(f"{spec} no es una subclase de ForwardModel")
    return cls


__all__ = ["ForwardModel", "REGISTRY", "load_model_class",
           "PCForward", "BackpropForward", "NearestNeighbor", "RandomPosture"]
