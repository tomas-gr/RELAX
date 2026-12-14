"""Líneas de base sin aprendizaje profundo: dan el piso y el techo de referencia."""

import numpy as np

from .base import ForwardModel


class RandomPosture(ForwardModel):
    """Piso: predice siempre la posición media y en la etapa B elige una postura al azar.
    Un modelo que no le gana a esto no aprendió nada."""

    def fit(self, x, y, x_val, y_val):
        self.mean = y.mean(axis=0)
        self.rng = np.random.default_rng(self.seed)
        return []

    def predict(self, x):
        return np.repeat(self.mean[None], len(x), axis=0)

    def infer(self, y_target, x_init):
        return self.rng.uniform(-1, 1, size=(len(y_target), self.n_joints))


class NearestNeighbor(ForwardModel):
    """Memoria pura: busca en el entrenamiento el ejemplo más parecido.

    Etapa A: posición del ángulo de entrenamiento más cercano.
    Etapa B: ángulos del ejemplo cuya posición está más cerca del objetivo.
    Su error depende solo de la densidad del muestreo; una red que generaliza bien
    debería igualarlo o superarlo.
    """

    def fit(self, x, y, x_val, y_val):
        self.x, self.y = np.asarray(x), np.asarray(y)
        return []

    @staticmethod
    def _nearest(queries, keys, chunk=512):
        out = np.empty(len(queries), dtype=int)
        for start in range(0, len(queries), chunk):
            q = queries[start:start + chunk]
            out[start:start + chunk] = ((q[:, None, :] - keys[None]) ** 2).sum(-1).argmin(1)
        return out

    def predict(self, x):
        return self.y[self._nearest(np.asarray(x), self.x)]

    def infer(self, y_target, x_init):
        return self.x[self._nearest(np.asarray(y_target), self.y)]
