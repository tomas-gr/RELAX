"""Contrato que cumple cualquier red para entrar al benchmark.

Para probar una red nueva alcanza con heredar de `ForwardModel` e implementar
`fit`, `predict` y (para la etapa B) `infer`. El benchmark se encarga de MIMo, los
datos, la normalización, las métricas y los gráficos.

Todo lo que reciben y devuelven estos métodos está NORMALIZADO:
- ángulos: (N, n_joints), en [-1, 1] (= límites articulares de MIMo);
- posiciones: (N, n_outputs), estandarizadas (media 0, desvío 1 por coordenada).

Ejemplo mínimo (archivo `mis_modelos/lineal.py`)::

    import numpy as np
    from mimo_bench.models import ForwardModel

    class Lineal(ForwardModel):
        def fit(self, x, y, x_val, y_val):
            X = np.c_[x, np.ones(len(x))]
            self.W = np.linalg.lstsq(X, y, rcond=None)[0]
            return []                       # historia por época (opcional)

        def predict(self, x):
            return np.c_[x, np.ones(len(x))] @ self.W

y se corre con ``python -m mimo_bench --model mis_modelos.lineal:Lineal ...``.
Si no implementa `infer`, la etapa B se saltea para ese modelo.
"""

from abc import ABC, abstractmethod


class ForwardModel(ABC):
    """Modelo directo ángulos → posición de la mano, opcionalmente invertible por inferencia.

    Args:
        n_joints: dimensión de la entrada (ángulos).
        n_outputs: dimensión de la salida (posición, 3).
        seed: semilla; el modelo debe ser determinista dada la semilla.
        **params: hiperparámetros propios, pasados desde la línea de comandos con
            ``--param <modelo>.<nombre>=<valor>``.
    """

    def __init__(self, n_joints, n_outputs, seed=0, **params):
        self.n_joints = n_joints
        self.n_outputs = n_outputs
        self.seed = seed
        self.params = params

    @abstractmethod
    def fit(self, x, y, x_val, y_val):
        """Etapa A: aprende el mapa x → y. Devuelve la historia de entrenamiento como
        lista de dicts (una fila por época, con las claves que el modelo quiera; si
        incluye `validation_mse`, se grafica la curva de aprendizaje)."""

    @abstractmethod
    def predict(self, x):
        """Etapa A: posiciones predichas (N, n_outputs) para ángulos x (N, n_joints)."""

    def infer(self, y_target, x_init):
        """Etapa B: ángulos (N, n_joints) que, según el modelo, llevan la mano a
        `y_target` (N, n_outputs), partiendo de `x_init` (N, n_joints).

        No debe modificar los pesos aprendidos. Puede devolver valores fuera de
        [-1, 1]; el benchmark los recorta a los límites e informa qué fracción lo
        necesitó.
        """
        raise NotImplementedError

    @property
    def supports_inference(self):
        return type(self).infer is not ForwardModel.infer
