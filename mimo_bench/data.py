"""Dataset de la etapa A: pares (ángulos del brazo, posición de la mano) generados en MIMo."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Split:
    """Ángulos en radianes (N, J) y posiciones en metros (N, 3)."""

    angles: np.ndarray
    positions: np.ndarray

    def __len__(self):
        return len(self.angles)


@dataclass
class Dataset:
    train: Split
    validation: Split
    test: Split
    position_mean: np.ndarray
    position_std: np.ndarray

    # Los modelos ven datos normalizados: ángulos en [-1, 1] (límites articulares) y
    # posiciones estandarizadas con media y desvío del conjunto de entrenamiento.
    def normalize_positions(self, positions):
        return (np.asarray(positions) - self.position_mean) / self.position_std

    def denormalize_positions(self, unit):
        return np.asarray(unit) * self.position_std + self.position_mean


SAMPLINGS = ("uniform_free", "uniform", "babbling")


def generate_dataset(arm, sizes, seed, sampling="uniform_free", hold_steps=10):
    """Genera train/validation/test con `sizes = (n_train, n_val, n_test)`.

    Las posturas se muestrean una vez, se mezclan y se reparten, así los tres conjuntos
    vienen de la misma distribución. Las posiciones salen de la cinemática exacta.

    Muestreos:
    - 'uniform_free' (por defecto): uniforme sobre las posturas sin colisión.
    - 'uniform': uniforme en todo el cubo articular (incluye posturas imposibles).
    - 'babbling': torques aleatorios con física. Sesgado: ~25-40 % de las muestras
      quedan contra un límite articular y la cobertura cambia mucho entre semillas.
    """
    if sampling not in SAMPLINGS:
        raise ValueError(f"sampling debe ser uno de {SAMPLINGS}")
    rng = np.random.default_rng(seed)
    total = sum(sizes)
    if sampling == "babbling":
        angles = arm.sample_babbling(total, rng, hold_steps)
    else:
        angles = arm.sample_uniform(total, rng, collision_free=sampling == "uniform_free")
    angles = angles[rng.permutation(total)]
    positions = arm.forward(angles)
    cuts = np.cumsum(sizes)[:-1]
    splits = [Split(a, p) for a, p in zip(np.split(angles, cuts), np.split(positions, cuts))]
    mean = splits[0].positions.mean(axis=0)
    std = splits[0].positions.std(axis=0)
    return Dataset(*splits, position_mean=mean, position_std=std)


def save_dataset(path, data, joints):
    np.savez_compressed(
        path, joints=np.array(joints),
        **{f"{name}_{field}": getattr(getattr(data, name), field)
           for name in ("train", "validation", "test") for field in ("angles", "positions")},
        position_mean=data.position_mean, position_std=data.position_std)
