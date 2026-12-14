"""Piezas compartidas por los modelos en PyTorch."""

import numpy as np
import torch
from torch import nn


def mlp(n_in, n_out, hidden, layers, between=None):
    """Perceptrón con `layers` capas ocultas tanh. `between` (p. ej. `pc.PCLayer`) se
    inserta después de cada capa lineal oculta, como en `planar_arm.pc01.ForwardPC`."""
    modules, width = [], n_in
    for _ in range(layers):
        modules.append(nn.Linear(width, hidden))
        if between is not None:
            modules.append(between())
        modules.append(nn.Tanh())
        width = hidden
    modules.append(nn.Linear(width, n_out))
    return nn.Sequential(*modules)


def tensor(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def output_energy(output, target):
    """1/2 ||salida - objetivo||², sumado sobre el lote (igual que PC-01)."""
    return 0.5 * (output - target).square().sum()


def to_unbounded(x):
    """Ángulos normalizados en [-1, 1] → variable libre u, con x = tanh(u).

    La inferencia optimiza u en lugar de x: así los ángulos quedan siempre dentro de
    los límites articulares (donde el modelo fue entrenado) sin penalizaciones ni
    recortes posteriores."""
    return torch.atanh(tensor(x).clamp(-0.999, 0.999))


def optimize_inputs(forward, y_target, x_init, steps, lr):
    """Inversión por gradiente: ajusta las entradas de una red fija (en eval) para que
    su salida alcance el objetivo. Es la referencia 'input' de PC-02."""
    y = tensor(y_target)
    u = nn.Parameter(to_unbounded(x_init))
    optimizer = torch.optim.Adam([u], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        output_energy(forward(torch.tanh(u)), y).backward()
        optimizer.step()
    return torch.tanh(u).detach().numpy().astype(float)


def mse(model_predict, x, y):
    return float(np.mean((model_predict(x) - y) ** 2))
