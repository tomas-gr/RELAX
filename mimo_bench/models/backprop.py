"""Línea de base: la misma arquitectura que el modelo PC, entrenada con backprop."""

import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .base import ForwardModel
from .torch_common import mlp, mse, optimize_inputs, output_energy, tensor


class BackpropForward(ForwardModel):
    """Perceptrón tanh entrenado con Adam; etapa B por optimización de entradas."""

    # lr igual a lr_p del modelo PC: misma arquitectura y misma tasa de pesos.
    defaults = dict(hidden=64, layers=2, epochs=40, batch_size=64, lr=3e-3,
                    infer_steps=500, infer_lr=0.05)

    def __init__(self, n_joints, n_outputs, seed=0, **params):
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ValueError(f"Parámetros desconocidos: {sorted(unknown)}")
        super().__init__(n_joints, n_outputs, seed, **{**self.defaults, **params})
        torch.manual_seed(seed)
        p = self.params
        self.net = mlp(n_joints, n_outputs, p["hidden"], p["layers"])

    def fit(self, x, y, x_val, y_val):
        p = self.params
        optimizer = torch.optim.Adam(self.net.parameters(), lr=p["lr"])
        loader = DataLoader(TensorDataset(tensor(x), tensor(y)), batch_size=p["batch_size"],
                            shuffle=True, generator=torch.Generator().manual_seed(self.seed))
        history, best = [], (np.inf, None)
        for epoch in range(1, p["epochs"] + 1):
            self.net.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                output_energy(self.net(xb), yb).backward()
                optimizer.step()
            row = {"epoch": epoch, "train_mse": mse(self.predict, x, y),
                   "validation_mse": mse(self.predict, x_val, y_val)}
            history.append(row)
            if row["validation_mse"] < best[0]:
                best = (row["validation_mse"], copy.deepcopy(self.net.state_dict()))
        self.net.load_state_dict(best[1])  # mejor época según validación
        return history

    def predict(self, x):
        self.net.eval()
        with torch.no_grad():
            return self.net(tensor(x)).numpy().astype(float)

    def infer(self, y_target, x_init):
        self.net.eval()
        for param in self.net.parameters():
            param.requires_grad_(False)
        try:
            return optimize_inputs(self.net, y_target, x_init, self.params["infer_steps"],
                                   self.params["infer_lr"])
        finally:
            for param in self.net.parameters():
                param.requires_grad_(True)
