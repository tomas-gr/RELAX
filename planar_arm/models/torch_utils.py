"""Pieces shared by the torch models."""
import copy
import time

import numpy as np
import predictive_coding as pc
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .base import Model


def as_tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def output_energy(output, target):
    """0.5·‖output − target‖², one value per sample."""
    return 0.5 * (output - target).square().sum(-1)


ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid, "gelu": nn.GELU, "silu": nn.SiLU}
OPTIMIZERS = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}  # for the weights


class Net(nn.Module):
    """Angles -> tip: `layers` blocks of Linear -> [PCLayer] -> activation, then a Linear output."""

    def __init__(self, n_joints, hidden, layers, input, activation, pc_layers):
        super().__init__()
        if input not in ("angles", "cos_sin"):
            raise ValueError(f"Unknown input: {input!r}")
        self.input = input
        size = n_joints * (2 if input == "cos_sin" else 1)
        blocks = []
        for _ in range(layers):
            blocks.append(nn.Linear(size, hidden))
            if pc_layers:
                blocks.append(pc.PCLayer(is_keep_energy_per_datapoint=True))
            blocks.append(ACTIVATIONS[activation]())
            size = hidden
        self.layers = nn.Sequential(*blocks, nn.Linear(size, 2))
        self.pcs = [m for m in self.layers if isinstance(m, pc.PCLayer)]

    def forward(self, q):
        if self.input == "cos_sin":
            q = torch.cat([q.cos(), q.sin()], dim=-1)
        return self.layers(q)


def weights(net):
    """The state_dict without the PCLayer latents, which only belong to the last batch."""
    return {k: v.clone() for k, v in net.state_dict().items() if not k.endswith("._x")}


def frozen_copy(net):
    """A copy of the net whose weights get no gradients (latents still can)."""
    for layer in net.pcs:
        layer.clear_energy()  # the stored energies are part of a graph and can't be copied
        layer.clear_energy_per_datapoint()
    return copy.deepcopy(net).requires_grad_(False)


def relax(q0, record, energy, lr_q, latents=(), lr_z=0.0, limits=None):
    """SGD on the angles (and latents) for max(record) steps; energy(q) gives one value per sample.
    lr_z is one rate for all latents or a list with one per latent. With joint limits, every step
    is followed by clamping q to them (projected gradient descent).

    Returns q and the energy at the recorded steps, shapes (len(record), n, n_joints) and (len(record), n).
    """
    q = nn.Parameter(as_tensor(q0).clone())
    low, high = (None, None) if limits is None else as_tensor(limits).T
    rates = lr_z if isinstance(lr_z, (list, tuple)) else [lr_z] * len(latents)
    groups = [{"params": [q], "lr": lr_q}] + [{"params": [x], "lr": rate} for x, rate in zip(latents, rates)]
    optimizer = torch.optim.SGD(groups)
    record, last = set(record), max(record)
    saved_q, saved_energy = [], []
    for step in range(last + 1):
        optimizer.zero_grad()
        e = energy(q)
        if step in record:
            saved_q.append(q.detach().numpy().astype(float))
            saved_energy.append(e.detach().numpy().astype(float))
        if step == last:
            break
        e.sum().backward()
        optimizer.step()
        if limits is not None:
            with torch.no_grad():
                q.clamp_(low, high)
    return np.stack(saved_q), np.stack(saved_energy)


class TorchModel(Model):
    """A Net trained by mini-batches; subclasses define train_batch and reach."""

    def __init__(self, lengths, seed, limits, hidden, layers, input, activation, epochs, batch_size,
                 keep_best, pc_layers):
        super().__init__(lengths, seed, limits)
        torch.manual_seed(seed)
        self.net = Net(self.n_joints, hidden, layers, input, activation, pc_layers)
        self.epochs = epochs
        self.batch_size = batch_size
        self.keep_best = keep_best

    def train_batch(self, q, tip):
        raise NotImplementedError

    def rmse(self, split):
        q, tip = split
        return float(np.sqrt(np.mean(np.sum((self.predict(q) - tip) ** 2, axis=-1))))

    def fit(self, train, val):
        loader = DataLoader(TensorDataset(as_tensor(train[0]), as_tensor(train[1] / self.scale)),
                            batch_size=self.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(self.seed))
        start = time.perf_counter()
        history = [{"epoch": 0, "train_rmse": self.rmse(train), "val_rmse": self.rmse(val),
                    "val_free_energy": float(np.mean(self.free_energy(*val))), "seconds": 0.0}]
        best_rmse, best = history[0]["val_rmse"], weights(self.net)
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            for q, tip in loader:
                self.train_batch(q, tip)
            row = {"epoch": epoch, "train_rmse": self.rmse(train), "val_rmse": self.rmse(val),
                   "val_free_energy": float(np.mean(self.free_energy(*val))),
                   "seconds": time.perf_counter() - start}
            history.append(row)
            if not np.isfinite(row["val_rmse"]):
                break
            if row["val_rmse"] < best_rmse:
                best_rmse, best = row["val_rmse"], weights(self.net)
        if self.keep_best:
            self.net.load_state_dict(best, strict=False)
        return history

    def predict(self, q):
        self.net.eval()
        with torch.no_grad():
            return self.net(as_tensor(q)).numpy().astype(float) * self.scale

    def free_energy(self, q, tip):
        """Output energy of the prediction (subclasses with latents relax them first)."""
        self.net.eval()
        with torch.no_grad():
            return output_energy(self.net(as_tensor(q)), as_tensor(tip / self.scale)).numpy().astype(float)

    def save(self, path):
        torch.save(weights(self.net), path)

    def load(self, path):
        self.net.load_state_dict(torch.load(path), strict=False)
