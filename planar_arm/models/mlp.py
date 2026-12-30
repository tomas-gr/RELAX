import torch

from .torch_utils import OPTIMIZERS, TorchModel, as_tensor, frozen_copy, output_energy, relax


class MLPModel(TorchModel):
    """Feed-forward network trained by backprop (`optimizer`, lr).

    Reaching: gradient descent on the angles through the frozen network (reach_lr_q).
    """

    def __init__(self, lengths, seed=0, limits=None, hidden=32, layers=2, input="cos_sin", activation="tanh",
                 epochs=60, batch_size=128, keep_best=True, lr=1e-3, optimizer="adam", reach_lr_q=0.2):
        super().__init__(lengths, seed, limits, hidden, layers, input, activation, epochs, batch_size,
                         keep_best, pc_layers=False)
        self.optimizer = OPTIMIZERS[optimizer](self.net.parameters(), lr=lr)
        self.reach_lr_q = reach_lr_q

    def train_batch(self, q, tip):
        self.optimizer.zero_grad()
        output_energy(self.net(q), tip).sum().backward()
        self.optimizer.step()

    def reach(self, targets, q0, record):
        net = frozen_copy(self.net).eval()
        target = as_tensor(targets / self.scale)
        return relax(q0, record, lambda q: output_energy(net(q), target), self.reach_lr_q,
                     limits=self.limits)
