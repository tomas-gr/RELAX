import torch

from .torch_utils import TorchModel, as_tensor, frozen_copy, output_energy, relax


class MLPModel(TorchModel):
    """Feed-forward network trained by backprop (Adam, lr).

    Reaching: gradient descent on the angles through the frozen network (reach_lr_q).
    """

    def __init__(self, lengths, seed=0, hidden=32, layers=2, input="cos_sin", epochs=60,
                 batch_size=128, keep_best=True, lr=1e-3, reach_lr_q=0.05):
        super().__init__(lengths, seed, hidden, layers, input, epochs, batch_size, keep_best,
                         pc_layers=False)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.reach_lr_q = reach_lr_q

    def train_batch(self, q, tip):
        self.optimizer.zero_grad()
        output_energy(self.net(q), tip).backward()
        self.optimizer.step()

    def reach(self, targets, q0, record):
        net = frozen_copy(self.net).eval()
        target = as_tensor(targets / self.scale)
        return relax(q0, record, lambda q: output_energy(net(q), target), self.reach_lr_q)
