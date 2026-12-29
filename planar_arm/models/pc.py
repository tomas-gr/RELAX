import predictive_coding as pc
import torch
from torch import nn

from .torch_utils import OPTIMIZERS, TorchModel, as_tensor, frozen_copy, output_energy, relax


def batch_energy(output, target):
    return output_energy(output, target).sum()


class PCModel(TorchModel):
    """Predictive coding network trained with PCTrainer.

    Training: each batch relaxes the latents for T steps (SGD, lr_x), then updates the weights
    once (`optimizer`, lr_w). Reaching: with the weights frozen and the target clamped at the output,
    the angles (reach_lr_q) and latents (reach_lr_z) descend the total energy.

    With reach_normalize, each reach step is divided by the curvature of the energy along that
    variable: ‖W₁‖² for q and 1 + ‖W_{l+1}‖² for latent l (spectral norms). Gradient descent is
    stable for steps below 2 / curvature, so reach_lr_q and reach_lr_z then mean the same for any
    width, stable below 2; without it, wider nets (larger ‖W‖) need smaller fixed steps.
    """

    def __init__(self, lengths, seed=0, limits=None, hidden=32, layers=2, input="cos_sin", activation="tanh",
                 epochs=60, batch_size=128, keep_best=True, T=10, lr_x=0.05, lr_w=1e-3,
                 optimizer="adam", reach_lr_q=0.2, reach_lr_z=0.05, reach_normalize=False):
        super().__init__(lengths, seed, limits, hidden, layers, input, activation, epochs, batch_size,
                         keep_best, pc_layers=True)
        self.trainer = pc.PCTrainer(
            self.net, T=T,
            optimizer_x_fn=torch.optim.SGD, optimizer_x_kwargs={"lr": lr_x},
            optimizer_p_fn=OPTIMIZERS[optimizer], optimizer_p_kwargs={"lr": lr_w},
            update_p_at="last", plot_progress_at=[],
        )
        self.T, self.lr_x = T, lr_x
        self.reach_lr_q = reach_lr_q
        self.reach_lr_z = reach_lr_z
        self.reach_normalize = reach_normalize

    def train_batch(self, q, tip):
        self.trainer.train_on_batch(inputs=q, loss_fn=batch_energy, loss_fn_kwargs={"target": tip})

    def clamped(self, q, tips):
        """Energy per sample of a frozen copy with `tips` clamped at the output, and its latents,
        which start at their predictions for q."""
        net = frozen_copy(self.net).train()
        target = as_tensor(tips / self.scale)
        for layer in net.pcs:
            layer.set_is_sample_x(True)
        net(as_tensor(q))

        def energy(q):
            output = net(q)
            return sum(layer.energy_per_datapoint()[:, 0] for layer in net.pcs) + output_energy(output, target)

        return energy, [layer.get_x() for layer in net.pcs]

    def free_energy(self, q, tip):
        """Energy after relaxing the latents for T steps (lr_x) with q and tip clamped, as in training."""
        energy, latents = self.clamped(q, tip)
        return relax(q, [self.T], energy, 0.0, latents, self.lr_x)[1][-1]

    def reach_rates(self):
        """Steps for q and for each latent (see reach_normalize)."""
        if not self.reach_normalize:
            return self.reach_lr_q, self.reach_lr_z
        norms = [torch.linalg.matrix_norm(m.weight, 2).item() ** 2 for m in self.net.layers
                 if isinstance(m, nn.Linear)]
        return self.reach_lr_q / norms[0], [self.reach_lr_z / (1 + n) for n in norms[1:]]

    def reach(self, targets, q0, record):
        energy, latents = self.clamped(q0, targets)
        lr_q, lr_z = self.reach_rates()
        return relax(q0, record, energy, lr_q, latents, lr_z, self.limits)
