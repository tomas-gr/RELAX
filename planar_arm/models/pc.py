import predictive_coding as pc
import torch

from .torch_utils import OPTIMIZERS, TorchModel, as_tensor, frozen_copy, output_energy, relax


def batch_energy(output, target):
    return output_energy(output, target).sum()


class PCModel(TorchModel):
    """Predictive coding network trained with PCTrainer.

    Training: each batch relaxes the latents for T steps (SGD, lr_x), then updates the weights
    once (`optimizer`, lr_w). Reaching: with the weights frozen and the target clamped at the output,
    the angles (reach_lr_q) and latents (reach_lr_z) descend the total energy.
    """

    def __init__(self, lengths, seed=0, limits=None, hidden=32, layers=2, input="cos_sin", activation="tanh",
                 epochs=60, batch_size=128, keep_best=True, T=10, lr_x=0.05, lr_w=1e-3,
                 optimizer="adam", reach_lr_q=0.2, reach_lr_z=0.05):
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

    def reach(self, targets, q0, record):
        energy, latents = self.clamped(q0, targets)
        return relax(q0, record, energy, self.reach_lr_q, latents, self.reach_lr_z, self.limits)
