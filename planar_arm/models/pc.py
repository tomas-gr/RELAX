import predictive_coding as pc
import torch

from .torch_utils import TorchModel, as_tensor, frozen_copy, output_energy, relax


class PCModel(TorchModel):
    """Predictive coding network trained with PCTrainer.

    Training: each batch relaxes the latents for T steps (SGD, lr_x), then updates the weights
    once (Adam, lr_w). Reaching: with the weights frozen and the target clamped at the output,
    the angles (reach_lr_q) and latents (reach_lr_z) descend the total energy.
    """

    def __init__(self, lengths, seed=0, hidden=32, layers=2, input="cos_sin", epochs=60,
                 batch_size=128, keep_best=True, T=10, lr_x=0.05, lr_w=1e-3,
                 reach_lr_q=0.05, reach_lr_z=0.05):
        super().__init__(lengths, seed, hidden, layers, input, epochs, batch_size, keep_best,
                         pc_layers=True)
        self.trainer = pc.PCTrainer(
            self.net, T=T,
            optimizer_x_fn=torch.optim.SGD, optimizer_x_kwargs={"lr": lr_x},
            optimizer_p_fn=torch.optim.Adam, optimizer_p_kwargs={"lr": lr_w},
            update_p_at="last", plot_progress_at=[],
        )
        self.reach_lr_q = reach_lr_q
        self.reach_lr_z = reach_lr_z

    def train_batch(self, q, tip):
        self.trainer.train_on_batch(inputs=q, loss_fn=output_energy, loss_fn_kwargs={"target": tip})

    def reach(self, targets, q0, record):
        net = frozen_copy(self.net).train()
        target = as_tensor(targets / self.scale)
        for layer in net.pcs:
            layer.set_is_sample_x(True)
        net(as_tensor(q0))  # latents start at their predictions for q0

        def energy(q):
            output = net(q)
            return sum(layer.energy() for layer in net.pcs) + output_energy(output, target)

        return relax(q0, record, energy, self.reach_lr_q, [l.get_x() for l in net.pcs], self.reach_lr_z)
