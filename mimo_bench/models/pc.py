"""Red de codificación predictiva (biblioteca Bogacz) como modelo directo de MIMo.

Es la generalización de `planar_arm.pc01.ForwardPC` (2 → 2) a J ángulos → 3 coordenadas,
y la etapa B sigue `planar_arm.pc02.inference.infer(method='pc')`.
"""

import numpy as np
import predictive_coding as pc
import torch
from torch.utils.data import DataLoader, TensorDataset

from .base import ForwardModel
from .torch_common import mlp, mse, optimize_inputs, output_energy, tensor, to_unbounded


class PCForward(ForwardModel):
    """Perceptrón con una `PCLayer` tras cada capa oculta, entrenado con `PCTrainer`.

    Entrenamiento (por lote): con la entrada fija y la salida anclada al objetivo,
    los estados latentes se relajan `T-1` pasos (SGD, `lr_x`) y en el último paso se
    actualizan los pesos (Adam, `lr_p`) con los errores de predicción locales.

    Inferencia (etapa B), `infer_method`:
    - 'pc': pesos fijos; se relajan a la vez latentes y ENTRADAS (los ángulos) para
      minimizar la energía total con la salida anclada al objetivo.
    - 'input': red en modo eval (pasada directa) y gradiente sobre las entradas, igual
      que la línea de base backprop (Adam, `input_infer_*`). Sirve de ablación: ¿aporta
      algo la relajación?

    En ambos casos los ángulos se parametrizan como tanh(u) (ver `to_unbounded`), así
    que nunca salen de los límites articulares.
    """

    # Valores elegidos con un barrido corto (docs/mimo_bench.md, "Ajuste de hiperparámetros"):
    # lr_x = 0.1 (el de PC-01) entrena inestable aquí; lr_x → 0 aproxima backprop.
    # La relajación de entradas converge lento: con menos de ~10 000 pasos no llega, y
    # con tasas de estados > 0.1 oscila. infer_steps = 30 000 tarda ~50 s / 200 objetivos.
    defaults = dict(hidden=64, layers=2, epochs=40, batch_size=64, T=20, lr_x=0.02, lr_p=3e-3,
                    infer_method="pc", infer_steps=30000, infer_lr=0.1, infer_lr_states=0.1,
                    input_infer_steps=500, input_infer_lr=0.05)

    def __init__(self, n_joints, n_outputs, seed=0, **params):
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ValueError(f"Parámetros desconocidos: {sorted(unknown)}")
        super().__init__(n_joints, n_outputs, seed, **{**self.defaults, **params})
        p = self.params
        if p["T"] < 3:
            raise ValueError("T debe ser >= 3")
        if p["infer_method"] not in ("pc", "input"):
            raise ValueError("infer_method debe ser 'pc' o 'input'")
        torch.manual_seed(seed)
        self.net = mlp(n_joints, n_outputs, p["hidden"], p["layers"], between=pc.PCLayer)

    def _weights(self):
        # Solo pesos y sesgos: los `_x` son estados latentes por lote, no parámetros.
        return {k: v.detach().clone() for k, v in self.net.state_dict().items()
                if not k.endswith("._x")}

    def fit(self, x, y, x_val, y_val):
        p = self.params
        trainer = pc.PCTrainer(
            self.net, T=p["T"],
            optimizer_x_fn=torch.optim.SGD, optimizer_x_kwargs={"lr": p["lr_x"]},
            update_x_at=list(range(p["T"] - 1)),
            optimizer_p_fn=torch.optim.Adam, optimizer_p_kwargs={"lr": p["lr_p"]},
            update_p_at="last", update_p_at_early_stop=False, plot_progress_at=[])
        loader = DataLoader(TensorDataset(tensor(x), tensor(y)), batch_size=p["batch_size"],
                            shuffle=True, generator=torch.Generator().manual_seed(self.seed))
        history, best = [], (np.inf, None)
        for epoch in range(1, p["epochs"] + 1):
            self.net.train()
            energy = 0.0
            for xb, yb in loader:
                result = trainer.train_on_batch(inputs=xb, loss_fn=output_energy,
                                                loss_fn_kwargs={"target": yb},
                                                is_optimize_inputs=False)
                energy += result["overall"][-1]
            row = {"epoch": epoch, "pc_energy_per_sample": energy / len(x),
                   "train_mse": mse(self.predict, x, y),
                   "validation_mse": mse(self.predict, x_val, y_val)}
            if not np.isfinite(list(row.values())).all():
                raise RuntimeError("Entrenamiento PC divergente; revisar lr_x / lr_p")
            history.append(row)
            if row["validation_mse"] < best[0]:
                best = (row["validation_mse"], self._weights())
        self.net.load_state_dict(best[1], strict=False)
        return history

    def predict(self, x):
        # En eval las PCLayer dejan pasar la predicción: es una pasada directa.
        self.net.eval()
        with torch.no_grad():
            return self.net(tensor(x)).numpy().astype(float)

    def infer(self, y_target, x_init):
        p = self.params
        # Copia limpia (red nueva + pesos): no toca el modelo entrenado, y evita copiar
        # los tensores de energía que las PCLayer guardan del último lote.
        local = mlp(self.n_joints, self.n_outputs, p["hidden"], p["layers"], between=pc.PCLayer)
        local.load_state_dict(self._weights(), strict=False)
        for param in local.parameters():
            param.requires_grad_(False)
        if p["infer_method"] == "input":
            local.eval()
            return optimize_inputs(local, y_target, x_init, p["input_infer_steps"],
                                   p["input_infer_lr"])
        local.train()
        # La entrada del trainer es u; la red ve tanh(u) = ángulos dentro de los límites.
        bounded = torch.nn.Sequential(torch.nn.Tanh(), local)
        trainer = pc.PCTrainer(bounded, T=p["infer_steps"], update_x_at="all", update_p_at="never",
                               update_p_at_early_stop=False, optimizer_x_fn=torch.optim.SGD,
                               optimizer_x_kwargs={"lr": p["infer_lr_states"]},
                               plot_progress_at=[])

        def after_backward(t):
            # Entradas y latentes comparten el optimizador; se reescala el gradiente
            # de las entradas para darles su propia tasa (como en PC-02).
            trainer.inputs.grad.mul_(p["infer_lr"] / p["infer_lr_states"])

        trainer.train_on_batch(to_unbounded(x_init), output_energy, {"target": tensor(y_target)},
                               is_optimize_inputs=True, callback_after_backward=after_backward)
        return torch.tanh(trainer.inputs).detach().numpy().astype(float)
