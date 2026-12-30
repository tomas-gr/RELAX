"""Figuras que explican nuestra red de codificación predictiva (PC) frente a un MLP.

Usa una red diminuta 2 -> 3 -> 3 -> 2 con las mismas ecuaciones que planar_arm/models
(Linear -> PCLayer -> tanh, dos veces, y Linear de salida; PCTrainer con update_p_at="last").
Genera docs/figures/pc_vs_mlp.gif, pc_vs_mlp.png y pc_reach.gif:

    python scripts/make_pc_diagram.py
"""
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
SIZES = (2, 3, 3, 2)
LENGTHS = (0.5, 0.5)  # brazo de 2 x 50 cm, normalizado por su alcance como en los modelos
T, LR_X = 10, 0.05  # PCModel: pasos de inferencia y lr de los latentes
LR_Q, LR_Z = 0.2, 0.05  # PCModel.reach
Q_LO, Q_HI = np.array([0.0, 0.3]), np.array([np.pi / 2, 2.6])  # ángulos de entrenamiento

BLUE, ORANGE, VERMILION, GREEN, GREY = "#0072B2", "#E69F00", "#D55E00", "#009E73", "#a8a8a8"
CMAP = LinearSegmentedColormap.from_list("valor", [BLUE, "white", ORANGE])
VMAX = 1.5
plt.rcParams.update({"font.size": 15, "mathtext.fontset": "dejavusans"})


# ---------------------------------------------------------------- red (numpy)
# xs = [q, x1, x2, x3]: entrada, latentes de las dos capas ocultas y, en x3, lo que se fija en la
# salida (el objetivo y*). Así ε_l = x_l - μ_l en todas las capas; en la salida queda y* - ŷ,
# que tiene el mismo |ε| y la misma energía que ŷ - y*.

def init(seed):
    rng = np.random.default_rng(seed)
    return [[rng.uniform(-k, k, (n, m)), rng.uniform(-k, k, n)]  # como nn.Linear
            for m, n in zip(SIZES[:-1], SIZES[1:]) for k in [1 / np.sqrt(m)]]


def act(x, l):
    return x if l == 0 else np.tanh(x)  # la entrada no pasa por tanh


def mu(Ws, xs, l):
    return act(xs[l], l) @ Ws[l][0].T + Ws[l][1]


def forward(Ws, q):
    xs = [q]
    for l in range(3):
        xs.append(mu(Ws, xs, l))
    return xs


def errors(Ws, xs):
    return [xs[l + 1] - mu(Ws, xs, l) for l in range(3)]


def energy(eps):
    return sum(0.5 * np.sum(e ** 2) for e in eps)


def grads(Ws, xs, eps):
    """∂E/∂q, ∂E/∂x1, ∂E/∂x2 y ∂E/∂W: cada uno usa sólo errores y actividades vecinas."""
    dx = [-eps[0] @ Ws[0][0]]
    dx += [eps[l - 1] - (1 - np.tanh(xs[l]) ** 2) * (eps[l] @ Ws[l][0]) for l in (1, 2)]
    dW = [[-eps[l].T @ act(xs[l], l), -eps[l].sum(0)] for l in range(3)]
    return dx, dW


def backprop(Ws, xs):
    """MLP: δ_l = ∂L/∂z_l por la regla de la cadena, desde la salida hacia atrás, y ∂L/∂W."""
    d = [mu(Ws, xs, 2) - xs[3]]
    for l in (2, 1):
        d.insert(0, (1 - np.tanh(xs[l]) ** 2) * (d[0] @ Ws[l][0]))
    return d, [d[l].T @ act(xs[l], l) for l in range(3)]


def relax(Ws, q, target, steps, lr_q=0.0, lr_x=LR_X):
    """SGD sobre E con W fijo: latentes (y q si lr_q > 0). Devuelve (xs, ε, ∂E/∂W) de cada paso."""
    xs = forward(Ws, q)
    xs[3] = target  # los latentes arrancan en su predicción; sólo ε_sal ≠ 0
    states = []
    for _ in range(steps + 1):
        eps = errors(Ws, xs)
        dx, dW = grads(Ws, xs, eps)
        states.append(([x.copy() for x in xs], eps, dW))
        xs = [xs[0] - lr_q * dx[0], xs[1] - lr_x * dx[1], xs[2] - lr_x * dx[2], xs[3]]
    return states


def fit(Ws, steps=8000, batch=128, lr=0.01, seed=0):
    """Entrena la red diminuta con PC (T pasos de inferencia + Adam en W) sobre el brazo."""
    rng = np.random.default_rng(seed)
    params = [p for layer in Ws for p in layer]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    for i in range(1, steps + 1):
        q = rng.uniform(Q_LO, Q_HI, (batch, 2))
        dW = relax(Ws, q, tip(q), T - 1)[-1][2]  # PCTrainer: el paso de W va en la última iteración
        for p, g, mi, vi in zip(params, [g for layer in dW for g in layer], m, v):
            mi[:] = 0.9 * mi + 0.1 * g
            vi[:] = 0.999 * vi + 0.001 * g * g
            p -= lr * mi / (1 - 0.9 ** i) / (np.sqrt(vi / (1 - 0.999 ** i)) + 1e-8)
    return Ws


def tip(q):
    a, b = q[..., 0], q[..., 0] + q[..., 1]
    return np.stack([LENGTHS[0] * np.cos(a) + LENGTHS[1] * np.cos(b),
                     LENGTHS[0] * np.sin(a) + LENGTHS[1] * np.sin(b)], -1)


def mlp_reach(Ws, q0, target, steps):
    """MLP: el error de salida se retropropaga directo hasta q."""
    qs = [q0]
    for _ in range(steps):
        xs = forward(Ws, qs[-1])
        xs[3] = target
        qs.append(qs[-1] - LR_Q * backprop(Ws, xs)[0][0] @ Ws[0][0])
    return qs


# ---------------------------------------------------------------- dibujo de la red
COL_X, TARGET_X, ERR_OUT_X, DY, R, S = (0.0, 1.8, 3.6, 5.4), 7.0, 6.2, 1.5, 0.38, 0.4


def pos(l, i):
    return COL_X[l] if l < 4 else TARGET_X, (SIZES[min(l, 3)] - 1) / 2 * DY - i * DY


def edge(ax, a, b, **kw):
    (x0, y0), (x1, y1) = a, b
    u = np.array([x1 - x0, y1 - y0]) / np.hypot(x1 - x0, y1 - y0) * (R + 0.02)
    ax.plot([x0 + u[0], x1 - u[0]], [y0 + u[1], y1 - u[1]], solid_capstyle="round", **kw)


def err_unit(ax, x, y, e, scale, numbers, outline, below=False):
    if outline:  # la neurona de error existe aunque valga 0
        ax.add_patch(Rectangle((x - S / 2, y - S / 2), S, S, fc="white", ec=VERMILION, lw=1.3, zorder=3))
    if e is None:
        return
    side = S * min(1.0, np.sqrt(abs(e) / scale))
    ax.add_patch(Rectangle((x - side / 2, y - side / 2), side, side, fc=VERMILION, ec="none", zorder=4))
    if numbers:
        kw = dict(ha="center", va="top") if below else dict(ha="left", va="center")
        ax.text(x if below else x + S / 2 + 0.06, y - S / 2 - 0.05 if below else y, f"{abs(e):.2g}",
                fontsize=11, color=VERMILION, zorder=5, bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.9),
                **kw)


def draw_net(ax, s, numbers=True):
    """s: W, vals (5 arrays o None: q, capa 1, capa 2, ŷ, y*), errs (3 arrays o None), labels y,
    opcionales, changed (máscaras), flow (matrices por las que viaja δ), dW, clamped, err_units."""
    ax.set_xlim(-0.75, 7.6)
    ax.set_ylim(-2.95, 2.45)
    ax.set_aspect("equal")
    ax.axis("off")
    wmax = max(np.abs(W).max() for W, _ in s["W"])
    dW = s.get("dW")
    for l, (W, _) in enumerate(s["W"]):
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                a, b = pos(l, j), pos(l + 1, i)
                edge(ax, a, b, color=GREY, lw=0.8 + 3 * abs(W[i, j]) / wmax, zorder=1)
                if dW is not None:
                    edge(ax, a, b, color=GREEN, lw=1 + 9 * np.sqrt(abs(dW[l][i, j]) / s["dW_scale"]), zorder=2)
                if l in s.get("flow", ()):
                    edge(ax, a, b, color=VERMILION, lw=2.2, ls=(0, (3, 2)), zorder=2)
    for i in range(2):  # ŷ ··· ε_sal ··· y*
        y = pos(3, i)[1]
        ax.plot([COL_X[3] + R, TARGET_X - R], [y, y], color=GREY, lw=1.2, ls=":", zorder=1)
    changed = s.get("changed") or [None] * 5
    for l in range(5):
        v = s["vals"][l]
        for i in range(SIZES[min(l, 3)]):
            x, y = pos(l, i)
            fc = "white" if v is None else CMAP(0.5 + 0.5 * np.clip(v[0, i] / VMAX, -1, 1))
            ax.add_patch(Circle((x, y), R, fc=fc, ec=GREY if v is None else "black",
                                lw=3.5 if l in s.get("clamped", ()) else 1.2, zorder=3))
            if v is not None and numbers:
                ax.text(x, y, f"{v[0, i]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=12,
                        color="white" if v[0, i] < -0.75 * VMAX else "black", zorder=5)
            if changed[l] is not None and changed[l][i]:
                ax.add_patch(Circle((x, y), R + 0.11, fc="none", ec=GREEN, lw=4, zorder=4))
    errs, outline = s.get("errs"), s.get("err_units", False)
    for l in range(3):
        for i in range(SIZES[l + 1]):
            e = None if errs is None or errs[l] is None else errs[l][0, i]
            if l < 2:
                x, y = pos(l + 1, i)
                err_unit(ax, x, y + R + 0.28, e, s["err_scale"], numbers, outline)
            else:
                err_unit(ax, ERR_OUT_X, pos(3, i)[1], e, s["err_scale"], numbers, outline, below=True)
    for l, text in enumerate(s["labels"]):
        ax.text(COL_X[l] if l < 4 else TARGET_X, -2.45, text, ha="center", va="top", fontsize=14,
                linespacing=1.15)


def legend(fig, y, reach=False):
    items = [("circle", "neurona de valor\n(color = valor)"),
             ("square", "neurona de error ε\n(área ∝ |ε|)" if reach else
              "neurona de error ε (PC)\no δ (MLP); área ∝ |·|"),
             ("line", "peso W\n(grosor ∝ |W|)"), ("ring", "cambia en\neste paso")]
    if not reach:
        items.append(("gline", "−∂/∂W\n(grosor ∝ |·|)"))
    ax = fig.add_axes([0.0, y, 1.0, 0.075])
    ax.set_xlim(0, 100)
    ax.set_ylim(-1, 1)
    ax.axis("off")
    x = 2
    for kind, text in items:
        if kind == "circle":
            for k in range(3):
                ax.scatter(x + k * 1.6, 0.2, s=170, color=CMAP(k / 2), ec="black", lw=1, zorder=3)
                ax.text(x + k * 1.6, -0.35, "−0+"[k], fontsize=11, ha="center", va="top")
            dx = 5.2
        elif kind == "square":
            ax.scatter(x, 0, s=260, marker="s", fc="white", ec=VERMILION, lw=1.3)
            ax.scatter(x, 0, s=70, marker="s", color=VERMILION)
            ax.scatter(x + 1.7, 0, s=170, marker="s", color=VERMILION)
            dx = 3.4
        elif kind in ("line", "gline"):
            ax.plot([x - 0.5, x + 3], [0, 0], color=GREY if kind == "line" else GREEN, lw=4)
            dx = 4.2
        else:
            ax.scatter(x + 0.5, 0, s=300, fc="none", ec=GREEN, lw=3)
            dx = 2.2
        ax.text(x + dx, 0, text, va="center", fontsize=13, linespacing=1.1)
        x += dx + 0.62 * max(len(line) for line in text.split("\n")) + (4 if not reach else 9)


def render(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="white")
    plt.close(fig)
    return Image.open(buf).convert("RGB")


def save_gif(frames, durations, path):
    montage = Image.new("RGB", (frames[0].width, frames[0].height * len(frames)))
    for i, f in enumerate(frames):
        montage.paste(f, (0, i * f.height))
    palette = montage.quantize(colors=256, method=Image.Quantize.FASTOCTREE)  # una paleta para todos
    imgs = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=[int(d * 1000) for d in durations],
                 loop=0, optimize=True)
    print(f"{path}  {len(frames)} cuadros, {sum(durations):.1f} s, {path.stat().st_size / 1e6:.2f} MB")


def moved(a, b):
    return np.abs(a - b)[0] > 1e-4


# ---------------------------------------------------------------- pc_vs_mlp
def training_frames(Ws, q, target):
    """Lista de (título, red MLP, texto MLP, red PC, texto PC, contador PC, duración)."""
    xs_f = forward(Ws, q)
    xs_f[3] = target
    delta, gW_mlp = backprop(Ws, xs_f)
    states = relax(Ws, q, target, T - 1)  # t = 0..T-1; en t = T-1 PCTrainer también da el paso de W
    gW_pc = [g for g, _ in states[-1][2]]
    lab_m = ["$q$\n(entrada)", "$z_1$", "$z_2$", "$\\hat y$", "$y^*$\n(objetivo)"]
    lab_p = ["$q$\n(fija)", "$x_1$\nlatente", "$x_2$\nlatente", "$\\hat y$", "$y^*$\n(fijo)"]
    base = dict(W=Ws, err_scale=np.abs(delta[2]).max(),
                dW_scale=max(np.abs(g).max() for g in gW_mlp + gW_pc))
    mlp = lambda vals, **kw: dict(base, vals=vals, labels=lab_m, clamped=(0, 4), **kw)
    pc = lambda vals, **kw: dict(base, vals=vals, labels=lab_p, clamped=(0, 4), err_units=True, **kw)
    full = [xs_f[0], xs_f[1], xs_f[2], mu(Ws, xs_f, 2), target]
    F = []
    for k in range(1, 5):
        vals = full[:k] + [None] * (4 - k) + [target]
        ch = [None] * 5
        if k > 1:
            ch[k - 1] = np.ones(SIZES[k - 1], bool)
        F.append(("1 · Pasada hacia adelante (idéntica en las dos redes)",
                  mlp(vals, changed=ch), "Cada capa calcula $z_l = W_l\\,\\tanh(z_{l-1}) + b_l$.\n"
                  "Son valores de paso: no se guardan como estado.",
                  pc(vals, changed=ch, errs=states[0][1][:2] + [None] if k == 4 else None),
                  "Los latentes $x_l$ arrancan en su predicción\n$\\mu_l = W_l\\,\\tanh(x_{l-1}) + b_l$, "
                  "así que todos los\nerrores internos $\\varepsilon_l = x_l - \\mu_l$ valen 0.", "",
                  1.0 if k < 4 else 2.0))
    e0 = states[0][1]
    F.append(("2 · Error en la salida (q y y* fijos)",
              mlp(full, errs=[None, None, delta[2]]),
              "$L = \\frac{1}{2}\\|\\hat y - y^*\\|^2$: el error existe sólo en la salida.",
              pc(full, errs=e0),
              "$\\varepsilon_{sal} = \\hat y - y^*$ es el único error ≠ 0.\n"
              f"Energía $E = \\frac{{1}}{{2}}\\sum\\|\\varepsilon_l\\|^2 = {energy(e0):.3f}$", "t = 0", 2.5))
    for t in range(1, T):
        k = min(t, 3)
        xs, eps, _ = states[t]
        pc_text = {1: "Paso t = 1: sólo se mueve $x_2$, que siente $\\varepsilon_{sal}$.\n"
                      "Ahora $\\varepsilon_2 \\neq 0$; $\\varepsilon_1$ sigue en 0.",
                   2: "Paso t = 2: se mueve $x_1$, que siente $\\varepsilon_2$,\n"
                      "y aparece $\\varepsilon_1$: el error baja una capa por paso."}.get(
            t, "Inferencia: los estados $x$ bajan $E$ con $W$ fijos,\n"
               "$x_l \\leftarrow x_l - \\eta_x(\\varepsilon_l - \\tanh'(x_l)\\odot W_{l+1}^\\top\\varepsilon_{l+1})$\n"
               f"$E = {energy(eps):.3f}$")
        F.append(("3 · ¿Cómo llega el error a las capas ocultas?",
                  mlp(full, errs=[None] * (3 - k) + delta[3 - k:], flow={3 - k} if t <= 2 else set()),
                  "Retropropagación: un solo barrido hacia atrás\n"
                  "$\\delta_2 = \\tanh'(z_2) \\odot W_3^\\top \\delta_{sal}$,  "
                  "$\\delta_1 = \\tanh'(z_1) \\odot W_2^\\top \\delta_2$.\nLos valores $z$ no cambian.",
                  pc([xs[0], xs[1], xs[2], mu(Ws, xs, 2), target], errs=eps,
                     changed=[None, moved(xs[1], states[t - 1][0][1]), moved(xs[2], states[t - 1][0][2]),
                              None, None]),
                  pc_text, f"t = {t}", 2.2 if t <= 2 else 0.8))
    xs, eps, _ = states[-1]
    F.append(("4 · Actualización de pesos (una vez por batch)",
              mlp(full, errs=delta, dW=gW_mlp),
              "$\\partial L/\\partial W_1 = \\delta_1\\, q^\\top$, pero $\\delta_1$ depende de $W_2$, $W_3$\n"
              "y del error de salida: regla NO local.",
              pc([xs[0], xs[1], xs[2], mu(Ws, xs, 2), target], errs=eps, dW=gW_pc),
              "$-\\partial E/\\partial W_l = \\varepsilon_l\\, \\tanh(x_{l-1})^\\top$: cada conexión usa sólo\n"
              "el error y la actividad de sus dos extremos\n(regla local, tipo Hebb). Sin pasada hacia atrás.",
              f"t = {T - 1} → W", 5.0))
    return F


def frame_training(title, m, mtext, p, ptext, counter):
    fig = plt.figure(figsize=(12.8, 7.2))
    fig.text(0.015, 0.955, title, fontsize=22, weight="bold", va="center")
    if counter:
        fig.text(0.985, 0.955, f"PC: {counter}", fontsize=20, ha="right", va="center", color=BLUE, weight="bold")
    for x0, s, head, sub, text in [
            (0.005, m, "MLP + retropropagación", "", mtext),
            (0.505, p, "Red PC", "estados $x$: cambian en cada paso · parámetros $W$: sólo al final", ptext)]:
        draw_net(fig.add_axes([x0, 0.30, 0.49, 0.54]), s)
        fig.text(x0 + 0.245, 0.885, head, ha="center", fontsize=19, weight="bold")
        fig.text(x0 + 0.245, 0.845, sub, ha="center", fontsize=12.5, color="#444444")
        fig.text(x0 + 0.02, 0.285, text, va="top", fontsize=14.5, linespacing=1.35)
    fig.add_artist(plt.Line2D([0.5, 0.5], [0.16, 0.9], color="#cccccc", lw=1.5))
    legend(fig, 0.07)
    fig.text(0.5, 0.008, "Red 2-3-3-2 con tanh, pesos aleatorios (semilla 0), un solo ejemplo; T = 10 y "
             "$\\eta_x$ = 0.05 como en PCModel.\nEntrada q directa (la red real usa [cos q, sin q]); sesgos no "
             "dibujados; se dibuja el gradiente de W (el código da el paso con Adam).", ha="center",
             va="bottom", fontsize=10.5, color="#555555", linespacing=1.3)
    return render(fig)


def make_overview(F):
    fig = plt.figure(figsize=(19.2, 10.8))
    fig.text(0.5, 0.965, "Un paso de entrenamiento: MLP (retropropagación) vs. red PC (inferencia + regla local)",
             ha="center", va="center", fontsize=26, weight="bold")
    picks = [(4, 1, "a) adelante"), (4, 1, "b) error en la salida"), (8, 1, "c) barrido hacia atrás: δ"),
             (-1, 1, "d) ∂L/∂W: no local"),
             (4, 3, "e) t = 0: sólo $\\varepsilon_{sal}$ ≠ 0"), (5, 3, "f) t = 1: se mueve $x_2$"),
             (13, 3, "g) t = 9: error en todas las capas"), (-1, 3, "h) ∂E/∂W: local, tipo Hebb")]
    for k, (fi, which, head) in enumerate(picks):
        s = dict(F[fi][which], labels=[t.split("\n")[0] for t in F[fi][which]["labels"]])
        if k == 0:
            s.update(errs=None, changed=None)
        ax = fig.add_axes([0.06 + (k % 4) * 0.235, 0.535 - (k // 4) * 0.44, 0.228, 0.36])
        draw_net(ax, s, numbers=False)
        ax.set_title(head, fontsize=18, loc="left")
    fig.text(0.015, 0.73, "MLP", fontsize=26, weight="bold", rotation=90, va="center")
    fig.text(0.015, 0.29, "Red PC", fontsize=26, weight="bold", rotation=90, va="center")
    fig.text(0.07, 0.535, "$z$: valores de paso · $\\delta = \\partial L/\\partial z$ se calcula por la regla "
             "de la cadena, de la salida hacia atrás · luego Adam actualiza $W$", fontsize=16, color="#333333")
    fig.text(0.07, 0.095, "$x$: estados (latentes) que relajan T pasos con $W$ fijo · $\\varepsilon = x - \\mu$ "
             "son neuronas · $\\Delta W_l \\propto \\varepsilon_l\\,\\tanh(x_{l-1})^\\top$ usa sólo los extremos "
             "de cada conexión", fontsize=16, color="#333333")
    legend(fig, 0.005)
    fig.savefig(OUT / "pc_vs_mlp.png", dpi=100, facecolor="white")
    plt.close(fig)
    print(OUT / "pc_vs_mlp.png")


# ---------------------------------------------------------------- pc_reach
def make_reach(Ws, q0, target, steps):
    states = relax(Ws, q0, target, steps[-1], lr_q=LR_Q, lr_x=LR_Z)
    pc_tips = tip(np.concatenate([s[0][0] for s in states]))
    mlp_tips = tip(np.concatenate(mlp_reach(Ws, q0, target, steps[-1])))
    dist = lambda tips: 100 * np.linalg.norm(tips - target[0], axis=-1)  # cm, brazo de 2 x 50 cm
    k_pc, k_mlp = np.argmax(dist(pc_tips) < 2), np.argmax(dist(mlp_tips) < 2)
    texts = {0: "Pesos $W$ fijos (ya entrenados). Se fija el objetivo $y^*$ en la salida\n"
                "y los ángulos $q$ pasan a ser variables libres. Los latentes arrancan\n"
                "en su predicción: sólo $\\varepsilon_{sal} \\neq 0$.",
             1: "Paso 1: se mueve $x_2$. $q$ no se mueve: sólo siente $\\varepsilon_1$,\n"
                "que todavía es 0 ($\\partial E/\\partial q = -W_1^\\top \\varepsilon_1$).",
             2: "Paso 2: se mueve $x_1$ y aparece $\\varepsilon_1$.",
             3: "Paso 3: el error llegó a la primera capa y $q$ empieza a moverse.",
             5: "$q$ y los latentes relajan juntos sobre la misma energía $E$.",
             100: "$q$ recibe el error sólo a través de $\\varepsilon_1$, que crece despacio:\n"
                  "por eso PC tarda más que el backprop directo a $q$ (línea gris).",
             steps[-1]: f"$E \\approx 0$. A menos de 2 cm: backprop directo en {k_mlp} pasos, PC en {k_pc}.\n"
                        "Lo que resta es error del modelo aprendido, no de la relajación."}
    labels = ["$q$\n(libre)", "$x_1$\nlatente", "$x_2$\nlatente", "$\\hat y$", "$y^*$\n(fijo)"]
    frames, durations, text = [], [], ""
    for k in steps:
        xs, eps, _ = states[k]
        text = texts.get(k, text)
        ch = [moved(xs[i], states[k - 1][0][i]) for i in range(3)] + [None, None] if k else None
        s = dict(W=Ws, vals=[xs[0], xs[1], xs[2], mu(Ws, xs, 2), target], errs=eps, labels=labels,
                 clamped=(4,), err_units=True, err_scale=np.abs(states[0][1][2]).max(), changed=ch)
        fig = plt.figure(figsize=(12.8, 7.2))
        fig.text(0.015, 0.955, "Alcanzar un objetivo con la red PC: q también es libre", fontsize=22,
                 weight="bold", va="center")
        fig.text(0.985, 0.955, f"paso {k}", fontsize=22, ha="right", va="center", color=BLUE, weight="bold")
        fig.text(0.985, 0.89, f"$E = {energy(eps):.4f}$", fontsize=17, ha="right", va="center")
        draw_net(fig.add_axes([0.0, 0.28, 0.6, 0.62]), s)
        arm(fig.add_axes([0.62, 0.40, 0.36, 0.46]), xs[0], pc_tips[:k + 1], mlp_tips[:k + 1], target, q0)
        fig.text(0.635, 0.385, f"distancia de la punta al objetivo\nPC: {dist(pc_tips[k]):.1f} cm   "
                 f"backprop: {dist(mlp_tips[k]):.1f} cm", va="top", fontsize=14, linespacing=1.3)
        fig.legend(*fig.axes[-1].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.625, 0.31),
                   fontsize=13, frameon=False)
        fig.text(0.02, 0.262, text, va="top", fontsize=15, linespacing=1.35)
        legend(fig, 0.058, reach=True)
        fig.text(0.5, 0.012, f"Red 2-3-3-2 entrenada con PC (mismo código); $\\eta_q$ = {LR_Q} y "
                 f"$\\eta_x$ = {LR_Z} como en PCModel.reach.\nLa red real usa [cos q, sin q]: ahí $\\partial E/"
                 "\\partial q$ incluye además la derivada de cos y sin.", ha="center", va="bottom", fontsize=10.5,
                 color="#555555", linespacing=1.3)
        frames.append(render(fig))
        durations.append(4.5 if k == steps[-1] else 2.6 if k in texts else 0.35)
    save_gif(frames, durations, OUT / "pc_reach.gif")


def arm(ax, q, pc_tips, mlp_tips, target, q0):
    ax.set_aspect("equal")
    ax.set_xlim(-0.6, 1.05)
    ax.set_ylim(-0.08, 1.05)
    ax.axis("off")
    for qq, color, lw in [(q0[0], "#d0d0d0", 6), (q[0], "#333333", 8)]:
        pts = np.array([[0, 0], LENGTHS[0] * np.array([np.cos(qq[0]), np.sin(qq[0])]), tip(qq)])
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=2)
        ax.scatter(pts[:2, 0], pts[:2, 1], s=90, color="white", ec=color, lw=2, zorder=3)
    ax.plot([-0.12, 0.12], [-0.03, -0.03], color="#333333", lw=4)
    ax.plot(mlp_tips[:, 0], mlp_tips[:, 1], color="#777777", lw=2.5, ls="--", zorder=1,
            label="backprop directo a q (MLP, mismos W)")
    ax.plot(pc_tips[:, 0], pc_tips[:, 1], color=BLUE, lw=3.5, zorder=4, label="punta con PC")
    ax.scatter(*target[0], s=500, marker="*", color=ORANGE, ec="black", lw=1.2, zorder=5, label="objetivo $y^*$")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q = np.array([[0.8, 1.2]])
    F = training_frames(init(0), q, tip(q))
    save_gif([frame_training(*f[:6]) for f in F], [f[6] for f in F], OUT / "pc_vs_mlp.gif")
    make_overview(F)
    steps = [0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000, 1400,
             2000, 3000]
    make_reach(fit(init(0)), np.array([[1.4, 1.0]]), tip(np.array([[0.2, 1.8]])), steps)


if __name__ == "__main__":
    main()
