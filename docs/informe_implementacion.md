# Informe de implementación del benchmark del brazo planar

Este documento explica qué hace el código del benchmark por dentro, paso a paso. Es el
complemento de [benchmark.md](benchmark.md), que explica cómo usarlo y configurarlo: acá no se
repiten las tablas de configuración, sino que se explica el significado y la mecánica de cada
pieza y dónde vive en el código.

Todo lo descrito se verificó contra el código (commit `61ecc1f`) y contra la biblioteca
`third_party/PredictiveCoding` (commit `7dff300`), que es la que importa el entorno `relax`
(instalada en modo editable). Las afirmaciones que surgen de un análisis propio y no del código
se marcan como tales. La sección 14 reúne las limitaciones y los puntos dudosos.

## Notación

| Símbolo | Significado | En el código |
|---|---|---|
| N | número de articulaciones | `n_joints`, `len(lengths)` |
| q ∈ ℝᴺ | ángulos relativos, en radianes | `q`, forma `(n, N)` |
| s | escala: suma de las longitudes (cm) | `Model.scale` |
| y | punta en unidades reescaladas (punta en cm / s) | `tip / self.scale` |
| u(q) | entrada de la red: `[cos q, sin q]` (2N valores) o q | `Net.forward` |
| L, H | bloques ocultos y su ancho | `layers`, `hidden` |
| W_l, b_l | pesos de la Linear l (l = 1..L; W_{L+1} es la salida) | `net.layers` |
| f | activación de las capas ocultas | `activation` |
| μ_l | predicción de la capa l: μ_1 = W_1 u + b_1, μ_l = W_l f(x_{l−1}) + b_l | entrada de cada `PCLayer` |
| x_l | latente de la capa l (preactivación) | `PCLayer._x` |
| ε_l | error de la capa l: μ_l − x_l | implícito en la energía de `PCLayer` |
| ŷ | salida: W_{L+1} f(x_L) + b_{L+1} | salida de `Net` |

La energía de PC por muestra es

E = Σ_l ½‖μ_l − x_l‖² + ½‖ŷ − y‖².

La biblioteca define la energía de capa como ½(μ − x)², sumada sobre las unidades. Las figuras
de `docs/figures` usan el signo opuesto (ε = x − μ), lo que no cambia la energía.

---

## 1. Visión general

### El experimento

El experimento tiene dos etapas:

1. **Modelo directo.** Cada modelo aprende el mapa q → punta del brazo a partir de pares
   (ángulos, punta) y se evalúa en un conjunto de test.
2. **Alcance.** Con lo aprendido congelado, cada modelo busca ángulos que lleven la punta a
   un objetivo, partiendo de una postura inicial. Los modelos usan solo lo aprendido: nadie
   usa cinemática inversa analítica. El error de alcance se mide siempre con la
   **cinemática exacta** de los ángulos encontrados, es decir, dónde queda realmente la punta.

En PC, la segunda etapa es inferencia: se fija el objetivo en la salida, se liberan los ángulos
(que en el entrenamiento estaban fijos como entrada) y se deja relajar la energía. En el MLP es
descenso de gradiente sobre la entrada a través de la red congelada.

### El flujo de una ejecución

`python -m planar_arm configs/X.toml --jobs N` hace lo siguiente:

1. `planar_arm/__main__.py` lee los argumentos (`config`, `--out`, `--jobs`), carga el TOML
   con `bench.load_config` y llama a `bench.run`.
2. `run` crea la carpeta de salida (`runs/<name>/`, o `--out`) y escribe `config.json` y
   `environment.json`.
3. `expand_sweep` genera un punto por combinación de las listas de `[sweep]`. Para cada punto,
   cada modelo de `[models]` y cada semilla de `seeds`, se arma una corrida con su nombre
   (`run_id`), su carpeta, su carpeta de entrenamiento (`trained/<train_id>`) y su config.
   Los nombres repetidos se descartan: así una clave de otro modelo no multiplica las
   corridas de este.
4. Si una corrida ya terminó (existe `run.json`), se verifica que su config sea la misma y se
   saltea. Las pendientes se agrupan por carpeta de entrenamiento.
5. Cada grupo se ejecuta con `run_group`, en serie o en `N` procesos. Para cada corrida,
   `run_one` hace:
   - genera los datos (semilla s) y el problema de alcance (semilla s + 1);
   - construye el modelo y lo entrena, o lo carga si ya se entrenó;
   - calcula el error y la energía libre en test;
   - ejecuta el alcance durante `max(record)` pasos;
   - guarda `history.json`, `errors.npz` y, al final, `run.json`.
6. Al terminar cada grupo, `summarize` calcula las métricas y metas de cada corrida desde
   `errors.npz`. Al final se escribe `results.csv`, con una fila por corrida.

---

## 2. El brazo (`planar_arm/arm.py`)

**Ángulos relativos.** q_i es el giro de la articulación i respecto de la dirección del
segmento i−1; el primero se mide respecto del eje x. La orientación absoluta del segmento i es
la suma acumulada θ_i = q_1 + … + q_i.

**Cinemática directa** (`tip`):

punta = (Σ_i ℓ_i cos θ_i, Σ_i ℓ_i sin θ_i), con la base en el origen.

La misma función acepta arreglos de numpy o tensores de torch. Con torch es diferenciable, y la
usan `ExactArm` y el cálculo de errores. `joint_positions` da la base, cada articulación y la
punta, solo en numpy, y se usa en los gráficos.

**Longitudes** (`lengths_from`): `[arm] lengths` explícitas, o `n_joints` segmentos iguales de
`total_length / n_joints` (100 cm por defecto).

**Espacio de trabajo** (`workspace`): el anillo de radio interior max(0, 2·ℓ_max − Σℓ) y
radio exterior Σℓ. Ignora los límites articulares y solo lo usan los gráficos.

**Límites articulares** (`as_limits`, `limits_from`):
- `None` o `"none"`: sin límites. Las articulaciones giran libremente y los modelos reciben
  `limits = None`.
- Si no, un arreglo `(N, 2)` de [mínimo, máximo] en radianes. Se valida la forma y que
  mínimo < máximo, y si falla se lanza `ValueError`. No se valida que estén dentro de [−π, π].

Los mismos validadores se usan para `[data] test_limits` y `[reach] limits`.

---

## 3. Normalización de escala

Los modelos aprendidos trabajan con el brazo reescalado a longitud total 1 (`Model.scale =
sum(lengths)`, en `models/base.py`).

| Magnitud | Unidad | Dónde se convierte |
|---|---|---|
| ángulos q | radianes (sin escala) | — |
| puntas que ven las redes (entrenamiento, energía, objetivos de alcance) | cm / s | `TorchModel.fit`, `free_energy`, `reach` dividen por `scale` |
| predicciones de `predict` | cm | `TorchModel.predict` multiplica por `scale` |
| errores en `errors.npz`, `history.json` y métricas | cm | `run_one`, `TorchModel.rmse` |
| `tolerance` y `noise` | cm | — |
| energías (`forward_energy`, `reach_energy`, `val_free_energy`) | unidades reescaladas | — |

**Por qué.** Con las puntas en [−1, 1], la escala de los errores y gradientes que ven las redes
no depende del tamaño del brazo. Por eso los buenos `lr` y pasos de alcance tampoco dependen de
él. `tests/test_models.py::test_arm_size_does_not_matter` verifica que un brazo de 2 × 30 cm
da exactamente 30 veces las predicciones del brazo de 2 × 1 cm, con los mismos ángulos de
alcance.

**Lectura de energías.** La energía de salida de una muestra a d cm del objetivo vale
½ (d / s)². En un brazo de 100 cm, 0.1 cm equivale a 5·10⁻⁷ y 1 cm a 5·10⁻⁵.

`Nearest` trabaja directamente en cm porque no aprende nada.

---

## 4. Datos (`planar_arm/data.py`)

### Muestreadores

Un muestreador tiene la forma `f(rng, n, lengths, limits, **opciones)` y devuelve `(n, N)`
ángulos dentro de los límites. Se registran en `SAMPLERS`.

**`uniform`.** Ángulos uniformes por articulación: en [−π, π) sin límites, o en [mín, máx] de
cada articulación. Consume `n·N` números del generador. Las puntas no quedan uniformes en el
espacio: con 2 articulaciones se concentran cerca del borde exterior, y con 3 o más cerca de la
base.

**`uniform_space`** (opciones `pool` = 1 000 000 y `bins` = 50). Reparte las puntas sobre el
espacio de trabajo sin cinemática inversa:
1. Sortea `max(pool, n)` posturas con `uniform`, dentro de los límites.
2. Calcula sus puntas y les superpone una grilla de `bins × bins` celdas sobre el cuadrado
   [−Σℓ, Σℓ]². Con 100 cm y 50 celdas, cada celda mide 4 cm de lado.
3. Le da a cada postura el peso 1 / (posturas de su celda).
4. Elige `n` posturas **sin reemplazo** (`rng.choice`) con probabilidad proporcional a ese peso.

En expectativa, cada celda ocupada recibe la misma cantidad de muestras. Los ángulos son
exactos y no se repiten posturas. Hay que tener en cuenta dos aproximaciones (sección 14): el
reparto es uniforme por celda y no por área, y una celda con pocas posturas en el pool se agota
antes de recibir su parte.

### `make_dataset`: splits, flujos aleatorios y orden de sorteo

1. De una copia de `[data]` se quitan `sampler`, `test_sampler`, `test_limits`, `n_train`,
   `n_val`, `n_test` y `noise`. Todo lo que queda (por ejemplo `pool` o `bins`) se pasa como
   opción al muestreador. Una clave desconocida da `TypeError`.
2. Se crea un único generador `rng = default_rng(seed)` y se sortea en este orden:
   - `train`, con `sampler` y los límites del brazo;
   - `val`, igual;
   - `test`: si el test no es fijo, del mismo `rng` y a continuación;
   - ruido de `train`: `rng.normal(0, noise)` sumado a las puntas (en cm);
   - ruido de `val`.
3. Las puntas de cada split se calculan con la cinemática exacta antes de sumar el ruido. El
   test nunca tiene ruido.

**Test fijo.** Si `[data]` define `test_sampler` o `test_limits`, el test sale de un generador
propio, `default_rng([seed, 1])`, independiente del resto:
- usa `test_sampler` (por defecto el mismo `sampler`) y `test_limits` (por defecto los límites
  del brazo);
- las opciones del muestreador se le pasan solo si `test_sampler == sampler`; si no, usa sus
  valores por defecto.

Así, dos variantes con otro muestreador de entrenamiento u otros límites del brazo, y la misma
semilla, rinden exactamente el mismo test.

### El problema de alcance (`make_reach_problem`)

Se llama con la semilla s + 1 y con los límites del brazo:
1. `postures` son los límites de `[reach] limits` si están definidos, y si no los del brazo.
2. **Objetivos:** se sortean `n_targets` posturas con el muestreador `[reach] targets`
   (`uniform` por defecto), **sin opciones** (así `uniform_space` usa `pool` y `bins` por
   defecto), dentro de `postures`. Los objetivos son sus puntas, de modo que siempre son
   alcanzables dentro de esa región.
3. **Inicios:** con `"random"` se sortean otras `n_targets` posturas uniformes en `postures`,
   del mismo generador y después de los objetivos. Con `"zero"` se usan ceros. Cualquier otro
   valor da `ValueError`.
4. Los inicios se recortan (`np.clip`) a los límites del brazo. Así un brazo limitado arranca
   dentro de sus topes aunque `[reach] limits` sea más amplio.

El inicio i no guarda relación con el objetivo i: son sorteos independientes.

### Semillas

Con la semilla s de `seeds`:
- los datos usan `default_rng(s)`, y el test fijo `default_rng([s, 1])`;
- el alcance usa `default_rng(s + 1)`;
- la inicialización de la red usa `torch.manual_seed(s)` (en `TorchModel.__init__`);
- el orden de los lotes usa un `torch.Generator` con semilla s (en `fit`).

La inicialización de PCLayer no es aleatoria: los latentes se copian de μ. Por eso todo es
determinista. La sección 14 señala que los flujos se solapan entre semillas consecutivas.

---

## 5. Las redes (`planar_arm/models/torch_utils.py`)

### `Net`

`Net(n_joints, hidden, layers, input, activation, pc_layers)` es una `nn.Sequential`:

- **Entrada.** Con `input = "cos_sin"`, `forward` transforma q en `[cos q_1..q_N, sin
  q_1..q_N]` (2N valores), de modo que −π y π son vecinos. Con `"angles"` usa q tal cual (N
  valores). Otro valor da `ValueError`.
- **Bloques ocultos.** `layers` bloques, cada uno `Linear(tamaño, hidden)` → [`PCLayer`] →
  `activation`. La PCLayer está solo si `pc_layers = True` (PC) y se crea con
  `is_keep_energy_per_datapoint=True`.
- **Salida.** Una `Linear(hidden, 2)`, sin activación.
- `net.pcs` es la lista de las PCLayers, en orden.

Como la PCLayer va **entre la Linear y la activación**, los latentes x_l son
**preactivaciones** y la capa siguiente recibe f(x_l). La entrada u no pasa por activación.

En PC los índices de `nn.Sequential` son 0 (Linear), 1 (PCLayer), 2 (activación), 3 (Linear),
etc. En el MLP son 0, 2 y 4. Por eso los `state_dict` de PC y MLP tienen nombres de clave
distintos.

**Misma inicialización en PC y MLP.** Las PCLayers y las activaciones no consumen números
aleatorios. Por eso un PC y un MLP con la misma semilla, `hidden`, `layers` e `input` arrancan
con **pesos idénticos** y ven los lotes en el mismo orden (se verificó con un chequeo chico).

### Activaciones y optimizadores

- `ACTIVATIONS`: `tanh`, `relu`, `sigmoid`, `gelu` y `silu`, las clases de `torch.nn`.
- `OPTIMIZERS`: `adam` y `sgd` (`torch.optim.Adam` y `torch.optim.SGD`, sin momento). Se usan
  solo para los **pesos**: los latentes de PC siempre usan SGD.
- Un nombre que no existe da `KeyError`.

### `weights`, `frozen_copy` y qué guarda una PCLayer

**Qué guarda una PCLayer** (`pc_layer.py`):
- `_x`, el latente. Cuando se muestrea se asigna como `nn.Parameter`, así que `nn.Module` lo
  registra como parámetro: aparece en `net.parameters()` y en el `state_dict` (por ejemplo
  `layers.1._x`), con la forma del último lote.
- `_energy`: la energía escalar (suma sobre lote y unidades), con su grafo.
- `_energy_per_datapoint`: la energía por muestra, forma `(lote, 1)`, porque se activó
  `is_keep_energy_per_datapoint`.
- `_is_sample_x`: la bandera de remuestreo.

**`weights(net)`** clona el `state_dict` sin las claves que terminan en `._x`, porque los
latentes solo pertenecen al último lote. Se usa para guardar la mejor época (`keep_best`) y
para `save`. `load` usa `load_state_dict(strict=False)`, necesario porque faltan los `_x`.

**`frozen_copy(net)`**:
1. Borra `_energy` y `_energy_per_datapoint` de la red original: guardan referencias a un grafo
   y `deepcopy` fallaría.
2. Hace `copy.deepcopy`.
3. Aplica `requires_grad_(False)` a todos los parámetros de la copia, incluidos los `_x`
   copiados.

Los latentes "todavía pueden" recibir gradiente porque, al remuestrearlos, la PCLayer crea un
`nn.Parameter` nuevo con `requires_grad=True`.

**Modos `train` y `eval` de la PCLayer:**
- En **eval**, `forward(μ)` devuelve μ y no guarda nada: la red PC es exactamente una red
  feedforward. `predict` usa este modo.
- En **train**:
  1. Si `_is_sample_x` está activa, o `_x` es `None`, o cambió el dispositivo o la forma
     (estos tres casos con advertencia), muestrea `_x ← μ.detach().clone()` como parámetro
     nuevo y apaga la bandera.
  2. Calcula la energía ½(μ − x)² y guarda `_energy` y `_energy_per_datapoint`.
  3. Devuelve **x, no μ**.

Como x es una hoja del grafo, el gradiente que viene de las capas superiores se detiene en x y
no sigue hacia μ ni hacia las capas inferiores: **el grafo se corta en cada PCLayer**. Esto es
lo que vuelve locales los gradientes de PC (secciones 6 y 8).

---

## 6. Entrenamiento

### `TorchModel.fit`

1. **DataLoader.** Se arma un `TensorDataset(q, punta / s)` en float32, con `batch_size`,
   `shuffle=True` y un generador con semilla `seed`. Cada época continúa el mismo generador.
   El último lote incompleto se conserva: con 50 000 muestras y lotes de 128 hay 390 lotes
   completos y uno de 80.
2. **Época 0**, antes de entrenar, se registra una fila con:
   - `train_rmse` y `val_rmse`: RMSE en cm de `predict` (modo eval, feedforward) contra las
     puntas del split, con ruido si lo hay, sobre el split completo;
   - `val_free_energy`: la media de `free_energy` en val;
   - `seconds` = 0.

   Los pesos iniciales son el "mejor" provisorio.
3. **Cada época** pone la red en modo train, llama a `train_batch` para cada lote y registra
   una fila igual. `seconds` es el tiempo acumulado desde el inicio e incluye estas
   evaluaciones.
4. **Corte por no finitos.** Si `val_rmse` no es finito, la fila se agrega y el bucle se corta.
5. **Mejor época.** Si `val_rmse` mejora estrictamente, se guarda `weights(net)`. Al final, con
   `keep_best = true` se cargan los mejores pesos, que pueden ser los de la época 0. Con
   `false` queda la última época, aunque sea NaN.
6. Devuelve la lista de filas, que es `history.json`.

### Paso del MLP (`MLPModel.train_batch`)

1. `zero_grad`.
2. Pérdida = Σ_lote ½‖f(q) − y‖² (suma sobre el lote, no media).
3. `backward` y un paso del optimizador (`optimizer`, `lr`).

### Paso de PC (`PCModel.train_batch` → `PCTrainer.train_on_batch`)

`PCModel` crea un `PCTrainer` con:
- `T`;
- `optimizer_x_fn = SGD` con `lr = lr_x`;
- `optimizer_p_fn = OPTIMIZERS[optimizer]` con `lr = lr_w`;
- `update_p_at = "last"` y `plot_progress_at = []`;
- `update_x_at = "all"` por defecto.

`train_batch` llama a `train_on_batch(inputs=q, loss_fn=batch_energy, loss_fn_kwargs={"target":
y})`. Ahí `batch_energy` es Σ_lote ½‖ŷ − y‖² y los demás argumentos quedan por defecto:
`is_sample_x_at_batch_start=True`, `is_reset_optimizer_x_at_batch_start=True`,
`is_reset_optimizer_p_at_batch_start=False`, `energy_coefficient=1.0`, sin descuento de `lr_x`
y sin parada temprana.

Al construir el trainer, `optimizer_p` recibe los parámetros que no son latentes (en ese
momento no existe ninguno) y **nunca se recrea**. Los momentos de Adam persisten entre lotes y
épocas, igual que en el MLP. `train_on_batch` exige que la red esté en modo train.

**Lo que pasa en un lote, con t = 0..T−1:**

| t | Qué hace |
|---|---|
| 0 | Marca todas las PCLayers para remuestrear. Pasada hacia adelante: cada capa fija x_l ← μ_l (copia sin grafo), así que todos los ε_l valen 0 y ŷ es la predicción feedforward. Crea un `optimizer_x` nuevo (SGD, `lr_x`) sobre los latentes nuevos. Calcula F = Σ_lote ½‖ŷ − y‖² + Σ_l Σ_lote,unidades ½(μ_l − x_l)², hace `zero_grad` de x, `backward` de F y un paso de SGD en x. |
| 1 … T−2 | Pasada hacia adelante con los x actuales, sin remuestrear. Calcula F, hace `zero_grad` de x, `backward` y un paso de x. Los gradientes de los pesos se acumulan, pero se descartan. |
| T−1 | Pasada hacia adelante y F. `zero_grad` de x **y de los pesos**, `backward`. Paso de x (el T-ésimo) y después **un paso de `optimizer_p`** sobre los pesos. |

En detalle:
- **Inferencia.** Los latentes dan T pasos de SGD sobre F con los pesos fijos. Cada paso es
  x_l ← x_l − lr_x · ∂F/∂x_l, con

  ∂F/∂x_l = (x_l − μ_l) + f′(x_l) ⊙ W_{l+1}ᵀ (μ_{l+1} − x_{l+1}).

  Para l = L, el segundo término usa ŷ − y y W_{L+1}. La entrada q y la salida y quedan fijas.
- **Una sola actualización de pesos por lote**, con el gradiente de F en el estado de la
  iteración t = T−1, es decir, con los latentes **después de T−1 pasos** de inferencia. El paso
  de x de t = T−1 se aplica en el mismo momento que el de los pesos y no influye en ellos. En el
  lote siguiente los latentes se remuestrean, así que ese último paso se pierde (sección 14).
- **Qué errores usa.** Como el grafo se corta en cada latente, el gradiente es local:
  - ∂F/∂W_l = Σ_lote (μ_l − x_l) f(x_{l−1})ᵀ, con f(x_0) := u(q);
  - ∂F/∂b_l = Σ_lote (μ_l − x_l);
  - ∂F/∂W_{L+1} = Σ_lote (ŷ − y) f(x_L)ᵀ.

  Cada capa usa su propio error y la actividad presináptica. Ese gradiente pasa por Adam (por
  defecto) o por SGD.
- **El error baja una capa por paso.** En t = 0 solo la salida tiene error, así que solo se
  mueve x_L. En t = 1 aparece ε_L ≠ 0 y empieza a moverse x_{L−1}, y así sucesivamente. W_l
  recibe gradiente distinto de cero solo si ε_l ≠ 0 en t = T−1, es decir, si T ≥ L − l + 2.
  Para W_1 hace falta T ≥ L + 1, que es el `get_least_T` de la biblioteca. Un chequeo chico con
  L = 2 lo confirma: con T = 1 solo cambia la capa de salida, con T = 2 también W_2, y con T = 3
  todas.

**Adam frente a SGD en los pesos.** Partiendo de la pasada hacia adelante, los errores de las
capas bajas después de T−1 pasos con `lr_x` chico son mucho menores que los deltas de
backprop. En un chequeo con hidden 32, 2 articulaciones y T = 10, el cociente entre la norma
del gradiente de PC y la de backprop, capa por capa (W_1, W_2, W_out), fue:

| `lr_x` | W_1 | W_2 | W_out |
|---|---|---|---|
| 0.05 | ≈ 0.06 | ≈ 0.3 | ≈ 0.8 |
| 0.01 | ≈ 0.003 | ≈ 0.08 | ≈ 0.95 |

Adam normaliza cada peso por la escala de su gradiente, así que esa atenuación por capa casi
desaparece. Con `optimizer = "sgd"` las capas bajas de PC aprenderían órdenes de magnitud más
lento que con backprop al mismo `lr`. (Este análisis es propio: es un chequeo puntual, no un
estudio.)

**Suma sobre el lote.** Tanto en PC como en el MLP la pérdida es una suma. Con Adam da casi
igual. Con SGD, el paso efectivo crece con `batch_size`, y el último lote, más chico, pesa
menos. Para los latentes no importa: cada muestra tiene sus propios x.

---

## 7. Energía libre en la etapa directa

`free_energy(q, punta)` da una energía por muestra con q y la punta fijadas, en unidades
reescaladas. Se usa en test (`forward_energy`) y en validación en cada época
(`val_free_energy`).

| Modelo | Qué calcula | Dónde |
|---|---|---|
| `pc` | Copia congelada en modo train, latentes muestreados en μ(q). Relaja los latentes T pasos de SGD con `lr_x` (q no se mueve: `lr_q = 0`) y devuelve Σ_l ½‖μ_l − x_l‖² + ½‖ŷ − y‖² en el paso T. | `PCModel.free_energy` → `clamped` + `relax(q, [T], …)` |
| `mlp` | ½‖f(q) − y‖² en modo eval. Equivale a PC con los latentes atados a la pasada hacia adelante. | `TorchModel.free_energy` |
| `exact` | 0 | `ExactArm.free_energy` |
| `nearest` | `None`, que `run_one` guarda como NaN | `Model.free_energy` |

La energía de PC en el paso 0 es la energía de salida feedforward, porque los errores internos
valen 0. Con `lr_x` razonable, relajar solo puede bajarla:
`test_models.py::test_free_energy` verifica que queda ≤ la energía feedforward.

**Energía por muestra.** `is_keep_energy_per_datapoint=True` hace que cada PCLayer guarde, en
cada pasada, `_energy_per_datapoint` (la suma sobre unidades, forma `(lote, 1)`). La función de
energía de `clamped` suma `energy_per_datapoint()[:, 0]` de todas las capas y la energía de
salida por muestra. `PCTrainer`, en cambio, usa la energía escalar `_energy`.

---

## 8. Alcance

### `relax`: el motor común (`torch_utils.py`)

`relax(q0, record, energy, lr_q, latents=(), lr_z=0, limits=None)`:

1. **Variables.** q es un `nn.Parameter` float32 copiado de q0. Los latentes son los
   parámetros `_x` de la red congelada, los mismos objetos que usa su `forward`.
2. **Tasas por grupo.** Se arma un único SGD, sin momento, con un grupo para q (`lr_q`) y un
   grupo por latente. `lr_z` puede ser un escalar, que vale para todos los latentes, o una
   lista con uno por latente.
3. **Bucle** para `step = 0..max(record)`:
   1. `zero_grad`;
   2. e = energy(q), un valor por muestra;
   3. si `step` está en `record`, se guardan q (pasado a float64) y e;
   4. en el último paso se termina, sin actualizar;
   5. `backward` de Σe y un paso de SGD sobre q y los latentes a la vez;
   6. con límites, q se recorta in situ a [mín, máx] (descenso de gradiente proyectado).
4. Devuelve los ángulos, forma `(len(record), n, N)`, y las energías, forma
   `(len(record), n)`, ordenados por paso. La energía guardada en el paso k es la del estado
   después de k actualizaciones.

Algunas propiedades:
- Como la energía es una suma por muestra y no hay acoplamiento entre muestras, cada objetivo
  evoluciona como si estuviera solo: el lote es solo vectorización.
- La proyección se aplica solo a q. Los latentes no tienen restricciones.
- Por la precisión float32, q en el paso 0 difiere de q0 en ~10⁻⁷.

### `MLPModel.reach`

- **Red:** `frozen_copy(net).eval()`.
- **Energía:** ½‖f(q) − y*‖², con y* = objetivo / s.
- **Paso:** `relax` con `reach_lr_q` y los límites.
- **Gradiente:** ∂E/∂q = J_f(q)ᵀ (f(q) − y*), retropropagado por toda la red. Los ángulos
  sienten el error de salida desde el primer paso.

### `PCModel.reach` y `clamped`

`clamped(q0, objetivos)`:
1. Hace una copia congelada de la red **en modo train**, para que las PCLayers tengan latentes.
2. Activa el remuestreo en todas las PCLayers y hace una pasada con q0: cada x_l queda en
   μ_l(q0), la predicción feedforward.
3. Devuelve una función de energía y la lista de latentes. Esa función:
   1. hace la pasada hacia adelante con el q actual y los latentes actuales (sin remuestrear);
   2. suma la energía por muestra de cada capa;
   3. suma ½‖ŷ − y*‖² con el objetivo fijado.

`reach` llama a `relax(q0, record, energía, lr_q, latentes, lr_z, límites)` con las tasas de
`reach_rates`. **Ángulos y latentes descienden juntos la misma energía**, en el mismo paso de
SGD.

En el paso 0 la energía vale ½‖f_ff(q0) − y*‖², la misma que vería el MLP con esos pesos (se
verificó numéricamente).

**Por qué q solo siente el error de la primera capa.** q entra en la energía únicamente a
través de μ_1 = W_1 u(q) + b_1. La capa 2 recibe f(x_1), que es una hoja, no μ_1. Por eso

∂E/∂q = J_u(q)ᵀ W_1ᵀ (μ_1 − x_1),

y el error de salida llega a q solo después de propagarse por los latentes:
- en el paso 0 todos los ε_l valen 0 y solo existe el error de salida;
- la 1.ª actualización mueve x_L;
- la 2.ª mueve x_{L−1};
- …;
- la L-ésima mueve x_1, y recién entonces ε_1 ≠ 0;
- q cambia por primera vez en la actualización L + 1.

Verificado: con L = 2, q se queda en q0 en los pasos 0, 1 y 2 y se mueve en el 3; con L = 3, se
mueve en el 4.

Consecuencias:
1. **Retardo y lentitud.** Además del retardo de L pasos, la fuerza sobre q es ε_1, que crece
   solo a medida que los latentes absorben el error. Con `reach_lr_z` chico, q avanza despacio.
2. **Energía que no refleja el error real.** La energía puede bajar porque los latentes
   absorben el error mientras la punta real (la feedforward de q) sigue lejos. Por eso
   `reach_energy` no sustituye al error medido con la cinemática exacta.
3. **Mismos puntos fijos que el MLP.** Los estados de energía cero cumplen ε_l = 0 en todas las
   capas y ŷ = y*. Eso equivale a f_ff(q) = y*, el mismo conjunto de soluciones que el MLP con
   los mismos pesos. Lo que cambia es la dinámica para llegar.

### `reach_normalize` (`PCModel.reach_rates`)

Sin normalización, las tasas son `reach_lr_q` para q y `reach_lr_z` para todos los latentes.

Con `reach_normalize = true` se toman las normas espectrales al cuadrado ‖W_k‖₂² de todas las
Linear de la red (las L ocultas y la de salida, con los pesos entrenados) y:
- **paso de q:** `reach_lr_q` / ‖W_1‖²;
- **paso del latente l** (l = 1..L): `reach_lr_z` / (1 + ‖W_{l+1}‖²). Para el último latente,
  W_{L+1} es la capa de salida.

**El argumento de curvatura.** El descenso de gradiente en una cuadrática es estable con pasos
menores que 2 / curvatura máxima. Si cada paso se divide por una cota de la curvatura de su
variable, las tasas pasan a ser adimensionales y comparables entre anchos.

- **Para q.** El hessiano de Gauss–Newton de ½‖W_1 u(q) + b_1 − x_1‖² es J_uᵀ W_1ᵀ W_1 J_u. Con
  `cos_sin`, cada q_i mueve su par (cos q_i, sin q_i) a velocidad 1 en direcciones ortogonales,
  así que J_uᵀ J_u = I y la curvatura es ≤ ‖W_1‖². Con `angles`, J_u = I y vale lo mismo.
- **Para el latente l.** Su error propio aporta curvatura 1. El término de la capa siguiente
  aporta f′(x_l) W_{l+1}ᵀ W_{l+1} f′(x_l), que es ≤ ‖W_{l+1}‖² si |f′| ≤ 1.

Es una cota aproximada (ver sección 14): ignora los términos de segundo orden, supone
|f′| ≤ 1 y acota cada variable por separado.

Las redes anchas entrenadas tienen ‖W_1‖ más grande (en `sweep_n2`, ≈ 2.3 con 32 neuronas y
≈ 5.0 con 256, según benchmark.md). Por eso un `reach_lr_q` fijo que anda con 32 neuronas
diverge con 128 o más. `test_models.py::test_normalized_reach_is_stable_for_large_weights`
reproduce el efecto multiplicando W_1 por 5.

El MLP y `exact` no se normalizan.

### `ExactArm`

- `predict` es la cinemática exacta, así que el error directo es exactamente 0.
- `free_energy` es 0.
- `reach` hace `relax` sobre ½‖punta(q)/s − y*‖² con `reach_lr_q` y los límites: descenso de
  gradiente con el jacobiano verdadero.

Es la referencia de lo que logra el descenso por gradiente con un modelo perfecto. No es una
cota superior estricta (ver sección 14).

### `Nearest`

- `fit` guarda los pares de entrenamiento (q, punta con ruido, en cm).
- `predict` busca la postura de entrenamiento más cercana en el espacio de rasgos
  [cos q, sin q] (distancia euclídea al cuadrado, de a 500 consultas para acotar la memoria) y
  devuelve su punta guardada.
- `reach` toma, para cada objetivo, la postura de entrenamiento cuya punta guardada está más
  cerca en cm. Devuelve q0 en el paso 0 y esa postura en cualquier otro paso registrado.
  Ignora q0 y la cantidad de pasos, y su energía es `None`.
- Respeta los límites porque las posturas de entrenamiento los respetan.
- Su error mide la densidad del conjunto de entrenamiento (y el ruido).

---

## 9. El motor del benchmark (`planar_arm/bench.py`)

### Config y barridos

`load_config` lee el TOML con `tomllib`.

**`expand_sweep`** hace el producto cartesiano de las listas de `[sweep]`, en el orden del
archivo. Para cada combinación:
1. hace una copia profunda de la config sin `[sweep]`;
2. recorre cada clave con puntos (`models.pc.hidden`) por sus tablas y reemplaza el valor;
3. devuelve `(valores, config)`, donde `valores` mapea cada clave completa a su valor.

El producto incluye todas las claves, aunque pertenezcan a modelos distintos.

**Qué claves multiplican qué modelos.** `values_for(valores, modelo)` descarta las claves
`models.<otro>.*`. Las claves de `arm`, `data` y `reach` afectan a todos los modelos, y las de
`models.<m>` solo a `m`. Como el nombre de una corrida se arma con esos valores, los puntos que
solo difieren en claves de otros modelos producen el mismo nombre y `run` los descarta.

**Nombres** (`label`, `run_id`). El nombre es `<último componente de la clave><valor>` para
cada clave relevante, unido por `_`, más `seed<s>` y el nombre del modelo. Por ejemplo,
`hidden32_lr_x0.01_reach_lr_q1.0_seed0_pc32`.
- Los valores escalares se escriben con `str`.
- Las listas (límites) se aplanan y sus números se escriben con `%g` unidos por `_`, por
  ejemplo `limits-1.5708_1.5708_0.1_3.0416`.
- `"none"` queda como `limitsnone`.

### Configs de corrida y la verificación de cambios

La config de una corrida (`run_cfg`) es `{arm, data, reach, model: [models.<m>], seed}` del
punto del barrido. Si la carpeta ya tiene `run.json`, se compara su `config.json` con `run_cfg`
(después de un viaje por JSON, para normalizar tipos). Si difieren se lanza `ValueError`: el
benchmark se niega a mezclar resultados de configs distintas con el mismo `name`.

La comparación es solo de configs: **no detecta cambios de código** (sección 14).

### Reutilización del entrenamiento

- **Claves que solo afectan al alcance.** `reach_only(key)` es verdadero para las claves que
  empiezan con `reach.` y para las que terminan en un componente que empieza con `reach_`
  (`reach_lr_q`, `reach_lr_z`, `reach_normalize`).
- **Carpeta de entrenamiento.** Es `trained/<run_id con solo los valores que no son
  reach-only>`. Todas las corridas que difieren solo en el alcance comparten esa carpeta.
- **`training_config`.** Es `{arm, data, model sin las claves reach_*, seed}`. Se guarda en
  `trained/<id>/config.json`.
- **`train()`:**
  - Si existe `trained/<id>/model.pt`, compara la config guardada con la actual (si difiere,
    `ValueError`), carga los pesos y lee `history.json` y `fit.json`. El `fit_seconds` que se
    reporta es el del entrenamiento original.
  - Si no existe, entrena y escribe `config.json`, `history.json`, `fit.json` y, **al final**,
    `model.pt`. Que exista `model.pt` marca un entrenamiento terminado.
- **`nearest` y `exact`.** No guardan pesos (`Model.save` no hace nada), así que nunca hay
  `model.pt` y se vuelven a ajustar en cada corrida, lo que es instantáneo.

### `run_one` y lo que guarda

1. Lee longitudes y límites, genera los datos (semilla s) y el problema de alcance (s + 1).
2. **Pasos.** `record` es el conjunto ordenado de `[reach] record`. `steps` es `record` unido a
   `range(0, max(record) + 1, curve_every)` si se define `curve_every` (`reach_steps`).
3. Construye el modelo (`models.build`: `type` elige la clase y el resto son sus argumentos,
   así que una clave mal escrita da `TypeError`), crea la carpeta y escribe `config.json`.
4. Entrena o carga (`train`).
5. **Test.**
   - `forward`: la distancia en cm entre `predict(q_test)` y la punta exacta.
   - `forward_energy`: `free_energy(q_test, punta_test)`.
6. **Alcance.** `model.reach(objetivos, q0, steps)`, cronometrado (`reach_seconds`). Los
   errores de alcance son ‖punta(q) − objetivo‖ en cm, con la cinemática exacta, en cada paso
   de `steps`.
7. **Guardado.** Las energías `None` se reemplazan por NaN. Se escriben `history.json`,
   `errors.npz` y, al final, `run.json` (`fit_seconds`, `reach_seconds` y `trained`, el nombre
   de la carpeta de entrenamiento). `run.json` marca la corrida terminada.

Contenido de `errors.npz`:

| Clave | Forma | Qué es |
|---|---|---|
| `forward`, `forward_energy` | `(n_test,)` | errores directos en cm y energía libre |
| `steps` | `(S,)` | todos los pasos guardados |
| `reach`, `reach_energy` | `(S, n_targets)` | error en cm y energía en cada paso guardado |
| `record` | `(R,)` | los pasos de `record` |
| `q` | `(R, n_targets, N)` | ángulos solo en los pasos de `record` |
| `targets`, `q0` | `(n_targets, 2)`, `(n_targets, N)` | el problema de alcance |

### `summarize`: etapas, métricas y metas

`STAGES` define las cuatro etapas con sus métricas por defecto:

| Etapa | Métricas por defecto |
|---|---|
| `forward` | `["rmse"]` |
| `forward_energy` | ninguna |
| `reach` | `["success"]` |
| `reach_energy` | ninguna |

`[metrics]` puede reemplazar cada lista y fijar `tolerance` (0.1 por defecto).

1. Carga `errors.npz`. Si un archivo viejo no tiene `steps` o las energías, completa los
   valores por defecto.
2. Las etapas `forward*` se resumen sobre todo el vector (`forward.rmse`, etc.).
3. Las etapas `reach*` se resumen en **cada paso de `record`** (no en los de `curve_every`),
   con columnas `reach.success@10000`, etc.
4. Agrega los campos de `run.json`.
5. `goals_failed` es la lista, separada por espacios, de las metas `{"columna": {"min", "max"}}`
   no cumplidas (`metrics.failed_goals`). Los límites son inclusivos y un NaN cuenta como
   incumplido.

Como todo sale de `errors.npz`, cambiar métricas o metas solo recalcula.

### `results.csv`

Tiene una fila por corrida, en el orden de enumeración, con:
- `run`, `model`, `seed`;
- los valores del barrido que afectan a ese modelo, con la clave completa como nombre de
  columna;
- las métricas, los tiempos y `goals_failed`.

Las columnas son la unión, en orden de aparición, de las claves de todas las filas, así que una
clave de barrido de otro modelo queda vacía. El archivo se reescribe completo en cada ejecución.

### Retomar

Al volver a ejecutar, las corridas con `run.json` se reportan como "done before" y no se
recalculan. Las demás se agrupan por carpeta de entrenamiento. Una corrida interrumpida a la
mitad, que tiene `config.json` pero no `run.json`, se rehace entera. Si el entrenamiento llegó
a escribir `model.pt`, se reutiliza.

### Paralelismo (`--jobs`)

- **`jobs == 1`.** Los grupos corren en serie en el mismo proceso, con
  `torch.set_num_threads(threads)` (`threads` de la config, 1 por defecto).
- **`jobs > 1`.** Un `ProcessPoolExecutor` con contexto `spawn` (cada trabajador importa el
  paquete de cero) recibe **un grupo por tarea** y cada trabajador usa 1 hilo.

Un grupo son todas las corridas pendientes que comparten un modelo entrenado. Así, cada
entrenamiento tiene un único dueño, que lo entrena una vez, y el resto de sus corridas lo
cargan. No hay dos procesos escribiendo la misma carpeta. A medida que termina cada grupo
(`as_completed`) se resumen sus corridas.

Los resultados son idénticos a los de la ejecución en serie, salvo los tiempos:
`test_bench.py::test_parallel_jobs_give_the_same_results` lo verifica. El reparto es por
grupo: un grupo grande (una red ancha con muchos alcances) es una tarea larga.

### `environment.json`

Guarda:
- fecha y hora y la línea de comando;
- versiones de Python, numpy y torch;
- el commit de RELAX y la salida de `git status --short` (cambios sin commitear);
- el commit del submódulo de PC.

Se sobrescribe en cada ejecución, incluida una reanudación (ver sección 14).

---

## 10. Métricas, gráficos y notebooks

### Métricas (`planar_arm/metrics.py`)

Una métrica es `f(valores, tolerancia) → float`:

| Métrica | Qué calcula |
|---|---|
| `rmse` | √(media de d²) de las distancias por muestra |
| `mean_error`, `median_error` | media y mediana |
| `p90_error` | percentil 90 |
| `max_error` | máximo |
| `success` | fracción con d ≤ `tolerance` |
| `mean`, `median` | media y mediana (pensadas para energías) |

`compute` genera las columnas `<etapa>.<métrica><sufijo>`. Nada impide pedir `success` sobre
una energía, pero no tiene sentido.

### Gráficos (`planar_arm/plots.py`)

- `arm_axes` dibuja ejes con aspecto 1:1 y los círculos del espacio de trabajo, sin límites
  articulares.
- `draw_arm` dibuja una postura.
- `plot_reach` muestra la postura inicial y la final con la trayectoria de la punta, y el
  error en escala log por paso.
- `animate_reach` genera un GIF.
- `learning_curves` grafica una clave de `history` por época.
- `reach_curves` grafica una estadística sobre los objetivos del error o la energía en cada
  paso guardado de `errors.npz`.
- `success_curves` grafica una métrica de alcance en cada paso de `record`, con la media
  sobre semillas y una banda del mínimo al máximo, agrupada por columnas de `results.csv`.

### Notebooks

**`notebooks/playground.ipynb`** entrena un modelo de una config (`CONFIG`, `MODEL`, `SEED`) en
memoria, sin escribir resultados del benchmark. Muestra:
- las curvas de aprendizaje;
- el error directo en test sobre el espacio de trabajo;
- el alcance de 10 000 pasos registrados cada 50, independiente del `record` de la config;
- un objetivo individual y un GIF en `runs/playground/reach.gif`.

**`notebooks/results.ipynb`** lee `runs/<NAME>/results.csv` y `config.json` y muestra:
- la media y el desvío por modelo y claves del barrido;
- la fracción de semillas que cumplen las metas;
- las curvas de éxito y error por paso;
- las curvas de aprendizaje y de alcance de las 5 mejores corridas según la última
  `reach.median_error@`;
- un mapa de calor de las dos primeras claves del barrido.

---

## 11. Las configs (`configs/`)

| Config | Propósito y diseño |
|---|---|
| `smoke` | Prueba de segundos que usan los tests. Brazo de 2 × 50 cm, 256 muestras, 2 épocas y T = 5 en PC. Barre `models.pc.hidden` [8, 16] y `models.pc.reach_lr_q` [0.2, 0.4]: 7 corridas y 2 entrenamientos de PC. Guarda curvas cada 10 pasos y energías. |
| `compare_n2` | Comparación base: PC, MLP, `nearest` y `exact` en 2 articulaciones, con 3 semillas, 8000 muestras uniformes en ángulos, hidden 32 y los valores por defecto de PC (T = 10, `lr_x` 0.05, `lr_w` 1e-3). Alcance de 200 objetivos hasta 10 000 pasos. |
| `compare_n2_limits` | `compare_n2` con el hombro en [−90°, 90°] y el codo en [6°, 174°], de un solo lado: cada objetivo tiene una única solución y se evita el codo estirado (jacobiano singular). |
| `grid_pc` | Barrido chico de PC: `hidden`, `lr_x` y `T` para el entrenamiento, y `reach_lr_q` y `reach_lr_z` para el alcance. Son 48 corridas con 8 entrenamientos. Es el único que barre `T`. |
| `sweep_n2` | Etapa 1 de la búsqueda con 2 articulaciones: 50 000 muestras con `uniform_space` y objetivos `uniform_space`, una semilla, grilla logarítmica gruesa de `hidden` (16 a 512) y todas las tasas de PC, MLP y `exact`. Son 706 corridas y 92 entrenamientos, con curvas cada 200 pasos. |
| `stage2_n2` | Etapa 2: las mejores redes de la etapa 1 (pc32, pc128, pc512, mlp128, mlp512), 3 semillas, 100 épocas, `reach_normalize` en PC y 30 000 pasos de alcance. Cruza `data.sampler` (`uniform` o `uniform_space`) con `arm.limits` (`"none"` o limitado). Test (`test_sampler`, `test_limits`), objetivos e inicios (`[reach] limits`) están fijos en la región limitada, para que las 4 variantes rindan el mismo examen. |
| `sweep_n3` | Primera búsqueda con 3 articulaciones, centrada en los óptimos de 2. Barre los datos (`uniform` o `uniform_space`), `hidden`, `lr_x`, `lr_w` y `reach_lr_z` (normalizado) de PC, y `hidden` y `lr` del MLP. Test y objetivos fijos `uniform_space`, articulaciones libres. |

---

## 12. Tests (`tests/`)

Se ejecutan con `python -m unittest discover -s tests`.

**`test_arm.py`** verifica:
- la fórmula cerrada de 2 articulaciones;
- las formas y longitudes de los segmentos de `joint_positions` y su coincidencia con `tip`;
- que la versión de torch coincide con la de numpy y es diferenciable;
- `lengths_from` y `workspace`;
- la validación de límites, incluido `"none"`.

**`test_data.py`** verifica:
- tamaños, consistencia ángulo-punta y reproducibilidad por semilla;
- que todos los splits, objetivos e inicios respetan los límites, también con
  `uniform_space`, y que `"zero"` se lleva al límite;
- que el ruido se suma solo en train y val;
- que `uniform_space` reparte las puntas según el área, sin posturas repetidas;
- que el test fijo y los objetivos con `[reach] limits` son idénticos entre variantes con y
  sin límites;
- que una opción desconocida da `TypeError`.

**`test_models.py`** verifica:
- el contrato de todos los modelos (formas, finitud, q en el paso 0, energías ≥ 0 o `None`);
- que el alcance no cambia los pesos;
- `history` y la selección de la mejor época;
- el determinismo por semilla;
- que `exact` es perfecto y alcanza;
- que la energía libre del MLP es la de salida y la de PC ≤ la feedforward;
- la independencia del tamaño del brazo;
- el respeto de los límites en el alcance;
- la estabilidad del alcance normalizado;
- `input = "angles"`, las activaciones, el optimizador de los pesos y los argumentos
  desconocidos (`TypeError`).

**`test_bench.py`** corre `smoke` de punta a punta y verifica:
- los nombres de las corridas y los archivos;
- que solo se entrena una vez por tamaño (los barridos de alcance reutilizan);
- las formas de `errors.npz` y las curvas;
- que con `--jobs 3` los resultados son idénticos;
- que se saltean las corridas terminadas;
- que se rechaza una config cambiada;
- que métricas y metas se recalculan sin volver a correr;
- los límites en todas las etapas, `expand_sweep`, `run_id` (incluidos los límites como
  etiqueta), las métricas y las metas.

---

## 13. Figuras explicativas (`docs/figures`, `scripts/make_pc_diagram.py`)

`scripts/make_pc_diagram.py` reimplementa en numpy una red diminuta 2-3-3-2 con las mismas
ecuaciones (Linear → latente → tanh dos veces, y Linear de salida). Para dibujar usa la entrada
q directa en lugar de [cos q, sin q], y el signo ε = x − μ. Genera tres figuras:

- **`pc_vs_mlp.gif`** compara, cuadro a cuadro, un paso de entrenamiento:
  - la pasada hacia adelante, idéntica en las dos redes;
  - el error en la salida;
  - cómo llega el error a las capas ocultas: barrido hacia atrás en el MLP frente a la
    inferencia de PC, donde el error baja una capa por paso durante t = 1..T−1;
  - la actualización de pesos: no local en backprop frente a local, tipo Hebb, en PC, tomada
    en t = T−1 como en `PCTrainer`.
- **`pc_vs_mlp.png`** resume lo mismo en 8 paneles.
- **`pc_reach.gif`** muestra el alcance con una red entrenada con PC:
  - el objetivo fijado y q libre;
  - x_2 que se mueve en el paso 1, x_1 en el 2 y q recién en el 3;
  - la trayectoria de la punta frente a la de backprop directo a q con los mismos pesos.

Las tasas son las de `PCModel` (T = 10, η_x = 0.05, η_q = 0.2, η_z = 0.05).

---

## 14. Limitaciones, aproximaciones y puntos a revisar

Se ordenan de más a menos relevantes para interpretar resultados.

### Posibles errores o inconsistencias

1. **Los pesos de PC se actualizan con T−1 pasos de inferencia, no T.** En `train_on_batch`, el
   paso de los pesos usa el gradiente calculado en t = T−1, antes del T-ésimo paso de los
   latentes, y ese último paso se pierde al remuestrear en el lote siguiente. En cambio,
   `PCModel.free_energy` relaja T pasos. Los docstrings ("relaxes the latents for T steps, then
   updates the weights") y benchmark.md lo describen de forma ligeramente distinta. No es un
   error grave, pero "T" significa "T−1 pasos efectivos" para el aprendizaje y la energía libre
   reportada no es exactamente la del estado que usó el aprendizaje. También explica que hagan
   falta T ≥ L + 1 pasos para que aprenda W_1.

2. **Los flujos aleatorios se solapan entre semillas.** El alcance de la semilla s usa
   `default_rng(s + 1)`, que es el mismo flujo de los datos de la semilla s + 1. Con `uniform`
   en datos y objetivos y los mismos límites (por ejemplo `compare_n2`), los objetivos de la
   corrida s son exactamente las puntas de las primeras `n_targets` posturas de entrenamiento
   de la semilla s + 1, y los inicios son las siguientes `n_targets` (verificado). Con
   `uniform_space` el solapamiento es del pool. No hay fuga dentro de una corrida, porque el
   modelo s no ve esos datos, pero las semillas no son del todo independientes. Se evitaría con
   un flujo propio, como `default_rng([s, 2])`.

3. **Sin test fijo, el test depende de `n_train` y `n_val`.** Train, val y test salen en
   secuencia del mismo generador, así que barrer `n_train` (o cambiar `sampler`) cambia
   también val y test. Además, agregar `test_sampler` cambia el ruido sorteado para train y
   val, porque el ruido se sortea después de los splits. Para comparar variantes de datos hay
   que usar el test fijo.

4. **`pool` y `bins` no se pueden fijar si se barre `data.sampler` con `"uniform"`.** Las
   opciones extra de `[data]` se pasan a cualquier muestreador, y `uniform` no las acepta:
   `TypeError` (verificado). Además, con `test_sampler == sampler` el test "fijo" usa las
   opciones de entrenamiento, así que cambiar `pool` cambia el test.

5. **Las claves desconocidas de `[reach]` se ignoran en silencio.** Un error de tipeo como
   `start = "zero"` pasa sin aviso, a diferencia de `[data]` y `[models]`, que dan `TypeError`.
   Una meta que nombra una columna inexistente da `KeyError` en `failed_goals`.

6. **Metas probablemente heredadas del brazo de 2 cm.** `compare_n2` y `compare_n2_limits`
   piden `forward.rmse ≤ 0.01` cm y `tolerance = 0.1` cm en un brazo de 100 cm, es decir, 10⁻⁴
   y 10⁻³ del alcance. El mejor modelo directo de la etapa 1 logró 0.067 cm (según
   `stage2_n2.toml`), así que esa meta es prácticamente inalcanzable. Conviene revisarla.

7. **La procedencia es por ejecución, no por corrida.** `environment.json` (y el `config.json`
   raíz) se sobrescriben en cada invocación, incluida una reanudación. Si el código cambió entre
   la primera parte de un barrido y su reanudación, `results.csv` mezcla corridas de dos
   versiones sin advertirlo: la verificación de "config cambiada" solo compara configs, no
   código. Guardar el commit en `run.json` lo resolvería.

8. **`load` con `strict=False`.** Hace falta por los `_x`, pero también oculta cualquier otra
   clave faltante. La verificación de `trained/config.json` evita el caso normal, pero no hay
   una red de seguridad propia.

9. **Error en un trabajador con `--jobs`.** La excepción se propaga al salir del `with`, pero
   `ProcessPoolExecutor` espera a que terminen todas las tareas ya enviadas. Esas corridas
   quedan guardadas en disco, pero no se escribe `results.csv` en esa ejecución. Se recupera
   volviendo a ejecutar.

### Aproximaciones de diseño

10. **`reach_normalize` es una cota por variable.** Las curvaturas ‖W_1‖² y 1 + ‖W_{l+1}‖² son
    cotas de Gauss–Newton: ignoran el residuo por la curvatura de cos/sin y de f, y suponen
    |f′| ≤ 1. Eso vale para tanh y ReLU, es conservador para sigmoid (≤ 1/4) y GELU y SiLU lo
    superan levemente (≈ 1.13 y ≈ 1.10). Además se acota cada variable por separado. La
    energía acopla q con x_1 y cada x_l con x_{l+1}, y para un término que acopla dos bloques
    vale H ≼ 2·diag(bloques). La garantía conjunta en el peor caso es entonces η < 1, no η < 2.
    El docstring dice "stable below 2", que solo vale variable por variable. Es consistente con
    la nota de `sweep_n3`: 1.5 fue inestable para redes anchas. (Este análisis es propio.)

11. **Los pasos de alcance no son comparables entre modelos.** PC normaliza (`reach_normalize`)
    y el MLP y `exact` usan pasos fijos (`reach_lr_q`). Comparar "pasos hasta converger" entre
    PC y MLP compara también la elección de tasas. Además, en PC q y los latentes comparten
    cada paso, y el retardo de L pasos es estructural.

12. **`exact` no es una cota superior estricta.** El docstring dice "upper bound for
    gradient-based reaching with the same step size". Es la referencia del descenso por
    gradiente con el jacobiano exacto, pero un modelo aprendido con otra curvatura, u otro paso
    efectivo como el normalizado de PC, puede converger en menos pasos para algunos objetivos.

13. **Adam enmascara la atenuación por capa de PC.** Los gradientes de las capas bajas de PC son
    mucho menores que los de backprop (sección 6). Adam los reescala por peso, así que los
    resultados de PC con Adam dicen poco sobre la regla local pura. Con `optimizer = "sgd"`
    harían falta otras tasas, como advierte benchmark.md, y probablemente otro `lr_x` o T.

14. **`uniform_space` es uniforme por celda, no por área, y aproximado.**
    - Las celdas que corta el borde del espacio de trabajo (o de la región limitada) reciben la
      misma cuota que una celda llena, así que la densidad por área es mayor en una franja de
      una celda (≈ 4 cm con 100 cm y 50 celdas) junto a los bordes.
    - El sorteo sin reemplazo hace que una celda con pocas posturas en el pool se agote: con
      muchas articulaciones, el borde exterior queda escaso.

    El test verifica la fracción de área con una tolerancia de ±0.03.

15. **Suma sobre el lote.** La pérdida es Σ_lote, tanto en PC como en el MLP. Con SGD el paso
    efectivo escala con `batch_size`, y el último lote, incompleto, pesa menos.

16. **Ángulos sin acotar.** Sin límites, q puede crecer sin cota durante el alcance. Con
    `cos_sin` y la cinemática no importa, porque son periódicas, pero con `input = "angles"`
    la red recibiría ángulos fuera de la distribución de entrenamiento.

17. **`starts = "zero"`.** Sin límites, todos los inicios son el brazo estirado (q = 0), donde el
    jacobiano de 2 articulaciones es singular.

18. **Tiempos.**
    - `fit_seconds` incluye la evaluación de cada época: RMSE sobre todo el train, y en PC T
      pasos de relajación sobre todo val.
    - Las corridas que reutilizan un entrenamiento reportan el tiempo original.
    - Con `--jobs` todo corre con 1 hilo y con competencia por CPU.

    Sirven para comparaciones gruesas, no finas.

19. **`nearest` usa las puntas con ruido** tanto para predecir como para elegir la postura de
    alcance, e ignora el número de pasos. Mide la cobertura del conjunto de entrenamiento, no
    una dinámica.

20. **El barrido genera todas las combinaciones.** `expand_sweep` hace el producto de todas las
    claves aunque las corridas se deduplican después. `sweep_n2` genera 6·4·3·3·3·6·3·3·3 =
    104 976 copias profundas de la config para 706 corridas: es inofensivo, pero el arranque
    es lento.

21. **El `config.json` de entrenamiento incluye todo `[data]`.** También incluye `n_test` y
    `test_sampler`, que no afectan al entrenamiento: cambiarlos invalida un entrenamiento
    reutilizable. Es conservador, no incorrecto.
