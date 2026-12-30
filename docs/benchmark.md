# Benchmark del brazo planar

El benchmark compara modelos que aprenden la cinemática directa de un brazo planar de
N articulaciones y luego la usan para alcanzar objetivos. Todo se define en un archivo
TOML de `configs/`: el brazo, los datos, la tarea de alcance, los modelos, las métricas y
las metas.

## Qué se mide

**Etapa A, modelo directo.** Cada modelo aprende el mapa ángulos → posición de la punta
con los splits `train` y `val`. Se mide el error de la predicción en `test`.

**Etapa B, alcance.** Con lo aprendido fijo, cada modelo busca ángulos que lleven la punta a
`n_targets` objetivos, partiendo de posturas iniciales dadas. Se guardan los ángulos en los
pasos de `reach.record`, y el error se calcula con la **cinemática exacta** de esos
ángulos (dónde queda realmente la punta). Ningún modelo usa cinemática inversa analítica.

**Energía libre.** Además de la distancia real, se guarda la energía que cada modelo
minimiza, por muestra y en unidades reescaladas (ver Escala):

| Modelo | En test (`forward_energy`) | Durante el alcance (`reach_energy`) |
|---|---|---|
| `pc` | `Σ ½‖x − μ‖² + ½‖ŷ − y‖²` tras relajar los latentes `T` pasos (`lr_x`) con q y la punta fijadas, como en el entrenamiento | la misma energía, con el objetivo fijado y q y los latentes moviéndose |
| `mlp` | `½‖f(q) − y‖²` (PC con los latentes atados a la pasada hacia adelante) | `½‖f(q) − objetivo‖²` |
| `exact` | 0 | `½‖punta(q) − objetivo‖²` |
| `nearest` | sin energía (NaN) | sin energía (NaN) |

Comparar la energía con el error real muestra cuánto "cree" el modelo que llegó: en PC la
energía puede bajar mientras la punta sigue lejos, porque los latentes absorben el error.

## Ejecutar

```bash
python -m planar_arm configs/compare_n2.toml                  # resultados en runs/compare_n2/
python -m planar_arm configs/compare_n2.toml --out runs/otra   # otra carpeta
python -m planar_arm configs/sweep_n2.toml --jobs 6             # 6 procesos en paralelo
python -m unittest discover -s tests
```

**Paralelismo.** Las redes son chicas, así que más hilos en un proceso casi no aceleran:
`threads = 4` ya está cerca del óptimo, y usar los hilos lógicos de más (hyperthreading)
lo hace más lento. Para barridos conviene `--jobs N`, que reparte las corridas en `N`
procesos de un hilo cada uno. Las corridas que comparten un modelo entrenado van al mismo
proceso, y los resultados son los mismos que en serie.

Medido en un i5-11400 (6 núcleos), con 6 procesos:
- **Redes chicas:** unas 5 veces más rápido.
- **Redes de 512:** unas 1.7 veces más rápido.

Conviene usar a lo sumo un proceso por núcleo físico.

Cada corrida es una combinación (valores del `[sweep]`, modelo, semilla) y tiene su
carpeta en `runs/<name>/<run_id>/`:

| Archivo | Contenido |
|---|---|
| `config.json` | lo que define la corrida: `arm`, `data`, `reach`, `model`, `seed` |
| `history.json` | una fila por época: RMSE de train y val, energía libre de val, segundos |
| `errors.npz` | ver abajo |
| `run.json` | tiempos de entrenamiento y alcance y el entrenamiento usado (`trained`); se escribe al final y marca la corrida terminada |

`errors.npz` guarda:
- **Test:** `forward` (error por muestra, cm) y `forward_energy` (energía libre por muestra).
- **Alcance, curvas:** `steps` (los pasos guardados), y `reach` y `reach_energy`, con forma
  `(len(steps), n_targets)`.
- **Alcance, entrada y ángulos:** `targets`, `q0`, `record` y `q`, los ángulos en los pasos
  de `record`.

Los pasos guardados son los de `record` más uno cada `curve_every` pasos, si se define en
`[reach]`.

Además, en `runs/<name>/` quedan `config.json`, `environment.json` (versiones y commit),
`results.csv`, con una fila por corrida, y `trained/<train_id>/`, con los modelos
entrenados (`model.pt`, `history.json`).

- **Retomar.** Volver a ejecutar la misma config saltea las corridas terminadas: un
  barrido largo se puede interrumpir con Ctrl+C y continuar.
- **Config cambiada.** Si una corrida terminada tiene otra config (por ejemplo, otro
  `n_train`), el benchmark se detiene en lugar de mezclar resultados: cambiar `name` o
  borrar la carpeta.
- **Métricas y metas sin reentrenar.** Se calculan desde `errors.npz` al armar
  `results.csv`, así que cambiar `[metrics]` o `[goals]` y volver a ejecutar solo
  recalcula.
- **Un entrenamiento para varios alcances.** El entrenamiento no depende de la tabla
  `[reach]` ni de los parámetros `reach_*` de los modelos. Las corridas que solo difieren en
  eso comparten un modelo entrenado en `trained/<train_id>/`, que se entrena una vez y
  después se carga. Barrer `reach_lr_q` con 3 valores cuesta 3 alcances, no 3
  entrenamientos. `nearest` y `exact` no guardan pesos y simplemente se vuelven a ajustar,
  lo que es instantáneo.

## Configuración

```toml
name = "compare_n2"           # carpeta en runs/
seeds = [0, 1, 2]             # una corrida por semilla (por defecto [0])
threads = 4                   # hilos de torch (por defecto 1)

[arm]
n_joints = 2
total_length = 100.0          # cm, segmentos iguales (por defecto 100.0)
# lengths = [60.0, 40.0]      # alternativa: longitudes explícitas
# limits = [[-1.5708, 1.5708], [0.1, 3.0416]]   # opcional: [mínimo, máximo] por articulación (rad); "none": libres

[data]
sampler = "uniform"           # "uniform" o "uniform_space" (por defecto "uniform")
# pool = 1000000              # para "uniform_space": posturas candidatas (ver Muestreo)
# test_sampler = "uniform_space"   # opcional: test fijo, ver Comparar variantes
# test_limits = [[...], [...]]     # opcional: límites de las posturas de test
n_train = 8000
n_val = 1000
n_test = 1000
noise = 0.0                   # desvío del ruido en las puntas de train y val (cm)

[reach]
n_targets = 200
targets = "uniform"           # muestreador de las posturas objetivo: "uniform" o "uniform_space"
# limits = [[...], [...]]     # opcional: límites de las posturas objetivo y de inicio (por defecto, los del brazo)
starts = "random"             # "random" (uniforme) o "zero"
record = [0, 100, 1000, 10000]   # pasos registrados; se corren max(record) pasos
curve_every = 200             # opcional: guarda error y energía cada 200 pasos (curvas)

[metrics]
tolerance = 0.1               # cm, usada por "success"
forward = ["rmse", "median_error"]
reach = ["success", "median_error"]
forward_energy = ["mean"]     # opcional: energía libre en test
reach_energy = ["mean", "median"]   # opcional: energía en cada paso registrado

[goals]                       # opcional; las incumplidas quedan en la columna goals_failed
"forward.rmse" = { max = 0.01 }
"reach.success@10000" = { min = 0.95 }

[models.pc]                   # el nombre de la tabla es el nombre del modelo en los resultados
type = "pc"                   # clase, de MODELS en planar_arm/models/__init__.py
hidden = 32                   # el resto son argumentos de esa clase

[sweep]                       # opcional; producto cartesiano de las listas
"arm.n_joints" = [2, 3, 5]
"models.pc.hidden" = [32, 64, 128, 512]
```

**Barridos.** Una clave del `[sweep]` que pertenece a un modelo (`models.pc.hidden`) solo
multiplica las corridas de ese modelo; los demás modelos no se repiten.

**Columnas de métricas.** Hay cuatro etapas:

| Etapa | Valores | Métricas por defecto | Columnas |
|---|---|---|---|
| `forward` | errores en test (cm) | `["rmse"]` | `forward.<métrica>` |
| `forward_energy` | energía libre en test | ninguna | `forward_energy.<métrica>` |
| `reach` | errores de alcance (cm) | `["success"]` | `reach.<métrica>@<paso>`, una por paso registrado |
| `reach_energy` | energía durante el alcance | ninguna | `reach_energy.<métrica>@<paso>` |

**Métricas disponibles** (`planar_arm/metrics.py`): `rmse`, `mean_error`, `median_error`,
`p90_error`, `max_error`, `success`, `mean` y `median`. `success` es la fracción de valores
menores o iguales que `tolerance`. Para las energías conviene usar `mean` y `median`.

## Modelos

Los parámetros de cada tabla `[models.<nombre>]` son los argumentos de la clase. Un nombre
mal escrito da `TypeError`.

| `type` | Qué es | Alcance | Parámetros (valor por defecto) |
|---|---|---|---|
| `pc` | red PC: `layers` bloques Linear → PCLayer → `activation`, y una Linear de salida | relaja ángulos y latentes con los pesos fijos y el objetivo fijado en la salida | `hidden` 32, `layers` 2, `input` "cos_sin", `activation` "tanh", `epochs` 60, `batch_size` 128, `keep_best` true, `T` 10, `lr_x` 0.05, `lr_w` 1e-3, `optimizer` "adam", `reach_lr_q` 0.2, `reach_lr_z` 0.05, `reach_normalize` false |
| `mlp` | la misma red sin PCLayers, entrenada por backprop | descenso de gradiente sobre los ángulos a través de la red | `hidden` 32, `layers` 2, `input` "cos_sin", `activation` "tanh", `epochs` 60, `batch_size` 128, `keep_best` true, `lr` 1e-3, `optimizer` "adam", `reach_lr_q` 0.2 |
| `nearest` | tabla del conjunto de entrenamiento | salta a la postura de train cuya punta está más cerca del objetivo | — |
| `exact` | la cinemática verdadera (error directo cero) | descenso de gradiente sobre la cinemática exacta: cota superior del alcance por gradiente | `reach_lr_q` 0.2 |

## Convenciones

- **Unidades.** Las longitudes están en cm. Los ángulos están en radianes y son relativos:
  la articulación i gira respecto del segmento i−1. La base está en el origen.
- **Escala.** Por dentro, los modelos trabajan con el brazo reescalado a longitud total 1:
  dividen las puntas por `scale = sum(lengths)`, así que un error de 0.01 es el 1 % del
  alcance. Los errores y gradientes que ven, y por lo tanto los buenos hiperparámetros, no
  dependen del tamaño del brazo ni de la cantidad de articulaciones. Las predicciones, los
  errores, `tolerance` y `noise` siguen en cm: con un brazo más grande, la misma
  `tolerance` es una exigencia relativa mayor.
- **Entrada de las redes.** `input = "cos_sin"` entrega `[cos q, sin q]` (2N valores) y
  `input = "angles"` entrega q.
- **Activación.** `activation` elige la no linealidad de las capas ocultas: `"tanh"` (por
  defecto), `"relu"`, `"sigmoid"`, `"gelu"` o `"silu"` (`ACTIVATIONS` en `torch_utils.py`).
- **Entrenamiento PC.** Usa `PCTrainer` con sus valores por defecto: en cada lote los
  latentes se actualizan en los `T` pasos (SGD, `lr_x`) y los pesos una vez, en el último
  (`optimizer`, `lr_w`).
- **Optimizador de los pesos.** `optimizer` es `"adam"` (por defecto) o `"sgd"`, en `pc` y
  en `mlp` (`OPTIMIZERS` en `torch_utils.py`). Los latentes de PC siempre usan SGD: es la
  dinámica de inferencia de la teoría (un paso de Euler de `dx/dt = −∂E/∂x`). Con `"sgd"`, la
  actualización de pesos de PC es la regla local (hebbiana) de la teoría; Adam la reescala
  por peso y agrega momento, lo que acelera el entrenamiento pero no tiene motivación
  biológica. Para comparar PC con backprop conviene usar el mismo optimizador en los dos.
  Los `lr` buenos de Adam no sirven para SGD: hay que buscarlos aparte.
- **Energía.** La energía de salida es `0.5·‖ŷ − y‖²`, sumada sobre el lote.
- **Selección del modelo.** Con `keep_best = true` se conserva la época de menor RMSE de
  validación, incluida la época 0. Con `false`, la última.
- **Semillas.** Con la semilla `s`, los datos usan `s`, la inicialización y el orden de los
  lotes usan `s`, y los objetivos e inicios del alcance usan `s + 1`.
- **Muestreo.** `uniform` toma ángulos uniformes, pero eso no reparte las puntas
  uniformemente: con 2 articulaciones se acumulan cerca del borde exterior, y con 3 o más
  cerca de la base (con 5, solo el 0.7 % de las puntas cae más allá del 90 % del alcance,
  que es el 19 % del área). `uniform_space` corrige eso sin cinemática inversa: sortea
  `pool` posturas uniformes, divide el espacio de trabajo en una grilla de `bins × bins`
  celdas y se queda con `n`, cada una con probabilidad `1 / (puntas en su celda)`. Los
  ángulos siguen siendo exactos y no se repiten posturas. Hasta 5 articulaciones el
  reparto queda parejo con el `pool` por defecto; con más, el borde exterior queda escaso
  (las posturas casi estiradas son muy raras) y conviene subir `pool`. `[reach] targets`
  usa los mismos muestreadores con sus opciones por defecto.
- **Límites articulares.** `[arm] limits` es una propiedad del brazo, no de los datos, y
  vale en todas las etapas. Sin `limits`, las articulaciones giran libremente.
  - **Datos:** las posturas de train, val y test se toman dentro de los límites, también
    con `uniform_space`, que reparte las puntas sobre la zona alcanzable.
  - **Objetivos:** son puntas de posturas dentro de los límites, así que siempre son
    alcanzables.
  - **Inicios:** `starts = "random"` sortea dentro de los límites y `"zero"` se lleva al
    límite más cercano.
  - **Alcance:** después de cada paso de gradiente, q se recorta a los límites (descenso
    de gradiente proyectado), igual para todos los modelos: la articulación se detiene en
    su tope.

  Con 2 articulaciones, limitar el codo a un solo lado (por ejemplo `[0.1, 3.04]`) deja una
  única solución por objetivo, en lugar de dos (codo arriba y codo abajo). Además evita el
  brazo estirado (`q2 = 0`), donde el jacobiano es singular y el descenso por gradiente es
  lento. Ver `configs/compare_n2_limits.toml`.
- **Paso del alcance en PC.** En PC, q solo aparece en la energía de la primera capa,
  `½‖x₁ − W₁·[cos q, sin q]‖²`, cuya curvatura en q es de hasta ‖W₁‖² (norma espectral).
  El descenso por gradiente solo es estable con pasos menores que 2 / curvatura. Las redes
  entrenadas más anchas tienen ‖W₁‖ más grande: en `sweep_n2`, ‖W₁‖ ≈ 2.3 con 32 neuronas y
  5.0 con 256. Por eso un `reach_lr_q` fijo que anda con 32 neuronas hace diverger a las
  de 128 o más: la energía sube en lugar de bajar.

  Con `reach_normalize = true`, cada paso se divide por su curvatura: ‖W₁‖² para q y
  1 + ‖W_{l+1}‖² para el latente l. Así `reach_lr_q` y `reach_lr_z` significan lo mismo
  para cualquier ancho y son estables por debajo de 2; el mejor de `sweep_n2` con 32
  neuronas equivale a 1. Las redes anchas igual convergen más lento, porque su energía está
  peor condicionada: necesitan más pasos. El MLP no tiene este problema, porque sus ángulos
  solo sienten el error de salida, cuya escala la fija el brazo.
- **Alcance en lote.** Todos los objetivos alcanzan a la vez, en un lote. Como la energía es
  una suma por muestra, cada objetivo evoluciona como si estuviera solo.

## Comparar variantes

Para comparar entrenamientos distintos (otros datos, con o sin límites), todas las variantes
tienen que rendir el mismo examen:
- **`[data] test_sampler` y `test_limits`:** fijan la distribución del test. Con alguna de las
  dos, el test sale de su propio flujo aleatorio, así que es idéntico en todas las variantes
  con la misma semilla, aunque cambie el muestreador de entrenamiento o los límites.
- **`[reach] limits`:** fija la región de los objetivos y de los inicios, en lugar de usar
  los límites del brazo. Así un brazo libre y uno limitado reciben los mismos objetivos, y
  todos son alcanzables por los dos. Los inicios se llevan después dentro de los límites de
  cada brazo.

Los límites se pueden barrer: `"arm.limits" = ["none", [[-1.5708, 1.5708], [0.1, 3.0416]]]`
(TOML admite listas mixtas). En los nombres de carpeta, los límites aparecen como números
unidos por `_`. Ver `configs/stage2_n2.toml`.

## Extender

**Un modelo nuevo.** Se escribe una subclase de `Model` (`planar_arm/models/base.py`) y se
registra en `MODELS`. Hacen falta tres métodos:
- `fit`;
- `predict`;
- `reach`, que devuelve `(q, energía)`; la energía puede ser `None`.

Son opcionales:
- `free_energy`, para la energía en test;
- `save` y `load`, para reutilizar el modelo entrenado.

Conviene dividir las puntas por `self.scale` antes de aprender (ver Convenciones).

Para una red de torch conviene partir de `TorchModel` (`torch_utils.py`). Ya trae el bucle de
entrenamiento con la escala, la selección por validación, `predict`, `free_energy`, `save` y
`load`, así que alcanza con definir `train_batch` y `reach`. `relax` hace el descenso de
gradiente del alcance a partir de una función que da la energía por muestra. Ver `mlp.py`
como ejemplo corto.

**Otra forma de muestrear posturas.** Se escribe `f(rng, n, lengths, limits, **opciones)` en
`planar_arm/data.py` y se registra en `SAMPLERS`. Debe respetar `limits`, que es un arreglo
`(n_joints, 2)` o `None`. Las claves extra de `[data]` llegan como opciones (como `pool` en
`uniform_space`).

**Una métrica.** Se escribe `f(values, tolerance) -> float` en `planar_arm/metrics.py` y se
registra en `METRICS`. Después se la nombra en `[metrics]`.

## Búsqueda de hiperparámetros

`configs/sweep_n2.toml` es la primera etapa de la búsqueda con 2 articulaciones, en el
brazo de 100 cm, con 50000 muestras de entrenamiento uniformes sobre el espacio de trabajo
y objetivos también uniformes. Barre:
- **PC:** `hidden` (16 a 512), `lr_x`, `lr_w`, `reach_lr_q` y `reach_lr_z`.
- **MLP:** `hidden`, `lr` y `reach_lr_q`.
- **`exact`:** `reach_lr_q`.

Son 706 corridas pero solo 92 entrenamientos, con una semilla. Tarda unas 6 h en un proceso,
o 1.5 a 2 h con `--jobs 6`.
Guarda curvas de alcance cada 200 pasos y la energía libre.

Las tasas usan una grilla gruesa y logarítmica (×3 o ×4 entre valores) para encontrar
primero la zona buena. `T` queda fijo en 10.

La segunda etapa repite las mejores configuraciones con `seeds = [0, 1, 2]` y una grilla
más fina alrededor. Con 0.1 cm de tolerancia en un brazo de 100 cm casi ningún modelo
aprendido tiene éxito, así que conviene ordenar por `reach.median_error@10000`.

`configs/grid_pc.toml` es un barrido más chico de PC que incluye `T`: 8 entrenamientos con 6
alcances cada uno.

El trabajo anterior (brazo de 2 cm, escala distinta y grid de `planar_arm_grid_pc.ipynb`)
queda en el tag `pre-benchmark`; sus números no son comparables con estos.
