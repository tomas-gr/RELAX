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

## Ejecutar

```bash
python -m planar_arm configs/compare_n2.toml                  # resultados en runs/compare_n2/
python -m planar_arm configs/compare_n2.toml --out runs/otra   # otra carpeta
python -m unittest discover -s tests
```

Cada corrida es una combinación (valores del `[sweep]`, modelo, semilla) y tiene su
carpeta en `runs/<name>/<run_id>/`:

| Archivo | Contenido |
|---|---|
| `config.json` | lo que define la corrida: `arm`, `data`, `reach`, `model`, `seed` |
| `history.json` | una fila por época (RMSE de train y val, segundos) |
| `errors.npz` | errores directos en test, ángulos y errores de alcance en cada paso registrado |
| `model.pt` | pesos (modelos de torch) |
| `run.json` | tiempos de entrenamiento y alcance; se escribe al final y marca la corrida terminada |

Además, en `runs/<name>/` quedan `config.json`, `environment.json` (versiones y commit) y
`results.csv`, con una fila por corrida.

- **Retomar.** Volver a ejecutar la misma config saltea las corridas terminadas: un
  barrido largo se puede interrumpir con Ctrl+C y continuar.
- **Config cambiada.** Si una corrida terminada tiene otra config (por ejemplo, otro
  `n_train`), el benchmark se detiene en lugar de mezclar resultados: cambiar `name` o
  borrar la carpeta.
- **Métricas y metas sin reentrenar.** Se calculan desde `errors.npz` al armar
  `results.csv`, así que cambiar `[metrics]` o `[goals]` y volver a ejecutar solo
  recalcula.

## Configuración

```toml
name = "compare_n2"           # carpeta en runs/
seeds = [0, 1, 2]             # una corrida por semilla (por defecto [0])
threads = 4                   # hilos de torch (por defecto 1)

[arm]
n_joints = 2
total_length = 60.0           # cm, segmentos iguales (por defecto 2.0)
# lengths = [35.0, 25.0]      # alternativa: longitudes explícitas

[data]
sampler = "uniform"           # "uniform" o "limited" (por defecto "uniform")
# limits = [[-1.0, 1.0], [0.0, 2.5]]   # para "limited": [mínimo, máximo] por articulación
n_train = 8000
n_val = 1000
n_test = 1000
noise = 0.0                   # desvío del ruido en las puntas de train y val (cm)

[reach]
n_targets = 200
starts = "random"             # "random" (uniforme) o "zero"
record = [0, 100, 1000, 10000]   # pasos registrados; se corren max(record) pasos

[metrics]
tolerance = 0.1               # cm, usada por "success"
forward = ["rmse", "median_error"]
reach = ["success", "median_error"]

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

**Columnas de métricas.** Las métricas directas aparecen como `forward.<métrica>`. Las de
alcance aparecen una vez por paso registrado, como `reach.<métrica>@<paso>`.

**Métricas disponibles** (`planar_arm/metrics.py`): `rmse`, `mean_error`, `median_error`,
`p90_error`, `max_error` y `success`. `success` es la fracción de errores menores o iguales
que `tolerance`.

## Modelos

Los parámetros de cada tabla `[models.<nombre>]` son los argumentos de la clase. Un nombre
mal escrito da `TypeError`.

| `type` | Qué es | Alcance | Parámetros (valor por defecto) |
|---|---|---|---|
| `pc` | red PC: `layers` bloques Linear → PCLayer → Tanh, y una Linear de salida | relaja ángulos y latentes con los pesos fijos y el objetivo fijado en la salida | `hidden` 32, `layers` 2, `input` "cos_sin", `epochs` 60, `batch_size` 128, `keep_best` true, `T` 10, `lr_x` 0.05, `lr_w` 1e-3, `reach_lr_q` 0.05, `reach_lr_z` 0.05 |
| `mlp` | la misma red sin PCLayers, entrenada por backprop (Adam) | descenso de gradiente sobre los ángulos a través de la red | `hidden` 32, `layers` 2, `input` "cos_sin", `epochs` 60, `batch_size` 128, `keep_best` true, `lr` 1e-3, `reach_lr_q` 0.05 |
| `nearest` | tabla del conjunto de entrenamiento | salta a la postura de train cuya punta está más cerca del objetivo | — |
| `exact` | la cinemática verdadera (error directo cero) | descenso de gradiente sobre la cinemática exacta: cota superior del alcance por gradiente | `reach_lr_q` 0.05 |

## Convenciones

- **Unidades.** Las longitudes están en cm. Los ángulos están en radianes y son relativos:
  la articulación i gira respecto del segmento i−1. La base está en el origen.
- **Escala.** Por dentro, los modelos trabajan con el brazo reescalado a longitud total 2:
  dividen las puntas por `scale = sum(lengths) / 2`. Así, los errores y gradientes que ven,
  y por lo tanto los buenos hiperparámetros, no dependen del tamaño del brazo. Las
  predicciones, los errores, `tolerance` y `noise` siguen en cm. Con `total_length = 2`,
  `scale` es 1 y no cambia nada.
- **Entrada de las redes.** `input = "cos_sin"` entrega `[cos q, sin q]` (2N valores) y
  `input = "angles"` entrega q.
- **Entrenamiento PC.** Usa `PCTrainer` con sus valores por defecto: en cada lote los
  latentes se actualizan en los `T` pasos (SGD, `lr_x`) y los pesos una vez, en el último
  (Adam, `lr_w`). Es la convención del grid anterior.
- **Energía.** La energía de salida es `0.5·‖ŷ − y‖²`, sumada sobre el lote.
- **Selección del modelo.** Con `keep_best = true` se conserva la época de menor RMSE de
  validación, incluida la época 0. Con `false`, la última.
- **Semillas.** Con la semilla `s`, los datos usan `s`, la inicialización y el orden de los
  lotes usan `s`, y los objetivos e inicios del alcance usan `s + 1`. El muestreador
  `uniform` reproduce los datos de `nd_pc` y del grid anterior.
- **Alcance en lote.** Todos los objetivos alcanzan a la vez, en un lote. Como la energía es
  una suma por muestra, cada objetivo evoluciona como si estuviera solo.

## Extender

**Un modelo nuevo.** Se escribe una subclase de `Model` (`planar_arm/models/base.py`) con
`fit`, `predict` y `reach`, y se registra en `MODELS`. Conviene dividir las puntas por
`self.scale` antes de aprender (ver Convenciones). Para una red de torch conviene partir
de `TorchModel` (`torch_utils.py`), que ya trae el bucle de entrenamiento con la escala, la
selección por validación, `predict` y `save`: alcanza con definir `train_batch` y `reach`. Ver `mlp.py`
como ejemplo corto.

**Otra forma de muestrear posturas.** Se escribe `f(rng, n, n_joints, **opciones)` en
`planar_arm/data.py` y se registra en `SAMPLERS`. Las claves extra de `[data]` llegan como
opciones (como `limits` en `limited`).

**Una métrica.** Se escribe `f(errors, tolerance) -> float` en `planar_arm/metrics.py` y se
registra en `METRICS`. Después se la nombra en `[metrics]`.

## Relación con el grid anterior

`configs/grid_pc.toml` repite el barrido de `notebooks/planar_arm_grid_pc.ipynb` (tag
`pre-benchmark`): 108 corridas, semilla 42, la última época. Para
`n_joints=2, hidden=32, lr_x=0.05, T=10`, la curva de validación coincide con la del grid
anterior con diferencias menores a 1e-7.
