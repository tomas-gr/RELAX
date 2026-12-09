# Benchmark MIMo: redes PC sobre el brazo de MIMo (etapas A y B)

Banco de pruebas para comparar redes de codificación predictiva (PC) con líneas de base
sobre el brazo derecho de [MIMo](https://github.com/trieschlab/MIMo). Repite en MIMo
el esquema del brazo planar: **PC-01** (aprender el modelo directo) y **PC-02** (inferir
la postura que alcanza un objetivo). Todavía no hay inferencia activa en lazo cerrado.

## Ejecución

Desde la raíz de RELAX, con el entorno `relax` activo:

```bash
python -m mimo_bench --output runs/mimo_bench_v1                 # 4 modelos, semillas 0 1 2
python -m mimo_bench --output runs/prueba --seeds 0 --model pc --model backprop
python -m mimo_bench --output runs/pc_ancha --param pc.hidden=128 --param pc.lr_x=0.05
python -m mimo_bench --output runs/externo --model mis_modelos.lineal:Lineal
python -m unittest tests.test_mimo_bench -v
```

`--output` debe ser un directorio nuevo o vacío (nunca se pisan resultados). Con la
configuración por defecto, cada semilla tarda unos 4 minutos en CPU (Ryzen 5 7530U).
El entrenamiento PC y su relajación son la mayor parte.

## Ver los alcances en el simulador

`mimo_bench.show` reproduce en MIMo los alcances de la etapa B de una corrida ya hecha.
Para cada objetivo y modelo, MIMo parte del reposo y lleva el brazo con el PID a los
ángulos que infirió ese modelo.

```bash
# 1. Elegir objetivos: tabla del error cinemático por objetivo y modelo
python -m mimo_bench.show --run runs/mimo_bench_v1/seed_0 --list
# 2. Video MP4 (H.264; GIF si no hay ffmpeg) en runs/mimo_bench_v1/seed_0/videos/
python -m mimo_bench.show --run runs/mimo_bench_v1/seed_0 --models pc backprop nearest --targets 4 2 12
# 3. Visor interactivo de MuJoCo (rotar: arrastrar; zoom: rueda). Cerrar la ventana al final.
python -m mimo_bench.show --run runs/mimo_bench_v1/seed_0 --targets 4 --live --speed 0.5
```

Qué se ve:
- **Esfera verde semitransparente**: el objetivo. Su radio es la tolerancia de éxito
  (20 mm): si el punto magenta termina dentro, el alcance es exitoso. Es la pelota de la
  escena Reach sin colisiones. Como la cabeza de MIMo sigue a la pelota, MIMo mira el
  objetivo.
- **Punto magenta**: el punto que mide el benchmark, el origen del cuerpo `right_hand`,
  que está a la altura de la **muñeca** (no en la punta de los dedos). Queda dentro del
  antebrazo, por eso se dibuja encima de la imagen, proyectado desde 3D.
- **Leyenda final**: el error físico (dónde terminó la mano en esta simulación) y el
  error cinemático del modelo (dónde quedaría la mano con la postura exacta). Si el
  cinemático es chico y el físico grande, el modelo eligió bien la postura, pero el PID no
  pudo llegar desde el reposo: el brazo se traba contra el cuerpo (p. ej. el objetivo
  12 de la semilla 0, detrás de la cabeza). No es un error del modelo.

Los errores físicos de la reproducción pueden diferir ~1 mm de `metrics.json`: el estado
interno de los actuadores de MIMo depende de lo que se simuló antes.

## Instalación de MIMo

MIMo es un submódulo en `third_party/MIMo`, apuntando a nuestro fork
(`tomas-gr/MIMo`, remoto `upstream` = trieschlab, solo lectura), igual que
PredictiveCoding. `environment.yml` lo instala en modo editable y fija
`mujoco==3.3.0` y `gymnasium[mujoco]==1.2.3`: **MuJoCo 4.x rompe MIMo**.

El fork corrige cuatro problemas del MIMo original (commit `040b0ae`), todos por el
salto a gymnasium 1.x o por setuptools nuevo:

1. `mimoEnv/envs/mimo_env.py`: con gymnasium ≥ 1.0, `_initialize_simulation` debe
   devolver `(model, data)`; el original no lo hacía y ningún entorno arrancaba.
2. `mimoGrowth/growth.py`: la detección de versión v1/v2 fallaba con escenas que
   incluyen un `meta` propio (p. ej. Catch). Ahora mira solo los archivos `MIMo_*`.
3. `setup.py`: usaba `pkg_resources` (eliminado en setuptools ≥ 81) y fijaba versiones
   exactas incompatibles con nuestro entorno. Ahora lee `requirements.txt` sin fijar
   versiones; las versiones críticas las fija `environment.yml`.
4. `mimoEnv/showroom.py`: `env.dt` → `env.unwrapped.dt`. En gymnasium 1.x los
   wrappers ya no reenvían atributos. Los scripts de calibración de MIMo
   (`mimoActuation/muscle_testing.py`, `mimoEnv/benchmark.py`) usan el mismo patrón y
   probablemente sigan rotos; el benchmark no los usa.

Verificado en Fedora 43 / Wayland: los 5 entornos de ejemplo corren sin ventana
(`MUJOCO_GL=egl`) y el visor interactivo (`python mimoEnv/showroom.py` dentro de
`third_party/MIMo`) abre ventana.

## Cómo se comunica con MIMo

`mimo_bench/arm.py` (`MimoArm`) es el único módulo que toca MIMo:

- Crea el entorno gymnasium `MIMoReach-v0`: MIMo sentado, **gravedad cero**, solo el
  brazo derecho actuado (8 actuadores), la cabeza sigue a una pelota flotante.
- Usa 4 articulaciones (`ARM4`): hombro horizontal, abducción y rotación interna del
  hombro, y codo. Muñeca y dedos quedan en reposo. Los límites articulares salen del
  modelo MuJoCo.
- **Cinemática directa exacta** (`forward`): copia la postura de reposo en un `MjData`
  aparte, escribe los 4 ángulos y llama a `mujoco.mj_kinematics`. No avanza la física
  ni modifica la simulación. Es la "verdad" contra la que se evalúa (análogo de
  `PlanarArm.forward`).
- **Marco de referencia**: la posición de la mano (`right_hand`) se expresa en metros,
  con origen en el hombro y en el marco del `chest`, el cuerpo padre del hombro. Así
  depende solo de los 4 ángulos. Con el marco del torso inferior, la articulación
  `chest_rot` se desvía ~0.3 rad durante la simulación física y agrega ~27 mm de error
  que no tiene nada que ver con el brazo.
- **Colisiones** (`in_collision`): con `mujoco.mj_fwdPosition` se calculan los
  contactos de la postura. Es una colisión si antebrazo, mano o dedos penetran otra
  parte del cuerpo más de 2 mm. Se ignoran los contactos del brazo superior: su
  geometría se superpone con el torso por construcción (en reposo penetra 7.6 mm).
- **Alcance físico** (`reach`): desde el reposo y con la pelota alejada, un PID por
  articulación (kp = 10, kd = 0.3, ki = 50) manda acciones durante 300 pasos (3 s).
  El término integral es necesario: los actuadores de MIMo tienen resortes pasivos que
  tiran hacia el reposo, y con PD solo el codo queda ~0.06 rad corto. Se mide la
  posición real de la mano en la simulación.

Un paso del entorno son 2 pasos de MuJoCo de 5 ms (dt = 10 ms).

## Datos (etapa A)

Para cada semilla se muestrean `n_train + n_validation + n_test` = 4000 + 500 + 500
posturas, se mezclan y se reparten. Las etiquetas son las posiciones exactas de
`forward`. Los tres conjuntos vienen de la misma distribución, pero son **posturas
distintas**.

| Conjunto | Uso |
|---|---|
| train | ajustar los pesos |
| validation | elegir la mejor época (selección de modelo); nunca se entrena con él |
| test | se usa una sola vez al final: métricas de la etapa A y objetivos de la etapa B |

Muestreo (`--sampling`):
- `uniform_free` (por defecto): ángulos uniformes dentro de los límites, descartando
  posturas con colisión (se acepta ~50 %). Cubre de forma pareja todas las posturas
  físicamente posibles y tarda menos de 1 s.
- `uniform`: uniforme en todo el cubo articular, incluso con el brazo atravesando el
  cuerpo.
- `babbling`: torques aleatorios sostenidos 0.1 s, con física. Parece lo más "infantil",
  pero está muy sesgado: 25-40 % de las muestras quedan contra un límite articular, la
  abducción del hombro casi no se explora y la cobertura cambia mucho entre semillas.
  Por eso no es el valor por defecto.

Normalización (la aplica el benchmark; los modelos solo ven datos normalizados):
- ángulos → [-1, 1] lineal según los límites articulares (−1 = límite inferior);
- posiciones → estandarizadas con media y desvío **del train** (por coordenada).

Las métricas se reportan siempre desnormalizadas, en metros (los gráficos en mm).

## Modelos

Todos implementan `ForwardModel` (`mimo_bench/models/base.py`):
`fit(x, y, x_val, y_val)`, `predict(x)` y, opcionalmente, `infer(y_objetivo, x_inicial)`.

| Nombre | Qué es | Etapa B |
|---|---|---|
| `pc` | MLP 4 → 64 → 64 → 3 (tanh) con una `PCLayer` tras cada capa oculta; `PCTrainer`: T = 20 pasos, latentes con SGD (lr_x = 0.02) en los primeros 19, pesos con Adam (lr_p = 3e-3) en el último. Generaliza `planar_arm.pc01.ForwardPC`. | relajación PC: pesos fijos, se relajan latentes **y ángulos** (SGD, 30 000 pasos, tasas 0.1) con la salida anclada al objetivo, como PC-02. Con `--param pc.infer_method=input`: ablación con pasada directa + gradiente sobre la entrada. |
| `backprop` | la misma arquitectura sin `PCLayer`, con Adam (lr = 3e-3, igual que lr_p) | gradiente sobre la entrada con red fija (Adam, lr 0.05, 500 pasos) |
| `nearest` | vecino más cercano en el train (memoria, sin generalización) | ángulos del ejemplo de train cuya posición está más cerca del objetivo |
| `random` | piso: predice la posición media; en B elige ángulos al azar | ídem |

En ambos métodos de inferencia, los ángulos se parametrizan como `x = tanh(u)` y se
optimiza `u`. Así nunca salen de los límites articulares, donde el modelo no tiene
datos. Todos los modelos entrenados conservan los pesos de la época con menor MSE de
validación. Todas las inferencias parten de la postura de reposo.

### Ajuste de hiperparámetros (barrido corto, semilla 0, 20-40 épocas)

- **Entrenamiento PC**: con lr_x = 0.1 (el valor de PC-01) el entrenamiento es inestable
  (el MSE de validación se estanca en ~0.2 y en una semilla vuelve a subir). Bajar
  lr_x mejora mucho: con 0.01 el error de etapa A es prácticamente el de backprop.
  Coincide con la teoría: cuando la relajación casi no mueve los latentes, la regla de
  PC aproxima backprop. Con lr_x = 0.02 y lr_p = 3e-3: 6.7 mm de error (backprop
  con la misma tasa: 4.6 mm). Más pasos de relajación (T = 50) empeora.
- **Inferencia PC (etapa B)**: el error tiene que propagarse salida → z2 → z1 → ángulos,
  así que converge lento. Con 500 pasos no se mueve, con 3000 llega a ~90 mm, con
  10 000 a ~40 mm y con 30 000 a ~21 mm de media (mediana 12 mm, 69 % de éxito),
  comparable con la inferencia por gradiente de entrada (media 32, mediana 8, 72 %).
  Tasas de estados > 0.1 oscilan y divergen. **La relajación PC llega a un buen
  equilibrio, pero lento y con poco margen de estabilidad**: es un tema de
  investigación (precisiones, otros optimizadores, inferencia amortizada).

### Agregar un modelo

Crear una subclase de `ForwardModel` en cualquier módulo importable y pasarla como
`--model modulo:Clase`. Los hiperparámetros llegan como `**params` desde
`--param <spec>.<nombre>=<valor>`. Ver el ejemplo en el docstring de `base.py`. Para
que aparezca con un nombre corto, agregarlo a `REGISTRY` en `models/__init__.py`.

## Métricas: qué mide cada una

Todas son distancias euclídeas en metros entre posiciones de la mano (marco del pecho),
resumidas con media, mediana, percentil 90 y máximo.

### Etapa A: ¿qué tan bien predice el modelo dónde está la mano?

`stage_a`: para cada postura del **test**, `||predict(q) − forward(q)||`. Es el error del
modelo directo en posturas nunca vistas (generalización).
`relative_to_spread` divide el error medio por la distancia media de las posiciones del
test a su centro: 1.0 equivale a predecir siempre el centro, 0 es perfecto.

### Etapa B: ¿sirve el modelo para elegir una postura que alcance un objetivo?

Objetivos: las posiciones de las primeras `n_targets` = 200 posturas del test. Son
alcanzables por construcción, porque cada una proviene de una postura real sin
colisión, y ningún modelo las vio durante el entrenamiento. Todas las inferencias
parten de la postura de reposo de MIMo.

- `believed`: `||predict(q̂) − objetivo||`, o sea dónde *cree* el modelo que quedó la
  mano. Mide si la optimización convergió **según el propio modelo**. Si es grande, la
  inferencia no terminó (o se trabó en un mínimo local).
- `kinematic`: `||forward(q̂) − objetivo||`, dónde queda **realmente** la mano si el
  brazo adopta exactamente la postura inferida. Es la métrica principal de la etapa B.
  La diferencia con `believed` es el error del modelo directo en la postura elegida.
  `success_rate` es la fracción con error ≤ `success_tol` = 20 mm, del orden del
  tamaño de la mano de MIMo.
- `physical`: MIMo lleva el brazo a q̂ con el PID y se mide la mano en la simulación.
  Solo se calcula para los primeros `n_physical` = 30 objetivos (es más lento), así que
  no se compara número a número con `kinematic`, que usa 200.
- `oracle_pid`: el mismo PID llevado a la postura **verdadera** de cada objetivo. Mide
  el error que agrega el control físico por sí solo. Mediana < 1 mm, pero ~10 % de las
  posturas no se alcanzan desde el reposo (el brazo se traba contra el cuerpo en el
  camino) y quedan a 2-25 cm. Por eso, para `physical`, conviene mirar la **mediana** y
  compararla con el oráculo.
- `clipped_fraction`: fracción de inferencias fuera de [-1, 1] que el benchmark tuvo
  que recortar. Con la parametrización tanh es 0 para nuestros modelos; queda por si un
  modelo externo no respeta los límites.

`fit_seconds` e `infer_seconds` son tiempos de reloj en CPU.

### Varias semillas

Cada semilla cambia el dataset, la inicialización y el orden de los lotes.
`aggregate.json` y `summary.md` reportan media ± desvío estándar **entre semillas** de
cada métrica.

## Salida

```
runs/<nombre>/
├── summary.md            tabla resumen (media ± desvío entre semillas)
├── aggregate.json        todas las métricas agregadas
└── seed_<s>/
    ├── config.json       configuración completa
    ├── environment.json  versiones, commits de RELAX/MIMo/PC, hashes del código
    ├── dataset.npz       train/validation/test (ángulos en rad, posiciones en m)
    ├── metrics.json      métricas por modelo (+ oracle_pid)
    ├── history_<m>.json  historia de entrenamiento por época
    ├── stage_b_<m>.npz   objetivos, ángulos inferidos, posiciones creídas/reales
    ├── errors.png        errores medios de A, B cinemático y B físico
    ├── learning_curves.png
    └── stage_b_cdf.png   distribución del error de alcance
```

## Limitaciones conocidas

- Solo 4 articulaciones y solo propiocepción + posición de la mano. Tacto, visión y
  vestibular todavía no se usan.
- La posición de la mano se lee de la simulación, no de un sentido de MIMo. Es
  información privilegiada, aceptable para estas etapas.
- Con gravedad cero, las posturas son estáticamente estables. En escenas con gravedad,
  el PID necesitaría revisión.
- El PID y la inferencia no son parte de la red: la etapa B evalúa el modelo como
  "planificador de postura", no un controlador aprendido (eso sería la etapa C).
- `nearest` es muy fuerte acá: con 4000 muestras en 4 dimensiones el espacio está
  denso. Que una red le gane exige generalizar mejor que la memoria; con menos datos
  (`--n-train`) la comparación cambia.
