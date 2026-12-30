# RELAX

Repositorio del proyecto de grado **RELAX** (Redes de Energía Libre para el
Aprendizaje eXploratorio): redes neuronales basadas en codificación predictiva
(*predictive coding*, PC) e inferencia activa, estudiadas sobre un brazo planar.

## Estructura

```
RELAX/
├── planar_arm/                # biblioteca del brazo planar y benchmark
│   ├── arm.py                 #   cinemática de N articulaciones (numpy y torch)
│   ├── data.py                #   datasets (ángulos, punta) y problemas de alcance
│   ├── models/                #   modelos: pc, mlp y referencias (nearest, exact)
│   ├── metrics.py             #   métricas y metas
│   ├── bench.py               #   ejecución del benchmark desde una config TOML
│   └── plots.py               #   figuras para los notebooks
├── configs/                   # configuraciones de benchmark (*.toml)
├── notebooks/                 # playground (un modelo) y results (análisis de un benchmark)
├── docs/benchmark.md          # cómo usar y extender el benchmark
├── tests/                     # python -m unittest discover -s tests
├── scripts/                   # utilidades (limpieza de salidas de notebooks)
├── third_party/PredictiveCoding/   # biblioteca PC del grupo Bogacz (submódulo, nuestro fork)
├── environment.yml            # entorno conda
├── data/, runs/               # datos y resultados (fuera de git)
└── .gitattributes, .gitconfig # filtro de salidas de notebooks (ver Instalación, paso 3)
```

## Uso rápido

```bash
conda activate relax
python -m planar_arm configs/smoke.toml        # prueba de segundos
python -m planar_arm configs/compare_n2.toml   # PC vs. backprop vs. referencias, 2 articulaciones
```

Los resultados quedan en `runs/<name>/results.csv` y se analizan con
`notebooks/results.ipynb`. Para probar un modelo a mano y ver cómo alcanza un
objetivo: `notebooks/playground.ipynb`. La referencia completa (configuración,
métricas, metas y cómo agregar modelos) está en [docs/benchmark.md](docs/benchmark.md).

## Instalación

### 1. Clonar (con el submódulo)

```bash
git clone --recurse-submodules git@github.com:tomas-gr/RELAX.git
cd RELAX
git config include.path ../.gitconfig   # quita las salidas de los notebooks al commitear (paso 3)
```

Si se clonó sin `--recurse-submodules`, `third_party/PredictiveCoding` queda vacío.
Se completa con:

```bash
git submodule update --init
```

Lo mismo después de un `git pull` que cambie el puntero del submódulo (`git status`
muestra `third_party/PredictiveCoding` modificado con *new commits*).

### 2. Crear el entorno

```bash
conda env create -f environment.yml
conda activate relax
```

La biblioteca PC se instala en modo *editable*: `import predictive_coding` funciona
desde cualquier lado y los cambios en `third_party/PredictiveCoding/predictive_coding/`
se ven sin reinstalar. Después de modificar `environment.yml`:

```bash
conda env update -f environment.yml --prune
```

### 3. Filtro de salidas de notebooks

Los notebooks se commitean **sin salidas** (son pesadas y cambian en cada
ejecución). La línea `git config` del paso 1 activa el filtro; hace falta una vez por
clon, también en clones anteriores al filtro. Desde la raíz de RELAX:

```bash
git config include.path ../.gitconfig
```

Desde entonces git quita salidas y contadores de ejecución al hacer stage de un
notebook (`scripts/clear_notebook_outputs.py --stdin`, declarado en `.gitattributes`
y `.gitconfig`). El notebook en disco conserva sus salidas, y `git status`/`git diff`
solo muestran cambios de código y texto. Sin este paso, las salidas se vuelven a
commitear. Para borrar también las salidas en disco:
`python3 scripts/clear_notebook_outputs.py`.

## La biblioteca de predictive coding (submódulo)

`third_party/PredictiveCoding` es un **submódulo de git**: un repositorio aparte dentro
de este. RELAX solo registra *qué commit* usar.

- Nuestro fork: <https://github.com/tomas-gr/PredictiveCoding> (remoto `origin`)
- Original: <https://github.com/Bogacz-Group/PredictiveCoding> (remoto `upstream`, solo lectura)

Los cambios a la biblioteca se commitean **dentro** de `third_party/PredictiveCoding` y
se suben al fork. Después, en RELAX, se commitea el nuevo puntero:

```bash
cd third_party/PredictiveCoding
git add <archivos> && git commit -m "..." && git push
cd ../..
git add third_party/PredictiveCoding && git commit -m "Actualiza la biblioteca PC"
```

Para traer cambios nuevos del grupo Bogacz:

```bash
cd third_party/PredictiveCoding
git fetch upstream
git merge upstream/main
```

## Trabajo anterior

El código y los notebooks anteriores siguen en el historial, bajo dos tags:

- `pre-benchmark`: implementaciones previas del brazo planar (PC-01/PC-02, `nd_pc.py`,
  los notebooks `planar_arm_*` y sus documentos) y el benchmark sobre MIMo (`mimo_bench/`).
- `pre-cleanup`: diagnósticos PC-02D/PC-02E, notebooks de MNIST y Fashion-MNIST y los
  ejercicios del tutorial de energía libre de Bogacz.

```bash
git checkout pre-benchmark -- planar_arm/nd_pc.py   # recuperar un archivo
git switch --detach pre-benchmark                   # recorrer el árbol anterior
```
