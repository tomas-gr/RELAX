# RELAX

Repositorio del proyecto de grado **RELAX** (Redes de Energía Libre para el
Aprendizaje eXploratorio): implementación de redes neuronales basadas en
codificación predictiva (*predictive coding*) e inferencia activa.

## Structure

```
RELAX/
├── environment.yml                  # conda environment (Python + all libraries)
├── third_party/
│   ├── PredictiveCoding/            # Bogacz-group PC library (git submodule, our fork)
│   └── MIMo/                        # Multimodal Infant Model simulator (git submodule, our fork)
├── mimo_bench/                      # benchmark of PC networks on MIMo's arm (docs/mimo_bench.md)
├── tutorial_free_energy_network/    # exercises from Bogacz's free-energy tutorial
└── scripts/                         # helper scripts
```

## Setup

### 1. Clone (including the submodules)

```bash
git clone --recurse-submodules git@github.com:tomas-gr/RELAX.git
cd RELAX
```

If you already cloned without `--recurse-submodules`, `third_party/PredictiveCoding`
and `third_party/MIMo` will be empty. Fill them with:

```bash
git submodule update --init
```

Run the same command after a `git pull` that changes a submodule pointer
(`git status` shows `third_party/...` as modified with *new commits*).

### 2. Create the environment

```bash
conda env create -f environment.yml
conda activate relax
```

This also installs the predictive coding library in *editable* mode, so
`import predictive_coding` works from anywhere, and edits to
`third_party/PredictiveCoding/predictive_coding/` take effect immediately.
MIMo is installed the same way (`import mimoEnv`), together with the physics
versions it needs: `mujoco==3.3.0` and `gymnasium[mujoco]==1.2.3`.

To check that MIMo works on your machine:

```bash
python -m unittest tests.test_mimo_bench -v
```

After changing `environment.yml`, update the environment with:

```bash
conda env update -f environment.yml --prune
```

### 3. Enable the notebook output filter

Notebooks are committed **without outputs** (they are large and change on every
run). Enable the filter once per clone, from the RELAX root:

```bash
git config include.path ../.gitconfig
```

From then on git strips outputs and execution counts whenever a notebook is
staged (`scripts/clear_notebook_outputs.py --stdin`, declared in `.gitattributes`
and `.gitconfig`). The notebook on disk keeps its outputs, and `git status`/`git
diff` only show changes to the code and text. Without this step, outputs get
committed again.

To also clear the outputs on disk: `python3 scripts/clear_notebook_outputs.py`.

## The predictive coding library (submodule)

`third_party/PredictiveCoding` is a **git submodule**: a separate git repository
nested inside this one. RELAX only records *which commit* of it to use.

- Our fork: <https://github.com/tomas-gr/PredictiveCoding> (remote `origin`)
- Original: <https://github.com/Bogacz-Group/PredictiveCoding> (remote `upstream`, fetch only)

Changes to the library are committed **inside** `third_party/PredictiveCoding`
and pushed to the fork. Then, in RELAX, commit the updated submodule pointer:

```bash
cd third_party/PredictiveCoding
git add <files> && git commit -m "..." && git push
cd ../..
git add third_party/PredictiveCoding && git commit -m "Update PC library"
```

To bring in new changes from the Bogacz group:

```bash
cd third_party/PredictiveCoding
git fetch upstream
git merge upstream/main
```

## The MIMo simulator (submodule)

`third_party/MIMo` works the same way as the PC library: a submodule pointing
to our fork, used by `mimo_bench/` (see `docs/mimo_bench.md`).

- Our fork: <https://github.com/tomas-gr/MIMo> (remote `origin`)
- Original: <https://github.com/trieschlab/MIMo> (remote `upstream`, fetch only)

Our changes live on the fork's **`compat-fixes`** branch (recorded in
`.gitmodules`); `v2/main` is left identical to the original. They make MIMo
work with gymnasium 1.x and current setuptools:

| File | Fix |
|---|---|
| `mimoEnv/envs/mimo_env.py` | `_initialize_simulation` returns `(model, data)`, as gymnasium 1.x expects |
| `mimoGrowth/growth.py` | `get_version` only considers `MIMo_*` model files (the Catch scene crashed) |
| `setup.py` | no `pkg_resources` and no version pins (they clashed with this environment) |
| `mimoEnv/showroom.py` | uses `env.unwrapped.dt` instead of the wrapper's `dt` |

**Pinned versions.** Keep `mujoco==3.3.0`: MuJoCo 4.x breaks MIMo's joint
lookup (`KeyError: np.int32(...)`). Some MIMo scripts not used here
(`mimoActuation/muscle_testing.py`, `mimoEnv/benchmark.py`) still read
attributes such as `env.dt` through gym wrappers and fail with gymnasium 1.x.

To change MIMo, commit inside the submodule on `compat-fixes`, push, and then
commit the new pointer in RELAX:

```bash
cd third_party/MIMo
git checkout compat-fixes
git add <files> && git commit -m "..." && git push
cd ../..
git add third_party/MIMo && git commit -m "Update MIMo"
```

To bring in new changes from the original MIMo:

```bash
cd third_party/MIMo
git fetch upstream
git merge upstream/v2/main
```
