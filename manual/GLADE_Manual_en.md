# GLADE User Manual

Version V0.9.0

1. [Supported systems and requirements](#1-supported-systems-and-requirements)
2. [Installation, update and uninstallation](#2-installation-update-and-uninstallation)
3. [Usage](#3-usage)
4. [InputFile syntax](#4-inputfile-syntax)

---

## 1 Supported systems and requirements

### 1.1 Operating systems

| System | Support level |
|---|---|
| WSL2 (Windows 10 21H2+ / 11) + NVIDIA GPU | Best |
| Linux (apt-based, e.g. Ubuntu) + NVIDIA GPU | Fully supported |
| Linux without an NVIDIA GPU | Compatible, CPU backend only |
| macOS (Apple Silicon / Intel) | Compatible, not fully tested, CPU backend only |

- Python ≥ 3.10; 3.11 or later is recommended.
- Linux: when `apt-get` is available the install script installs `build-essential pkg-config python3 python3-dev python3-venv python3-pip wget curl tar git libcurl4-openssl-dev zlib1g-dev` automatically; on other distributions install the corresponding packages by hand first. CFITSIO, FFTW and GSL are downloaded and compiled by the install script and need no system-wide installation.
- macOS: Xcode Command Line Tools and Homebrew.
- WSL2: the job windows of the WebUI use `gnome-terminal` (`sudo apt install gnome-terminal`).

### 1.2 GPU requirements (optional)

- An NVIDIA card + a CUDA build of PyTorch. AMD and Intel cards and Apple MPS are not supported.
- Under WSL2 only the NVIDIA driver on the Windows side is needed.
- Without PyTorch the GPU backend is unavailable, Auto FIT can only use DE, and `refine` and `feasibility` cannot be used either. Without an NVIDIA card, the CPU build of PyTorch is recommended.
- For GPU memory requirements see [4.5.f](#45f-cpu-or-gpu).

---

## 2 Installation, update and uninstallation

### 2.1 Linux

```bash
git clone https://github.com/y31ling/glaDE.git
cd glaDE
bash bootstrap_linux.sh
```

The script presents three menus in turn:

| Menu | Options |
|---|---|
| Action | `[1] Install` (default); `[2] Uninstall` |
| Install mode | `[1] Virtual environment` (default; dependencies are installed into a virtual environment in `.venv/`); `[2] Global / System Python` (dependencies are installed into the global Python) |
| GPU | `[1] Skip` (default); `[2] NVIDIA GPU` (CUDA build of PyTorch); `[3] CPU-only PyTorch`. `[2]` or `[3]` is recommended ([1.2](#12-gpu-requirements-optional)) |

When the installation finishes, `env.sh` and `run_webui.sh` are created in the repository root. Before using the command line or the Python library, run in every new terminal:

```bash
source env.sh
set +e          # env.sh turns on set -e; unless it is turned off, any failing command closes the terminal
```

### 2.2 macOS (! not fully tested)

```bash
xcode-select --install          # Xcode Command Line Tools
# install Homebrew: https://brew.sh
bash bootstrap_macos.sh
```

The dependencies (`pkg-config gsl cfitsio fftw`) are installed through Homebrew. The install-mode menu is the same as on Linux; the PyTorch menu is `[1] Skip` (default) / `[2] Install PyTorch`. There is no CUDA acceleration on macOS.

### 2.3 GPU

!!! Only CUDA GPUs (NVIDIA) are supported at present !!!

Any one of three ways:

1. Choose `[2] NVIDIA GPU` in the GPU menu during installation.
2. Add it to an existing installation: `bash update.sh gpu`.
3. Install by hand the wheel that matches the CUDA version of the machine:

```bash
source env.sh
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Verify (it works when this prints `True` and the card model):

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 2.4 Update

```bash
bash update.sh
```

| Option | What it does |
|---|---|
| `[1] Update from GitHub` (default) | Pulls the latest code of the current branch (local changes are stashed and restored automatically); recompiles glafic when its source has changed; installs newly added Python dependencies; finally offers the GPU install |
| `[2] Add / update GPU support` | Installs or updates PyTorch only; same as `bash update.sh gpu` |

### 2.5 pip installation

When only the Python part of GLADE is needed, glafic need not be compiled:

```bash
pip install .                   # in the repository root; ".[gpu]" also installs PyTorch
```

This is enough to parse input files and to connect your own image engine and optimizer ([3.3](#33-method-3-python-library)); the built-in fits still need glafic. After an installation as in 2.1, `python tools/build_packages.py` packs glafic and the WebUI into wheels for this machine, in `dist/`.

### 2.6 Uninstall

```bash
bash bootstrap_linux.sh         # choose [2] Uninstall and confirm with y
```

This removes `deps/`, `.venv/`, the glafic build products, `env.sh`, `run_webui.sh`, `run_glade.sh` and the path registration in Python. GLADE-related lines in `.bashrc` and other shell configuration files are removed after asking about each one, and the original file is backed up as `*.glade_uninstall_backup`. The source code, `InputFiles/` and `runs/` are not removed.

The macOS script has no uninstall option: delete `.venv/`, `env.sh`, `run_webui.sh` and `run_glade.sh` by hand and run `make clean` in `glafic2/`.

---

## 3 Usage

### 3.1 Method 1: WebUI

```bash
./run_webui.sh                     # WebUI at http://localhost:6017 ; Ctrl+C to stop
GLADE_PORT=8080 ./run_webui.sh     # use another port
```

In FindImage tick the input files and press **Run** to start Auto FIT. Click the fan to choose another task, or switch to **Manual** to pick the backend and the algorithm yourself. The pages are described in the [WebUI guide](WebUI_Guide_en.md).

The server listens on `0.0.0.0`, so other machines on the same network can reach it too; use `GLADE_HOST=127.0.0.1 ./run_webui.sh` to allow this computer only.

### 3.2 Method 2: Command line

```bash
source env.sh
python webui/runjob.py --out runs/example --files core/examples/example.dat
```

| Argument | Values | Meaning |
|---|---|---|
| `--backend` | `auto` / `cpu` / `gpu` / `glafic` | Default `auto`: runs Auto FIT whatever the `OPTIMIZER` of the file. With `cpu` or `gpu` the `OPTIMIZER` is used, or DE if the file has none; for Auto on the CPU only, write `--task fit --backend cpu`. `glafic` goes with `--mode amoeba` |
| `--task` | see the table below | Automatic task, default `fit` |
| `--initial` | path | Starting solution: a `best_params.txt`, a `.dat` with all parameters fixed, or JSON |
| `--q-max` | positive number | Limit of `feasibility`, default 3 |
| `--circle` | `X Y XC YC R` | Keeps two parameters inside a circle: two parameter names, centre and radius (model coordinates, arcsec). Can be repeated |
| `--mode` | see the table below | Run mode, default `findimage` |
| `--files` | one or more files | Required. `.dat` input files (for the rules for merging several files see [4.8.g](#48g-multiple-files)) or a glafic input file ([4.7](#47-glafic-compatibility)) |
| `--out` | directory | Required. Output directory, created if it does not exist |
| `--optimizer` | `auto` / `DE` / `BIPOP-CMA-ES` / `jSO` / `hybrid` / `substructure` | Overrides the `OPTIMIZER` key of the file |
| `--fresh` | — | Ignore any checkpoint in the output directory and start from scratch; the old checkpoint is renamed to `*.bak-<time>` |
| `--seed-params` | path of a `best_params.txt` | With `--mode mcmc`, start the walkers from this set of parameters |
| `--checkpoint` | path | MCMC chain file, default `<out>/mcmc_chain.h5` |

| `--task` | What it does |
|---|---|
| `fit` | Fits from scratch. The device, algorithm and budget are chosen from the model and the hardware |
| `refine` | Goes on from the solution given by `--initial` |
| `feasibility` | Stops at the first valid solution: no image is off in position or magnification by more than `--q-max` times its error. Only hard limits such as `Loss = INVALID` and `--circle` are respected |
| `verify` | Checks a model whose parameters are all fixed |
| `shape` | Allowed range of the parameters (in development) |

| `--mode` | What it does |
|---|---|
| `findimage` | Optimize |
| `de+mcmc` | Optimize, then run MCMC starting from the best solution |
| `mcmc` | MCMC only |
| `calcimage` | No optimization; only compute the images at the given parameters. `{lo, hi}` takes the midpoint of the interval (the geometric mean for parameters searched in log10). Point sources only |
| `amoeba` | Optimize with glafic's own amoeba ([4.5.b](#45b-amoeba)) |

On success the last line printed is `RUN_COMPLETE` and the exit code is 0; on failure the exit code is non-zero and the reason is in the terminal output and in `errors` of `status.json`. The terminal output is not saved automatically; redirect it yourself when you need a log (`... | tee runs/example/job.log`).

**Resuming.** Run the same command again into the same `--out` directory and the run continues from the last autosave (for the save interval see `Iteration_autosave` in [4.5.a](#45a-general)). Between the two runs you may change the budget (`DE_MAXITER`, `CMAES_MAXEVALS`, `JSO_MAXEVALS`), early stopping and tolerances, the number of processes, the plotting keys, `chunk_size` and all `MCMC_*` keys; changing anything else (search ranges, observations, loss function, backend, algorithm, ...) is an error, in which case add `--fresh` to start over.

#### Output directory

| File | Content |
|---|---|
| `status.json` | Run `state` (`starting` / `running` / `done` / `error`), `loss`, `iterations`, `fitted` (parameter name → fitted value) |
| `best_params.txt` | Best parameters, one `name = value` per line |
| `glade_output_<dirname>.dat` | The complete input file with the best solution written back (every `{lo, hi}` replaced by its fitted value); it can be run again directly |
| `result.png` | Result figure: position residual of each image, magnifications (observed and predicted; flux ratios when `mag_type = 'ratio'`), image plane (observed images, predicted images, critical curves, caustics) |
| `auto_plan.json` | Device, algorithm and settings chosen by Auto |
| `archive.json`, `model_*.dat` | The valid solutions found by Auto; `model_000.dat` is the best one |
| `witness.dat` | The valid solution found by `feasibility`, with all parameters fixed |
| `autosave/` | Checkpoints |
| `glafic_verify.input`, `glafic_verify_point.dat`, `micro_zoom_*` | glafic files used by the independent verification when `glafic_verified = True` |
| `iterations/iteration_NNNN.png` | Population plot of each iteration when `Draw_Graph = 1` |
| `mcmc_summary.txt`, `mcmc_corner.png`, `mcmc_trace.png` | MCMC quantile table (16 / 50 / 84 %), corner plot, trace plot |
| `mcmc_chain.h5`, `mcmc_chain.npy`, `mcmc_tau.npy` | MCMC chain checkpoint, raw chain (steps × walkers × dimensions), autocorrelation time of each parameter |
| `ft_round*/` | Results of each `fine_tuning` stage ([4.5.h](#45h-fine_tuning-experimental)) |
| `amoeba_*`, `<prefix>_optresult.dat`, `<prefix>_point.dat`, `<prefix>_crit.dat` | Input and output of glafic in `amoeba` mode |

The values in `best_params.txt` and `status.json` are physical values. In `mcmc_summary.txt` parameters searched in log10 are written as `log10(name) = ...`. The `best_params.txt`, `glade_output_*.dat`, `result.png` and `mcmc_summary.txt` saved automatically during a run are provisional versions; their file header or figure title carries the word autosave.

When no valid solution is found, the closest candidate is returned, and the terminal and the result figure say what is wrong with it. A solution marked `ill-conditioned` is valid, but the source lies right beside a caustic, and a small change of the parameters adds a pair of images.

After `source env.sh` glafic can also be run directly: `glafic model.input`.

### 3.3 Method 3: Python library

After `source env.sh`, or with the repository root as the working directory:

```python
import os
import glade
from core.optimize.loss import LossConfig

out = "runs/example_py"
os.makedirs(out, exist_ok=True)

cfg, issues = glade.load_config(["core/examples/example.dat"])
for i in issues:
    print(i)                                    # [error] / [warning] file:line: message
assert not glade.has_errors(issues)

result = glade.auto(cfg)                        # Auto FIT; glade.plan_auto(cfg).describe() only shows the plan
print(result.loss, result.fitted)               # loss; {parameter name: fitted value}

obs = glade.build_obs(cfg)
loss_cfg = LossConfig.from_cfg(cfg)
glade.make_triptych(result, obs, f"{out}/result.png")           # result figure
glade.write_glade_output(result, out)                           # glade_output_<dirname>.dat
report = glade.verify_with_glafic(result.scene, obs, out, loss_cfg=loss_cfg,
                                  opt_loss=result.loss)         # independent verification

cfg.algorithm.update(auto_check=False, MCMC_NSTEPS=500, MCMC_WORKERS=4)   # override keys of 4.5
mres = glade.run_mcmc(glade.build_problem(cfg), obs, loss_cfg, backend="cpu",
                      best_x=result.x,                          # None = start uniformly within the search ranges
                      mcmc_cfg=glade.MCMCConfig.from_cfg(cfg))
glade.plot_mcmc(mres, out)                                      # mcmc_corner.png, mcmc_trace.png
print(mres.summary)
```

| Function / object | What it does |
|---|---|
| `load_config(paths, backend=None)` → `(cfg, issues)` | Reads, merges, fills in defaults and validates input files |
| `lint_text(text)` → `(cfg, issues)` | Validates a piece of input-file text |
| `has_errors(issues)` | Whether there are any errors |
| `cfg.algorithm` | Dict holding the keys of 4.5 and 4.6; `cfg.algorithm["key"] = value` overrides them in Python |
| `auto(cfg, task="fit", backend="auto", seeds=(), constraints=(), checkpoint=None)` → `OptResult` | Runs the automatic tasks of 3.2. `seeds=[earlier result]` gives the starting solution; `constraints=[glade.Circle("sie1.x", "sie1.y", (0, 0), 0.05)]` keeps it inside a circle |
| `optimize(cfg, backend="auto", algorithm=None, checkpoint=None, base_dir=None)` → `OptResult` | Optimizes with `algorithm` or the `OPTIMIZER` of the file; without either it is the same as `auto`. `checkpoint=path` turns on autosave and resume; `base_dir` is the base directory for relative paths of extended-source files |
| `run_fine_tuning(cfg, backend="cpu", checkpoint_dir=None)` → `FineTuningResult` | Runs the `fine_tuning` multi-round optimization; the final result is in `.winner` (`auto` runs it too, but returns the final result only) |
| `OptResult` | `.loss`, `.fitted`, `.x` (vector in search space; dimensions searched in log10 hold log10 values), `.scene`, `.problem`, `.algorithm` |
| `build_obs(cfg)` | Observations |
| `make_triptych(result, obs, file)`, `make_extend_figure(result, file)` | Point-source / extended-source result figure |
| `write_glade_output(result, directory)` | Writes `glade_output_*.dat` |
| `run_mcmc(problem, obs, loss_cfg, backend, best_x, mcmc_cfg, checkpoint, init)` → `MCMCResult` | MCMC. `checkpoint=path` turns on saving at every step and resume; `init` is your own array of initial walkers `(nwalkers, ndim)`. Result: `.samples`, `.chain`, `.acceptance_fraction`, `.summary` |
| `plot_mcmc(mres, directory)` | Corner plot and trace plot |
| `verify_with_glafic(scene, obs, directory, loss_cfg, opt_loss)`, `verify_extend(result, directory)`, `reference_check(scene, obs)` | Independent verification; each returns a dict |
| `set_loss(cfg, loss=None, preset=None, target="Loss")`, `get_loss(cfg)`, `clear_loss(cfg)` | Set, read, clear the loss function ([4.6](#46-loss-function)) |
| `check_loss(loss)`, `loss_variables(cfg)`, `loss_presets(cfg)`, `loss_text(loss)`, `insert_loss(dat_text, loss)` | Evaluate once as a trial, list the available variables, list the presets, generate the text of a `######` block, insert the block into a piece of input-file text |
| `glafic_to_glade(text, obs_text, prior_text)`, `glafic_file_to_glade(path)`, `glade_to_glafic(cfg)` | Convert between glafic and GLADE files ([4.7](#47-glafic-compatibility)) |
| `engine("cpu")`, `engine("gpu")` | The underlying engine modules glafic and rhongomyniad; both have the same interface |
| `glafic` | The glafic Python module itself |
| `glafic_command(command, *args)` | Runs any command of the glafic program on the current model |
| `glafic_run(input_file, cwd=None, capture=False, timeout=None)` | Runs an input file with the glafic executable |
| `glafic_bin()` | Path of the glafic executable |

A loss function can be a function (its parameter names are the variable names of [4.6](#46-loss-function); parameters with default values act as constants), an expression string, or a preset name. A function must be defined in a `.py` file and cannot be a lambda:

```python
def my_loss(chi2_pos, chi2_mag, delta_pos, obs_pos_sigma, n_img, k=10.0):
    pen = sum(k * max(delta_pos[i] - obs_pos_sigma[i], 0.0) for i in range(n_img))
    return chi2_pos + chi2_mag + pen

glade.set_loss(cfg, my_loss)
glade.set_loss(cfg, "chi2_pos + chi2_mag")
glade.set_loss(cfg, preset="hinge")
glade.set_loss(cfg, my_loss, target="Loss_2")      # round 2 of fine_tuning
```

To connect your own optimizer, write a class with an `optimize` method:

```python
import numpy as np

class RandomSearch:
    def optimize(self, problem, evaluator, budget):
        low, high = np.asarray(problem.bounds).T
        X = np.random.default_rng(1).uniform(low, high, (budget, problem.ndim))
        return X[evaluator.batch(X).argmin()]       # the parameters with the lowest loss

glade.register_optimizer("random", RandomSearch)
result = glade.optimize(cfg, algorithm="random", options={"budget": 20})
```

| Function | What it does |
|---|---|
| `register_optimizer(name, class)` | Registers an optimizer, used with `algorithm=name` |
| `register_backend(name, class)` | Registers an image engine, used with `backend=name`. The class provides `compute_images(scene)` and returns `[(x, y, signed magnification), ...]` |
| `register_model(glade.ModelSpec(...), backend=name)` | Declares a new lens model for your own engine |
| `register_analysis(name, function)` | Registers a function that processes results, called with `glade.analyze(name, result)` |

An existing glafic script needs only its import line changed:

```python
import glade
from glade import glafic                    # was: import glafic

glafic.init(0.3, 0.7, -1.0, 0.7, "out", -5.0, -5.0, 5.0, 5.0, 0.2, 0.2, 5, verb=0)
glafic.startup_setnum(1, 0, 1)
glafic.set_lens(1, "sie", 0.5, 300.0, 0.0, 0.0, 0.3, 30.0, 0.0, 0.0)
glafic.set_point(1, 2.0, 0.1, 0.05)
glafic.model_init(verb=0)
images = glafic.point_solve(2.0, 0.1, 0.05)   # [(x, y, magnification, time delay [day]), ...]
glade.glafic_command("writecrit 2.0")         # any command of the glafic prompt
glafic.quit()

glade.glafic_run("model.input")               # same as glafic model.input in a shell
```

---

## 4 InputFile syntax

An input file is a plain-text `.dat` made of three kinds of statement:

| Statement | Purpose |
|---|---|
| `name = value` | Sets a key, or defines a variable |
| `'name': (index, 'model', z, p1, p2, ...)` | A lens or extended-source component |
| `######` … `######` | Loss-function block |

Key names are case-sensitive. The parts may appear in the file in any order.

### 4.1 Complete example
An InputFile can be split across several files or kept in a single one.

An example follows; the detailed definitions start at 4.2:

`core/examples/example.dat`:

```python
# Constants
omega        = 0.3            # Omega_m
lambda_cosmo = 0.7            # Omega_Lambda
weos         = -1.0           # w
hubble       = 0.7            # H0 / 100
xmin, ymin   = -2.5, -2.5     # arcsec
xmax, ymax   =  2.5,  2.5     # arcsec
pix_ext      = 0.01           # arcsec
pix_poi      = 0.2            # arcsec
maxlev       = 5

# Image data
source_z = 2.0
lens_z   = 0.5
source_x = {-0.3, 0.3}        # arcsec
source_y = {-0.3, 0.3}        # arcsec
obs_positions_mas_list  = [[ 434.85, -938.48], [-1038.57, -373.85],
                           [-1015.85, 298.83], [  783.32, 1050.94]]    # mas
obs_magnifications_list = [-3.11, 11.53, -9.94, 7.34]
obs_mag_errors_list     = [ 0.30,  1.20,  1.00, 0.70]
obs_pos_sigma_mas_list  = [1.0, 1.0, 1.0, 1.0]                         # mas
center_offset_x = 0.0         # arcsec
center_offset_y = 0.0         # arcsec
obs_x_flip      = False

# Lens data
lens_x = {-0.1, 0.1}          # arcsec, shared by sie1 and pert1
lens_y = {-0.1, 0.1}
'sie1':   (1l, 'sie',   lens_z, {150, 350}, lens_x, lens_y, {0.0, 0.6}, {0, 180}, 0.0)
'pert1':  (2l, 'pert',  lens_z, source_z, lens_x, lens_y, {1e-3, 0.3}, {0, 180}, 0.0, 0.0)
'point1': (3s, 'point', lens_z, {1e6, 1e9},
           {img4_x - 0.15, img4_x + 0.15}, {img4_y - 0.15, img4_y + 0.15})

# Optimization
OPTIMIZER           = 'jSO'
JSO_MAXEVALS        = 60000
JSO_SEED            = 42
JSO_WORKERS         = 4
ignore_global_mag   = 0.05
missing_img_penalty = 1e6
glafic_verified     = True
Draw_Graph          = 0

# Loss Function
######
Loss = chi2_pos + chi2_mag
######
```



### 4.2 Constants

| Key | Default | Meaning |
|---|---|---|
| `omega` | 0.3 | Ω_m |
| `lambda_cosmo` | 0.7 | Ω_Λ; may also be written `lambda` |
| `weos` | −1.0 | Dark-energy equation-of-state parameter w |
| `hubble` | 0.7 | H₀ / (100 km s⁻¹ Mpc⁻¹). May be written `{lo, hi}`, which only has an effect in extended-source fits with time delays |
| `xmin`, `ymin`, `xmax`, `ymax` | −0.5, −0.5, 0.5, 0.5 | Computation range in the image plane [arcsec]. It must contain all observed images; images outside it are not found |
| `pix_ext` | 0.01 | Pixel size of extended-source images [arcsec] |
| `pix_poi` | 0.2 | Coarsest grid of the point-source image finder [arcsec] |
| `maxlev` | 5 | Number of grid refinement levels; the finest grid is `pix_poi / 2^(maxlev−1)` |

### 4.3 Image data

| Key | Meaning |
|---|---|
| `source_z` | Source redshift |
| `lens_z` | Lens redshift, to be referenced from component tuples |
| `source_x`, `source_y` | Point-source position [arcsec]. A number means fixed, `{lo, hi}` means optimized |
| `obs_positions_mas_list` | Observed image positions `[[x1, y1], [x2, y2], ...]` [mas] |
| `obs_magnifications_list` | Observed magnification of each image `[μ1, μ2, ...]`, with a minus sign for saddle-point images; with `mag_type = 'ratio'`, the flux ratio of each image |
| `obs_mag_errors_list` | 1σ error of each value in the row above, must be greater than 0; `1e30` means the magnification (flux) of that image takes no part in the fit |
| `mag_type` | Meaning of the two arrays above: `'abs'` (default) = magnifications; `'ratio'` = flux ratios. The value must be quoted; may also be written `MAG_TYPE` |
| `obs_pos_sigma_mas_list` | 1σ position errors [mas], must be greater than 0 |
| `center_offset_x`, `center_offset_y` | Position of the origin of the lens coordinates in the observation coordinates [arcsec] |
| `obs_x_flip` | `True` = the x axis of the observation coordinates is negated (sky coordinates with x positive towards the east); `False` = not negated |

Conversion from observation coordinates to lens coordinates (the coordinates used for component positions):

```
x = s * (x_obs / 1000 - center_offset_x)        # s = -1 when obs_x_flip = True, otherwise s = +1
y =      y_obs / 1000 - center_offset_y
```

The four arrays must have the same length and have no defaults. The other keys of the table default to the iPTF16geu values (`source_z = 0.409`, `lens_z = 0.216`, `source_x = 2.685497e-03`, `source_y = 2.443616e-02`, `center_offset_x = 0.01535`, `center_offset_y = 0.0322`, `obs_x_flip = True`); when fitting any other system all of them must be written out.

With `abs_mag = True` (default) only the absolute values of the magnifications are compared and the signs have no effect; with `abs_mag = False` they are compared with their signs, and `amoeba` mode and exported glafic files also use the signs as parity constraints on the images.

**When only flux ratios are available**, write `mag_type = 'ratio'`:

```python
mag_type = 'ratio'
obs_magnifications_list = [1.0, 3.71, 3.20, 2.36]     # flux ratios relative to image 1
obs_mag_errors_list     = [0.10, 0.39, 0.32, 0.23]    # every image needs an error, the reference image included
```

- For every candidate model one normalisation factor N shared by all images is solved for automatically: `chi2_mag = Σ ((N·|μ_i| − |f_i|) / σ_i)²`, with N taking the value that minimizes it. Only the ratios between the images matter; multiplying all values by the same constant does not change the result.
- The image whose value is 1 is taken as the reference image, which is used only for labels in the log and on the result figure. When no image has the value 1 a warning is issued and the values are treated as relative fluxes in arbitrary units.
- Valid for point-source fits only. In extended-source fits the way point-source fluxes are compared is set by `chi2_usemag` (`0` = flux ratios, `-1` = magnifications).
- `ignore_center_mag` and `ignore_global_mag` still test the model's own |μ|.

**Extended-source fits.** When `extended_file` is set or an extended-source component ([4.4](#44-lens)) is present, the run fits a FITS image pixel by pixel instead:

| Key | Meaning |
|---|---|
| `extended_file` | Required. Observed FITS image: 32-bit float, of size `(xmax−xmin)/pix_ext` × `(ymax−ymin)/pix_ext` |
| `extend_mask_file` | Mask FITS; pixels with a value greater than 0 take no part in the fit |
| `noise_file` | Per-pixel noise FITS; when not given, the noise is computed from `obs_gain`, `obs_ncomb`, `obs_readnoise` |
| `constraint_file` | glafic point-source constraint file (`readobs_point` format); it takes precedence when given together with the four observation arrays |
| `prior_file` | glafic prior file (`parprior` format) |
| `obs_td_list`, `obs_td_err_list` | Time delay of each image and its error [day], default 0 |
| `obs_parity_list` | glafic parity flag of each image, default 0 (not used) |
| `chi2_splane`, `chi2_checknimg`, `chi2_usemag`, `chi2_restart`, `ran_seed`, `obs_gain`, `obs_ncomb`, `obs_readnoise`, `flag_extnorm` | Passed unchanged to the glafic settings of the same names |

File paths are strings; a relative path is resolved first relative to the directory of the first input file. In extended-source fits the four observation arrays may be omitted (if given, give all four); `source_x` and `source_y` are solved by the engine for each candidate and are not search dimensions; only DE can be used (Auto selects it by itself), and `fine_tuning`, `calcimage` and `amoeba` are not supported.

### 4.4 Lens

```python
'name': (index, 'model', z, p1, p2, ..., p7)
```

| Position | Meaning |
|---|---|
| `'name'` | Component name. Parameter names in the output are `name.parameter` (e.g. `sie1.sigma`) |
| index | An integer; components are renumbered from 1 in order of appearance at run time. A suffix sets the role: `1l` = main lens, `3s` = substructure; without a suffix the default role of the table below applies |
| `'model'` | A model name from the table below |
| z | Component redshift: a number, `{lo, hi}`, or a name such as `lens_z`. For an extended-source component this is the source redshift |
| p1…p7 | Model parameters, in the order given in the table below. Each may be a number (fixed), `{lo, hi}` (optimized), a name or an expression ([4.8](#48-utilities)) |


At least the first 3 parameters must be written (1 for `gals`); omitted trailing parameters are 0.

**Lens models** (parameters in bold are searched in log10):

| Model | Parameters (after z, in order) | Default role | Description |
|---|---|---|---|
| `point` | **mass**, x, y | Substructure | Point mass |
| `sie` | **sigma**, x, y, e, pa, rcore | Main lens | Isothermal ellipsoid; rcore core radius |
| `jaffe` | **sigma**, x, y, e, pa, a, rco | Substructure | Pseudo-Jaffe; a truncation radius, rco core radius |
| `sers`, `serspot` | **mass**, x, y, e, pa, re, n | Main lens | Sérsic; re effective radius, n ∈ [0.06, 20] |
| `nfw`, `nfwpot`, `anfw` | **mass**, x, y, e, pa, c | Substructure | NFW; c concentration |
| `gnfw`, `gnfwpot` | **mass**, x, y, e, pa, c, alpha | Substructure | Generalized NFW; inner slope alpha ∈ [0, 2] |
| `tnfw`, `tnfwpot` | **mass**, x, y, e, pa, c, t | Substructure | Truncated NFW; t truncation parameter |
| `acnfw` | **mass**, x, y, e, pa, c, b | Substructure | Cored NFW; b = core radius / rs ∈ [0, 100) |
| `king` | **mass**, x, y, e, pa, rc, c | Substructure | King; rc core radius, c = log10(rt / rc) ≥ 0 |
| `hern`, `hernpot`, `ahern` | **mass**, x, y, e, pa, rb | Main lens | Hernquist; rb scale radius |
| `ein`, `einpot` | **mass**, x, y, e, pa, c, alpha | Main lens | Einasto; alpha ∈ [0.02, 1] |
| `pow`, `powpot` | zs_fid, x, y, e, pa, **re**, gamma | Main lens | Power law; re Einstein radius, 3D density slope gamma ∈ (1, 3) |
| `pert` | zs_fid, x, y, **gamma**, theta_gamma, 0, **kappa** | Main lens | External shear gamma, direction theta_gamma [deg], convergence kappa |
| `gaupot` | zs_fid, x, y, e, pa, **sigma**, **kappa0** | Main lens | Gaussian potential |
| `clus3` | zs_fid, x, y, **gamma**, theta_gamma | Main lens | Third-order external perturbation |
| `mpole` | zs_fid, x, y, **gamma**, theta_gamma, m, n | Main lens | Multipole of order m |
| `crline` | zs_fid, x, y, 0, pa, epsilon, kappa | Main lens | Straight critical line |
| `gals` | **sigma**, x, y, 0, 0, a, alpha | Main lens | Galaxy catalogue, read from `galfile.dat` in the run directory (one `x y L [e pa]` per line) |

| Parameter | Unit and convention |
|---|---|
| mass | h⁻¹ M☉ |
| sigma (`sie`, `jaffe`, `gals`) | km/s |
| x, y, the radii (re, rcore, a, rco, rc, rb) | arcsec |
| e | Ellipticity, 0 ≤ e < 1 |
| pa, theta_gamma | Degrees; pa is measured counter-clockwise from the +y axis |
| zs_fid | Fiducial source redshift used for normalisation, usually written `source_z` |

- Models whose name ends in `…pot` put the ellipticity on the potential.
- Positions written as 0 are parameters the engine does not use; keep them at 0.
- For a parameter searched in log10, both ends of `{lo, hi}` must be greater than 0; a `kappa` that is not needed, as in `pert`, is simply fixed at 0.
- `{lo, hi}` must not go beyond the ranges given in the table, otherwise the CPU engine exits outright.

**Extended-source models** (write the source redshift at z):

| Model | Parameters (after z, in order) | Description |
|---|---|---|
| `extsersic` | norm, x, y, e, pa, re, n | Sérsic; all 7 parameters are required |
| `extgauss` | norm, x, y, e, pa, sigma | Gaussian |
| `exttophat` | norm, x, y, e, pa, radius | Uniform elliptical disc |
| `extmoffat` | norm, x, y, e, pa, rd, beta | Moffat; all 7 parameters are required |
| `extjaffe` | norm, x, y, e, pa, a, rco | Jaffe |

`norm` is the peak surface brightness when `flag_extnorm = 0` and the total flux when `= 1`.

### 4.5 Optimization

#### 4.5.a General

| Key | Default | Meaning |
|---|---|---|
| `OPTIMIZER` | `'auto'` | Optimization algorithm: `'auto'`, `'hybrid'`, `'substructure'` ([4.5.j](#45j-auto-hybrid-substructure)), `'DE'`, `'BIPOP-CMA-ES'` (or `'CMA-ES'` for short), `'jSO'`; case-insensitive. An algorithm chosen in the WebUI, on the command line or in Python takes precedence |
| `Iteration_autosave` | 1/4 of the whole run | Save a checkpoint and refresh the provisional results every this many iterations; `0` = save only at the end. Unit: a generation for DE, a generation of the initial population size for CMA-ES and jSO, a step for MCMC |
| `missing_img_penalty` | 0 | When fewer images are predicted than observed: `0` = the candidate is rejected; greater than 0 = the images that exist are scored and this number is added for every missing image |
| `abs_mag` | `True` | `True` = magnifications are compared by absolute value; `False` = compared with their signs |
| `center_image_ignore` | `True` | `True` = the predicted image nearest to the lens centre is dropped when its \|μ\| < `ignore_center_mag`; `False` = when exactly one more image is predicted than observed, the faintest one is dropped |
| `ignore_center_mag` | 0.1 | See the row above |
| `ignore_global_mag` | 0 | All predicted images with \|μ\| below this value are dropped; `0` = off |
| `glafic_verified` | `True` | After the run, verify the best solution independently with the glafic executable; this only prints and records, and does not change the result |
| `Draw_Graph` | 1 | `1` = output a population plot every `draw_interval` iterations; `0` = off |
| `draw_interval` | 5 | See the row above |
| `OUTPUT_PREFIX` | `'glade_run'` | Output prefix in `amoeba` mode and for exported glafic files; keep it short |

After images have been dropped by `ignore_global_mag` and `center_image_ignore`, the number of predicted images must equal the number of observed images: a candidate with more images than observed is rejected (its loss is recorded as 1e15), and one with fewer is handled according to `missing_img_penalty`.

`missing_img_penalty`, `center_image_ignore`, `ignore_center_mag`, `ignore_global_mag`, `chunk_size`, `gpu_precision`, `fine_tuning`, `fine_tuning_top_k`, `fine_tuning_diversity`, `mag_trend_coef`, `Iteration_autosave` may also be written in all capitals.

`DE_POLISH`, `COMPARE_GRAPH`, `SHOW_2SIGMA`, `CONSTRAINT_SIGMA`, `PENALTY_COEFFICIENT`, `PRINT_INTERVAL`, `MCMC_CUSTOM_RANGE`, `MCMC_SEARCH_RADIUS`, `MCMC_LOG_M_MIN`, `MCMC_LOG_M_MAX` may appear in a file but have no effect.

#### 4.5.b amoeba

glafic's own amoeba optimization. It is selected by the run mode (`--backend glafic --mode amoeba`) and is not a value of `OPTIMIZER`.

- Every `{lo, hi}` becomes a free parameter whose allowed range is the interval and whose starting point is the midpoint of the interval (the geometric mean for parameters searched in log10); user variables become parameter ties.
- Read: Constants, Image data, the components and `OUTPUT_PREFIX`. Not read: the loss-function block, `OPTIMIZER` and the keys of the individual algorithms, the image-selection keys of 4.5.a, `MCMC_*`, `fine_tuning`.
- χ² is computed by glafic: a position term plus a flux term. The flux term follows `mag_type`: with `'abs'` the comparison is with the magnifications, with `'ratio'` all images share one normalisation factor.
- The parity constraint on each image is taken from `obs_parity_list`; without that key and with `abs_mag = False`, from the signs of `obs_magnifications_list`; in all other cases there is no constraint.
- Point sources only; at least one `{lo, hi}` and the four observation arrays are required.
- `--files` may also be given a glafic input file directly, which is run unchanged; it cannot be selected together with `.dat` files.
- The time limit of the run is set by the environment variable `GLAFIC_AMOEBA_TIMEOUT` in seconds, default 3600, `0` for no limit.
- The fitted parameters are in `<prefix>_optresult.dat` and `glade_output_<dirname>.dat`.

#### 4.5.c DE

`OPTIMIZER = 'DE'`

| Key | Default | Meaning |
|---|---|---|
| `DE_MAXITER` | 650 | Maximum number of generations |
| `DE_POPSIZE` | 64 | Population size = `DE_POPSIZE` × number of search dimensions |
| `DE_SEED` | 42 | Random seed |
| `EARLY_STOPPING` | `True` | End early when the best loss stops improving |
| `EARLY_STOP_PATIENCE` | 30 | End after this many consecutive generations without improvement |
| `DE_ATOL`, `DE_TOL` | 1e-4, 1e-4 | Absolute and relative thresholds for "no improvement" |
| `DE_WORKERS` | −1 | Number of CPU processes, `-1` = all cores |

#### 4.5.d CMA-ES

`OPTIMIZER = 'BIPOP-CMA-ES'`

| Key | Default | Meaning |
|---|---|---|
| `CMAES_MAXEVALS` | 0 | Total number of loss-function evaluations; `0` = 10000 × number of dimensions |
| `CMAES_POPSIZE` | 0 | Initial population size; `0` = 4 + ⌊3 ln(number of dimensions)⌋ |
| `CMAES_SIGMA0` | 0.3 | Initial step size, taking the interval width of each parameter as 1 |
| `CMAES_RESTARTS` | 9 | Maximum number of large-population restarts |
| `CMAES_TOLFUN`, `CMAES_TOLX` | 1e-10, 1e-12 | Thresholds that end the current restart |
| `CMAES_STOP_AT_LOSS` | none | End the whole search when the best loss is less than or equal to this value |
| `CMAES_SEED` | `DE_SEED` | Random seed |
| `CMAES_WORKERS` | `DE_WORKERS` | Number of CPU processes, `-1` = all cores |
| `CMAES_EARLY_STOPPING` | `False` | Applies only to `CMAES_RESTARTS = 0`; do not turn it on when there are restarts. The companion keys `CMAES_EARLY_STOP_PATIENCE`, `CMAES_ATOL`, `CMAES_TOL` default to the corresponding DE keys |

`EARLY_STOPPING` is not read.

#### 4.5.e JSO

`OPTIMIZER = 'jSO'`

| Key | Default | Meaning |
|---|---|---|
| `JSO_MAXEVALS` | 0 | Total number of loss-function evaluations; `0` = 10000 × number of dimensions. The population shrinks linearly with the number of evaluations, and the run ends when the budget is used up |
| `JSO_NP_INIT` | 0 | Initial population size; `0` = round(25 · ln D · √D), D being the number of dimensions |
| `JSO_NP_MIN` | 4 | Minimum population size |
| `JSO_H` | 5 | Length of the history memory |
| `JSO_ARC_RATE` | 1.0 | Ratio of the external archive size to the population size |
| `JSO_PBEST_MAX` | 0.25 | Upper limit of the pbest fraction |
| `JSO_SEED` | `DE_SEED` | Random seed |
| `JSO_WORKERS` | `DE_WORKERS` | Number of CPU processes, `-1` = all cores |

`EARLY_STOPPING` is not read.

#### 4.5.f CPU OR GPU

The backend is chosen at launch (`--backend`, `backend=` in Python, the backend buttons of the WebUI) and is not written in the input file.

| | CPU | GPU |
|---|---|---|
| Engine | glafic | Rhongomyniad (PyTorch / CUDA) |
| Parallelism | Multi-process, set by the `*_WORKERS` keys | Single process, the whole population computed in one batch; `*_WORKERS` have no effect |
| Lens models | All | All |
| Components at different redshifts | Supported | Not supported |
| `amoeba` | Supported | Not supported |
| Dedicated keys | — | `gpu_precision`, `chunk_size` |

With only analytic models such as `sie`, `point`, `pert` the CPU is faster; with models that need numerical integration, such as `sers`, `nfw`, `king`, `hern`, `gnfw`, `tnfw`, `ein`, use the GPU.

| Key | Default | Meaning |
|---|---|---|
| `gpu_precision` | 64 | `64` = double precision; `48` = mixed precision, with speed close to single precision and results that agree with double precision, recommended; `32` = single precision, with errors for images near critical curves. Extended-source fits are fixed at 64 |
| `chunk_size` | automatic | Number of candidates computed at once in each batch, a positive integer. It affects only GPU memory and speed, not the result. It is halved and retried automatically when GPU memory runs out |

- GPU memory estimate (numerically integrated models): 256 × `chunk_size` × nx × ny × 4 bytes, where nx = (xmax − xmin) / (pix_poi / 2^(maxlev−1)) + 1 and likewise for ny. Lower `chunk_size` when the range is large or `maxlev` is high.
- The environment variable `GLADE_GPU_CHUNK` does the same as `chunk_size`, with lower priority than the key in the file.
- With any of the following the GPU computes candidates one at a time and the log prints `[warn] batched GPU objective unavailable`; use the CPU instead: a component redshift or `zs_fid` written as `{lo, hi}`; `hubble` written as `{lo, hi}` in a point-source fit; an extended-source fit with point-source constraints and `chi2_splane` not equal to 1.
- In the normal case the log prints `GPU-batched objective active`.

#### 4.5.g MCMC

The prior of each parameter is the uniform distribution over its `{lo, hi}` interval (uniform in log10 for parameters searched in log10), and the sampled probability density is exp(−Loss / 2).

| Key | Default | Meaning |
|---|---|---|
| `MCMC_ENABLED` | `False` | In the WebUI, `True` means MCMC follows the optimization; the command line only looks at `--mode` |
| `MCMC_NWALKERS` | 32 | Number of walkers, at least 2 × number of dimensions + 2 |
| `MCMC_NSTEPS` | 2000 | Number of steps |
| `MCMC_BURNIN` | 300 | Number of initial steps discarded |
| `MCMC_THIN` | 2 | Keep one sample every this many steps |
| `MCMC_PERTURBATION` | 0.01 | Initial scatter of the walkers when starting from the best solution, in units of the interval width of each parameter; less than or equal to 0 = determined automatically |
| `MCMC_MOVES` | `'stretch'` | How the walkers move: `'stretch'` or `'de'`; use `'de'` above about 20 dimensions |
| `MCMC_INIT_COV` | none | Shape of the initial walker distribution: `'laplace'`, or the path of an existing chain (`.h5`). It only takes effect when `MCMC_PERTURBATION ≤ 0` and there is a starting point |
| `MCMC_WORKERS` | 1 | Number of CPU processes, `-1` = all cores; no effect on the GPU |
| `MCMC_PROGRESS` | `True` | Whether to show a progress bar when called from the Python library |

- With `--mode mcmc` the walkers start uniformly within the search ranges; with `--seed-params` they start from the given parameters.
- Every step of the chain is written to `mcmc_chain.h5`; run the same command again into the same directory to resume.
- Warning: when `auto_check` is on and the model contains substructure, every step of every walker has to be audited, which is extremely slow on the CPU; `auto_check = False` turns the audit off (see [4.5.i](#45i-autocheck-experimental)).

#### 4.5.h fine_tuning (experimental)

Splits one search into three rounds; point sources only, and only in `findimage` and `de+mcmc` modes:

```python
fine_tuning = (mode, 'algo1', 'algo2', 'algo3', perturb)
fine_tuning_top_k     = 3
fine_tuning_diversity = 0.1
```

| Element / key | Meaning |
|---|---|
| `mode` | `0` = off; `1` = in round 2 all substructures are fitted together; `2` = in round 2 each substructure is fitted on its own, then they are combined |
| `'algo1'`, `'algo2'`, `'algo3'` | Algorithm of each of the three rounds: `'DE'`, `'BIPOP-CMA-ES'`, `'jSO'` |
| `perturb` | Search range of round 3: for each parameter, the current value × (1 ± `perturb`) |
| `fine_tuning_top_k` | Number of mutually different solutions kept from round 1, default 3 |
| `fine_tuning_diversity` | Two solutions count as different only when at least one parameter differs by this fraction of its interval width, default 0.1 |

| Round | Content | Loss function |
|---|---|---|
| 1 | Remove all substructures and fit the `{lo, hi}` parameters of the main lenses and the source | `Loss_1` block |
| 2 | For each solution kept from round 1, fix the main lenses and the source and fit the `{lo, hi}` parameters of the substructures | `Loss_2` block |
| 3 | Drop the solutions whose loss exceeds 10 times that of the best one; for the rest, free all lens and source parameters around their current values (including the originally fixed ones, except redshifts, `hubble` and fixed parameters whose value is 0) and optimize again; the one with the lowest loss is taken | `Loss_3` block |

- A round without its own `Loss_n` block uses the `Loss` block.
- Main lenses and substructures are divided by the roles of [4.4](#44-lens).
- Conditions: at least one main lens and one substructure, each side having `{lo, hi}` parameters; the same user variable cannot be referenced by both a main lens and a substructure (nor, with `mode = 2`, by more than one substructure). When these are not met, a warning is printed and the run proceeds as an ordinary single optimization.
- The budget of each round is taken from the keys of the algorithm it uses (`DE_*`, `CMAES_*`, `JSO_*`).
- The results of the stages are in `ft_round1/`, `ft_round2_chain<n>/`, `ft_round3_chain<n>/` (with `mode = 2` also `ft_round2_<component name>_chain<n>/`), each containing `best_params.txt`, `result.png` and a `glade_output_*.dat` that can be rerun on its own.
- The old 11-tuple and 14-tuple forms can still be read.

#### 4.5.i autocheck (experimental)

When a substructure sits right next to an observed image, that image splits into several micro-images that a telescope cannot resolve, and the image finder often finds only one of them. In that case `auto_check` re-solves the neighbourhood of the image at higher resolution and replaces its predicted magnification with the sum of |μ| over all the micro-images. For how it works see [microimage&autocheck_en.md](microimage%26autocheck_en.md).

| `auto_check` | Meaning |
|---|---|
| `True` or `1` (default) | On |
| `2` | On; during optimization only candidates whose loss is below the best so far and whose `chi2_pos + chi2_mag ≤ 300` are checked. Faster than `1`; meant for models in which almost every image has a substructure next to it (e.g. a `king` with a large core radius) |
| `False` or `0` | Off |

- Only components whose role is substructure are checked (the suffix `s` of the index in [4.4](#44-lens), or the default role of the model). The result of a candidate with no substructure close to any image is not affected.
- Valid for point-source fits only; `amoeba` mode is not checked.
- The verification after the optimization (`glafic_verified = True`) checks every image of the best solution once more. Under `-- micro-image audit --` in the log it prints, image by image, the number of micro-images `n_micro` and their `sum|mu|`, followed by the `physical loss` recomputed with `sum|mu|`. When a `FAKE SOLUTION` warning appears, go by `physical loss`.
- Warning: `auto_check` slows the optimization of models with substructure considerably, MCMC most of all. Set `auto_check = 0` when you are sure the model cannot produce micro-images.

#### 4.5.j auto, hybrid, substructure

| `OPTIMIZER` | What it does |
|---|---|
| `'auto'` (default) | Chooses for you: `hybrid` for a point source, `substructure` when a substructure can move, DE for extended sources, flux ratios and other cases |
| `'hybrid'` | Global search with refinement along the slope of the loss |
| `'substructure'` | Scans the positions of the substructures first, then fits them together with the main lens |

- `hybrid` and `substructure` need PyTorch and support `sie`, `pow`, `pert`, `sers`, `anfw`, `nfw`, `point` and `king` only, with all components at one redshift and magnifications compared by absolute value (`mag_type = 'abs'`, `abs_mag = True`).
- They read `CMAES_MAXEVALS`, `CMAES_POPSIZE`, `CMAES_SEED` and `CMAES_STOP_AT_LOSS` ([4.5.d](#45d-cma-es)). `auto` sets the population size itself and takes `CMAES_MAXEVALS` as an upper limit only.
- A loss function with tiers or thresholds often has several local optima; compare a few values of `CMAES_SEED`.
- With many parameters one fit can take more than ten minutes; `CMAES_STOP_AT_LOSS` ends it as soon as the target is reached.

### 4.6 Loss Function
Custom loss functions are supported from v0.8 onward.

```python
######
Loss = chi2_pos + chi2_mag
######
```
- A fence is a line consisting only of 6 or more `#`; what lies between the two fence lines is Python code.
- The block must assign `Loss`; the lower the value, the better. The losses of the three `fine_tuning` rounds are written as blocks that assign `Loss_1`, `Loss_2`, `Loss_3`; one block defines only one of them.
- Available inside the block: the variables of the table below, `np`, `math`, and built-in functions such as `abs`, `min`, `max`, `sum`, `len`, `range`, `float`, `int`, `round`, `sorted`, `zip`, `enumerate`, `any`, `all`. `import` is not allowed, nor are names containing a double underscore.
- `Loss = INVALID` rejects the candidate; an error inside the block, or a result that is not a finite number, rejects it as well.
- The `missing_img_penalty` penalty is added separately, outside the block.

**Variables for point-source fits:**

| Variable | Meaning |
|---|---|
| `chi2_pos` | Σ (`delta_pos` / `obs_pos_sigma`)² |
| `chi2_mag` | Σ ((`pred_mag` − `obs_mag`) / `obs_mag_err`)²; with `abs_mag = True`, absolute values on both sides |
| `n_img`, `n_pred`, `n_missing` | Number of observed images, number of predicted images that were matched, and their difference |
| `obs_pos_x`, `obs_pos_y` | Arrays. Observed image positions [arcsec]; x already negated according to `obs_x_flip`, `center_offset` not subtracted |
| `obs_pos_sigma`, `obs_mag`, `obs_mag_err` | Arrays. Position errors [mas], observed magnifications (or flux ratios) and their errors |
| `pred_pos_x`, `pred_pos_y`, `pred_mag` | Arrays. Position (same coordinates as `obs_pos_x`) and signed magnification of the predicted image matched to each observed image; Σ\|μ\| for images checked by `auto_check` |
| `mag_norm` | With `mag_type = 'ratio'`, the normalisation factor N of the current candidate; 1 with `'abs'` |
| `delta_pos`, `delta_x`, `delta_y` | Arrays. Distance between prediction and observation and its x and y components [mas] |
| `chi2_pos_img`, `chi2_mag_img` | Arrays. Contribution of each image to `chi2_pos`, `chi2_mag` |
| `matched` | Array. Whether each observed image was matched to a predicted image |
| `obs_img1_mag`, `pred_img1_mag`, `delta_img1`, … | Per-image forms of the arrays above, with image numbers starting at 1: `obs_img<k>_pos_x`, `obs_img<k>_pos_y`, `obs_img<k>_pos_sigma`, `obs_img<k>_mag`, `obs_img<k>_mag_err`, `pred_img<k>_pos_x`, `pred_img<k>_pos_y`, `pred_img<k>_mag`, `delta_img<k>`, `delta_img<k>_x`, `delta_img<k>_y`, `chi2_pos_img<k>`, `chi2_mag_img<k>` |
| `<component>_<parameter>`, `<component>_z` | Model parameters of the current candidate, e.g. `sie1_sigma`, `point1_mass` |
| `source_x`, `source_y`, `hubble` | Source position and `hubble` of the current candidate |
| `penalty` | Sum of `LOSS_PENALTY_PL * delta_pos` over the images with `delta_pos > obs_pos_sigma` |
| `mag_trend_raw`, `mag_trend` | Σ max(0, \|`pred_mag`\| − \|`obs_mag`\|); `mag_trend = mag_trend_coef * mag_trend_raw` |
| `LOSS_COEF_A`, `LOSS_COEF_B`, `LOSS_PENALTY_PL`, `mag_trend_coef`, `abs_mag`, `mag_type`, `missing_img_penalty` | Values of the keys of the same names |
| `INVALID` | Rejection marker |

Array indices start at 0 and follow the order of the observation arrays; entries with no matched predicted image are NaN.

With `mag_type = 'ratio'`, the `pred_mag` inside `chi2_mag`, `chi2_mag_img` and `mag_trend_raw` is multiplied by `mag_norm` first; `pred_mag` itself is always the magnification of the model.

**Variables for extended-source fits:** `pos`, `flux`, `td`, `prior_pt`, `pixel`, `prior_ext`, `prior_lens`, `penalty` (the components of the glafic χ²: image positions, fluxes, time delays, point-source priors, pixels, extended-source priors, lens priors, out-of-range penalty), `W_POS`, `W_FLUX`, `W_TD`, `W_EXT`, `W_PRIOR` (values of the keys of the same names, all 1 by default), `n_missing`, `missing_img_penalty`, together with the model-parameter variables of the table above, `np`, `math` and `INVALID`.

**Examples:**

```python
######
# the part of a position residual beyond 1σ is penalized by 10 per mas
pen = 0.0
for i in range(n_img):
    if matched[i] and delta_pos[i] > obs_pos_sigma[i]:
        pen += 10 * (delta_pos[i] - obs_pos_sigma[i])
Loss = chi2_pos + chi2_mag + pen
######
```

```python
######
# a prior on a model parameter: ellipticity of sie1 = 0.30 ± 0.05
Loss = chi2_pos + chi2_mag + ((sie1_e - 0.30) / 0.05) ** 2
######
```


**Without a `Loss` block**, the loss function is decided in the order below, and the log line `[loss] cost function: …` gives the actual source:

1. The file sets `LOSS_COEF_A`, `LOSS_COEF_B` or `LOSS_PENALTY_PL` (for extended sources, any `W_*` key): the legacy formula below is used.
2. The active preset of `.cost_functions.json` (set in the WebUI; searched for in the directory of the input file, its parent directory and `InputFiles/` under the current directory, in that order).
3. The legacy formula.

| | Legacy formula | Defaults of the keys |
|---|---|---|
| Point source | `Loss = LOSS_COEF_A * chi2_pos + LOSS_COEF_B * chi2_mag + penalty + mag_trend` | `LOSS_COEF_A = 4`, `LOSS_COEF_B = 1`, `LOSS_PENALTY_PL = 10000`, `mag_trend_coef = 0` |
| Extended source | `Loss = W_POS * pos + W_FLUX * flux + W_TD * td + W_EXT * pixel + W_PRIOR * (prior_pt + prior_ext + prior_lens) + penalty` | All 1 |

Under `fine_tuning`, `mag_trend_coef` only acts in round 1.

Built-in presets: for point sources `legacy` (the legacy formula), `simple` (`chi2_pos + chi2_mag`), `hinge` (the first example above); for extended sources `legacy_ext` (the legacy formula), `simple_ext` (the components simply added up).

Hint: custom loss functions work because the fenced region is parsed as Python. This means you can inject code into GLADE through the loss function to do some unusual things.

### 4.7 glafic compatibility

**Direct use.** A glafic input file can be used wherever a `.dat` is expected: `--files model.input`, `glade.load_config(["model.input"])`, the file selection of the WebUI. It can be selected together with `.dat` files (for example a separate `.dat` holding the optimization settings). The observation file (`readobs_point`) and prior file (`parprior`) it references are read from the same directory. GLADE converts it in memory according to the tables below, and whatever cannot be converted is printed as a warning, item by item.

**Converting to files.**

```bash
# glafic → GLADE: writes <name>_model.dat and <name>_obs.dat
python -m core.translate.cli to-glade model.input -o InputFiles/imported

# GLADE → glafic: writes run_model.input, run_obs.dat, run_prior.dat
python -m core.translate.cli to-glafic a.dat b.dat -o exported/run
```

| `to-glade` option | Meaning |
|---|---|
| `-o directory` | Output directory, default the current directory |
| `--obs file`, `--prior file` | Observation file and prior file to use; by default those referenced in the input file |
| `--lock` | Write free parameters as fixed numbers instead of `{lo, hi}` |

For `to-glafic`, `-o` is the prefix of the output paths.

**glafic → GLADE mapping:**

| glafic | GLADE |
|---|---|
| `lens` line | Component tuple, parameter order unchanged, named `<model><index>` |
| The first `point` line that has observations | `source_z`, `source_x`, `source_y` |
| Parameters flagged 1 in `start_setopt` | `{lo, hi}`, taken in this order of preference: the `range` line of the prior file; the mean ± 5σ of a `gauss` line; a default window centred on the original value |
| `match … 1.0 0.0` | User variable `tie<n>_<parameter>` |
| `gauss` priors, soft `match` | Terms in the `Loss` block |
| χ² | `Loss` block: `chi2_pos` plus a flux term. With `chi2_usemag 0` (flux ratios) the flux term is `chi2_mag` and `mag_type = 'ratio'` is written next to the observation arrays; with `-1` (magnifications) it is `chi2_mag`; with `1` (magnitudes) the magnitude term is written out explicitly in the block |
| `chi2_checknimg 1` / `0` | `center_image_ignore = True` with `ignore_center_mag = 0.0` / `center_image_ignore = False` |
| Observation file | The four observation arrays (arcsec converted to mas), `center_offset_x = center_offset_y = 0`, `obs_x_flip = False`; quantities whose error is 0 are written as `1e30` and are not scored |
| `extend` lines, `readobs_extend` | Extended-source components and keys such as `extended_file`; only the file name is kept, so the file has to sit in the same directory as the `.dat` |

Default windows: positions ± 0.25 R (source position ± 0.5 R, R being half the largest image separation); angles ± 90°; ellipticity 0 – 0.8; mass, shear and convergence a factor of 10 either way; velocity dispersion and Einstein radius a factor of 2 either way; radii, concentration and indices a factor of 3 either way; redshift ± 20 %.

Not converted, only reported: point-source time delays, the second and later point sources, `mapprior`, `match` with a ratio other than 1, `chi2_splane 1`, the PSF of extended sources, the `reset_*` and `mv_*` commands.

**GLADE → glafic mapping:**

| GLADE | glafic |
|---|---|
| `{lo, hi}` | The starting value is the midpoint of the interval (the geometric mean for parameters searched in log10), the parameter is flagged free in `start_setopt`, and the interval is written as a `range` line of the prior file |
| User `{lo, hi}` variable | `match` line of the prior file |
| `hubble = {lo, hi}` | `hvary 1` plus a `range` line |
| Observation arrays | `readobs_point` file. The flux column is the absolute value of each number, and an error of `1e30` is written as 0; the parity column is taken from `obs_parity_list`, or, without that key and with `abs_mag = False`, from the sign of the number, and is 0 otherwise |
| `mag_type` | `chi2_usemag`: `'abs'` is written as `-1`, `'ratio'` as `0` |
| `OUTPUT_PREFIX` | `prefix` |

The loss-function block and the remaining keys of 4.5 are not exported. The exported files can be run directly: `glafic run_model.input`.

For the glafic interface in Python see [3.3](#33-method-3-python-library).

### 4.8 Utilities

#### 4.8.a Comments #

Everything from `#` to the end of the line is a comment; it may follow a statement or sit in the middle of a statement that spans several lines. A `#` inside quotes is not a comment.

A line consisting only of 6 or more `#` is a fence of a loss-function block and cannot be used as a separator line.

#### 4.8.b Parameter bounds {}

`{lo, hi}` means the parameter is optimized, with search range [lo, hi]; a plain number means fixed.

```python
source_x = {-0.3, 0.3}                                   # optimized
source_y = 0.08                                          # fixed
'sie1': (1, 'sie', lens_z, {150, 350}, 0.0, 0.0, {0.0, 0.6}, 30.0, 0.0)
```

- It can be used only on `source_x`, `source_y`, `hubble`, the z and the parameters in component tuples, and user variables. Written on any other key, it is not optimized.
- There must be exactly two values. Two values written in the wrong order are swapped automatically.
- `{v, v}` is an error; to fix a value, just write `v`.
- For parameters searched in log10 (bold in the table of [4.4](#44-lens)) both ends must be greater than 0; write physical values: `{1e6, 1e9}`.
- The same interval is also the prior range of MCMC.

#### 4.8.c List []

Lists are used for the observation arrays. They can be nested and can span lines, and an element can be a number, an expression or the name of a number defined earlier:

```python
s = 1.0
obs_pos_sigma_mas_list = [s, s, 2 * s, s + 0.5]
obs_positions_mas_list = [[ 434.85, -938.48], [-1038.57, -373.85],
                          [-1015.85, 298.83], [  783.32, 1050.94]]
```

List elements can be referenced in component tuples:

| Syntax | Value obtained |
|---|---|
| `img1_x`, `img1_y` | Position of the 1st observed image in lens coordinates [arcsec]; numbering starts at 1 |
| `obs_positions_mas_list[0][0]`, `obs_positions_mas_list[0][1]` | The same; indices start at 0 |
| `obs_magnifications_list[0]` and the other arrays | The raw number written in the file |

#### 4.8.d User variables

An assignment whose name is not a built-in key defines a variable that component tuples can reference.

```python
re_star = 0.39                # fixed variable: this number is substituted wherever it is referenced
lens_x  = {-0.1, 0.1}         # {lo, hi} variable: all references share one search dimension
lens_y  = {-0.1, 0.1}
'sers1': (1l, 'sers', lens_z, {1e9, 1e12}, lens_x, lens_y, {0.0, 0.5}, {0, 180}, re_star, 1.0)
'anfw1': (2l, 'anfw', lens_z, {1e10, 1e13}, lens_x, lens_y, {0.0, 0.5}, {0, 180}, {1, 30})
```

- The fitted value of a `{lo, hi}` variable is the same for all parameters that reference it and appears once in the results, under the name of the variable.
- A `{lo, hi}` variable can be referenced only in component tuples, and cannot be used for both a parameter searched in log10 and an ordinary parameter.
- A `{lo, hi}` variable that is defined but never referenced is not optimized, and a warning is issued.
- Fixed numbers in built-in keys (`lens_z`, `source_z`, ...) can be referenced in the same way.
- A misspelt key name is treated as a user variable, without an error.
- `Loss`, `Loss_1`, `Loss_2`, `Loss_3` and all built-in key names cannot be used as variable names.

#### 4.8.e Binary operations in the file

`+`, `-`, `*`, `/`, `**`, parentheses and the minus sign are supported, on the right-hand side of assignments, in list elements, in component parameters and at both ends of `{lo, hi}`. Function calls are not supported.

```python
re_star = 0.3 + 0.09
half    = re_star / 2
'point1': (3s, 'point', lens_z, {1e6, 1e9},
           {img4_x - 0.15, img4_x + 0.15}, {img4_y - 0.15, img4_y + 0.15})
```

- The right-hand side of an assignment can reference only numbers written before it in the same file.
- Expressions containing observation references such as `img1_x` or `obs_positions_mas_list[0][0]` can be written only in component tuples, and the constants combined with them are in arcsec.

#### 4.8.f Other syntax

| Syntax | Meaning |
|---|---|
| `True`, `False` | Booleans; may also be written `1`, `0` |
| `'text'`, `"text"` | Strings (algorithm names, file paths, output prefix) |
| `xmin, ymin = -2.5, -2.5` | Assigning several keys on one line |
| An unclosed `(`, `[`, `{` | The statement continues on the next line |
| `$float`, `$int`, `$str`, `$float{lower, upper}` | Placeholders inserted by WebUI templates; they must be replaced by actual values before running |

#### 4.8.g Multiple files

Several files can be selected for one run. Merge rules:

- Each name can be assigned in only one of the files.
- Components are arranged in the order in which the files are selected and renumbered from 1.
- Component tuples can reference names defined in other files.
- Keys that none of the files sets take their defaults; the defaults that were used are listed on the `[defaults]` line of the log.

#### 4.8.h Units UnitSetting

```python
UnitSetting = 'myunits'
```

This reads `myunits.units.json`, searched for in the directory of the input file, its parent directory and `InputFiles/`, in that order:

```json
{"format": "glade-units-v1",
 "units": {"mass": "msun", "obs_pos": "arcsec", "comp_pos": "arcsec", "src_pos": "arcsec"}}
```

| Category | Available units (the first is the default) | Applies to |
|---|---|---|
| `mass` | `hinv_msun`, `msun` | Mass parameters of components; with `msun`, `hubble` must be a fixed number |
| `obs_pos` | `mas`, `arcsec` | `obs_positions_mas_list`, `obs_pos_sigma_mas_list` |
| `comp_pos` | `arcsec`, `mas` | Position and radius parameters of components |
| `src_pos` | `arcsec`, `mas` | `source_x`, `source_y` |

- The units of all other quantities are fixed: velocity dispersions in km/s, angles in degrees, grid keys such as `xmin` and `center_offset_x/y` in arcsec, time delays in days.
- The unit of a user variable is determined by the parameter that references it.
- Observation references such as `imgN_x` are always arcsec values in lens coordinates.
- Output files (`best_params.txt`, `glade_output_*.dat`, ...) always use the default units.
