# GLADE: Gravitational Lensing Analysis and Differential Evolution

[MIT License](LICENSE) · Python 3.10+ · built on [glafic2](https://github.com/oguri/glafic2)

GLADE is a workbench for strong-lens modelling and substructure searches. It
wraps a modified `glafic2` CPU engine, a backend-agnostic optimizer (`core/`)
and the `Rhongomyniad` GPU lens engine behind a browser UI, a CLI and a Python
library.

> **Current release: V0.9.0.** Tick your input files and press Run: **Auto FIT**
> picks the device, the algorithm and its settings. New hybrid and substructure
> searches reach much lower losses on models with many parameters, and check
> their results against the whole image plane. GLADE can now be installed with
> pip and extended with your own optimizers and lens engines.

Changelogs: [中文](Update.txt) / [English](update_en.txt).
User manual: [English](manual/GLADE_Manual_en.md) / [中文](manual/GLADE_Manual_zh.md).
WebUI guide: [English](manual/WebUI_Guide_en.md) / [中文](manual/WebUI_Guide_zh.md).

## Features

- **Auto tasks** — FIT from scratch, REFINE an existing fit, find a first
  acceptable model (FEASIBILITY) or VERIFY a fixed one, with no settings to
  choose. SHAPE, which maps the allowed range of the parameters, is still in
  development.
- **Six optimizers, two engines** — hybrid and substructure searches that follow
  the slope of the loss, Differential Evolution, BIPOP-CMA-ES, jSO and glafic's
  own amoeba, on CPU glafic or the GPU.
- **Readable `.dat` inputs** — glafic-like files where `{lower, upper}` marks an
  optimizable parameter and a bare number locks it.
- **Custom loss functions** — write the cost function as Python in the input
  file, or assemble it from presets in the WebUI.
- **Composable lens stacks** — main lenses and substructures share one component
  list, so any supported models can be mixed.
- **GPU acceleration** — all 27 glafic lens models on PyTorch/CUDA, with the
  whole DE/MCMC population evaluated in single batched calls.
- **MCMC** — standalone or seeded from a DE fit, with checkpoint/resume; corner,
  trace and summary outputs land in the run directory.
- **Extended-source fitting** — fit an observed FITS image with weightable chi2
  terms and an optimizable Hubble constant.
- **Micro-image auto-check** — catches "solutions" that only look valid because
  the image grid was too coarse.
- **Independent verification** — rerun the best model through the glafic binary
  and a scipy-exact reference.
- **Browser workbench** — FindImage runs with live terminal streaming, a Monaco
  editor with templates, and the Clave interactive lens calculator.
- **Library use** — `import glade` from any script, and plug in your own
  optimizers, image engines and lens models.
- **glafic compatible** — existing glafic scripts and input files run as they
  are, or convert to GLADE in one step.

## Quick Start

Requirements: Linux (GCC) or macOS (Xcode CLT + Homebrew, **untested on a real
Mac**), Python 3.10+ and CFITSIO/FFTW3/GSL. PyTorch is optional but recommended:
the CPU build enables the hybrid searches, the CUDA build GPU runs as well.

```bash
git clone https://github.com/y31ling/glaDE.git
cd glaDE
bash bootstrap_linux.sh      # or bootstrap_macos.sh
```

The script builds glafic2 and its Python bindings, installs the Python
dependencies and writes `env.sh`, `run_glade.sh` and `run_webui.sh`. Later,
`bash update.sh` refreshes an existing install in place.

### WebUI

```bash
./run_webui.sh                    # default port 6017
GLADE_PORT=8080 ./run_webui.sh
```

Open <http://localhost:6017>. Put `.dat` files under `InputFiles/` from the
Editor tab, select them in FindImage and run. Results appear in
`runs/<job>/`. The Clave tab is an interactive calculator — drag lenses and
sources and watch the images update.

### Command line

```bash
source env.sh
python webui/runjob.py --out runs/fit --files core/examples/example.dat
python webui/runjob.py --task refine --initial runs/fit/best_params.txt \
  --out runs/refined --files core/examples/example.dat
```

To choose by hand, add `--optimizer DE` (or another algorithm) and
`--backend cpu` or `--backend gpu`.

### As a library

```python
import glade

cfg, issues = glade.load_config(["core/examples/example.dat"])
assert not glade.has_errors(issues), issues
result = glade.auto(cfg)
print(result.loss, result.fitted)
glade.make_triptych(result, glade.build_obs(cfg), "triptych.png")
```

Importing `glade` sets up the paths for the whole tree, so `import core`,
`import glafic` and `import rhongomyniad` work afterwards; heavy modules load
lazily.

glafic's own interface is kept whole: `glade.glafic` is the `glafic` module
itself, so an existing glafic script only needs `from glade import glafic`;
`glade.glafic_command(...)` runs any command of the glafic program and
`glade.glafic_run("model.input")` a classic input file.

## `.dat` Configuration

```python
source_x = {-0.10, 0.10}   # optimize within bounds
source_y = 0.0244          # lock this value

'sers1':  (1, 'sers', lens_z, 9.896617e+09, 2.656977e-03, 2.758473e-02,
           2.986760e-01, 1.124730e+02, 3.939718e-01, 1.057760e+00)
'point1': (2, 'point', lens_z, {1e5, 1e7}, {-0.30, -0.20}, {-0.05, 0.05})
```

Mass-like parameters are searched in `log10` space, several files are merged by
section, and missing constants fall back to defaults. Full specification:
[core/SPEC.md](core/SPEC.md).

## Translation

```bash
python -m core.translate.cli to-glade some_model.input -o InputFiles/imported
python -m core.translate.cli to-glafic InputFiles/*.dat -o exported/run
```

`to-glade` reads the input together with the observation and prior files it
names, and its output runs as it is. A glafic `.input` can also be selected, or
passed to `glade.load_config`, directly. An exported `.input` is optimize-ready.

## Project Structure

```text
glade/
├── core/                   # optimizer, .dat parser, MCMC, plots, verification
├── glade/                  # importable facade package (import glade)
├── webui/                  # Flask + Monaco browser workbench
├── clave/                  # Clave lens calculator (mounted at /clave)
├── glafic2/                # modified glafic v2 source and Python bindings
├── Rhongomyniad/           # GPU lens engine (PyTorch/CUDA)
├── InputFiles/             # your .dat inputs
├── legacy/                 # archived pre-v0.4 model scripts
└── tools/                  # verification, diagnostics and plotting helpers
```

## Outputs

Runs write to `runs/<job_id>/`: `job.log`, `status.json`, `best_params.txt`,
`result.png`, the MCMC figures and `mcmc_summary.txt`, glafic verification
artifacts, and `glade_output_<run>.dat` — a ready-to-rerun input file with the
best fit locked in.

## Tests

```bash
source env.sh
for t in format optimize translate plot costfn; do .venv/bin/python core/tests/test_$t.py; done
```

Live CPU/GPU runs additionally need the built glafic bindings and, for GPU, a
working PyTorch/CUDA setup.

## History

| version | comments |
|:---|:---|
| 0.9.0 | Auto FIT by default, hybrid and substructure searches with automatic differentiation, the REFINE, FEASIBILITY and VERIFY tasks (SHAPE still in development), pip installation, Python plugins and an illustrated WebUI guide. |
| 0.8.3 | glafic compatibility (`glade.glafic`, direct use and one-step conversion of glafic input files), secondary images of compact sub-structures found on the GPU, zero-width `{v, v}` boxes refused, flux-ratio fitting (`mag_type = 'ratio'`), rewritten user manual. |
| 0.8.2 | Optimizer autosave and exact resume (`Iteration_autosave`, `--fresh`, the WebUI Resume button), provisional results written mid-run. |
| 0.8.1 | GPU out-of-memory recovery and the `chunk_size` key, `CMAES_STOP_AT_LOSS`, and an overhauled Editor template panel. |
| 0.8.0-Crave | Fully customisable loss functions (`###### Loss` blocks and WebUI presets), resumable MCMC with faster high-dimensional mixing, per-round losses for `fine_tuning`. |
| 0.7.3 | Conditional central-image rules, a stricter `auto_check` gate, per-round `fine_tuning` figures and a Clave resolution setting. |
| 0.7.2 | Three-stage gating for the micro-image audit (5x → 1.1x in-loop cost) and the one-sided `mag_trend_coef` prior. |
| 0.7.1 | `fine_tuning`: staged macro → substructure → joint-polish optimization over several distinct chains. |
| 0.7.0-Rave | Micro-image blind-spot `auto_check`, the BIPOP-CMA-ES and jSO optimizers, automatic `glade_output` export and the unit system. |
| 0.6.1 | One-shot updater `update.sh`, legal `.dat` export from Clave and canvas position-angle fixes. |
| 0.6.0-GREY | Comprehensive bilingual user manuals. |
| 0.6.0 | All 27 lens models on GPU, Clave merged in as the third WebUI tab, `import glade`, WebUI themes and i18n. |
| 0.5.3 | Arithmetic expressions and observed-image references in `.dat` parameters. |
| 0.5.2 | Native glafic amoeba backend and optimize-ready export. |
| 0.5.1 | Repository cleanup. |
| 0.5.0 | Rhongomyniad major update: GPU/CPU parity, batched DE/MCMC for any model, mixed precision, shared `.dat` variables. |
| 0.4.5 | macOS deployment support (untested on a real Mac). |
| 0.4.4 | Extended-source (FITS) fitting and the graded missing-image penalty. |
| 0.4.3 | Bundled glafic synced to upstream v2.1.14. |
| 0.4.2 | GPU result figures from the optimizer's own solver, plus independent verification. |
| 0.4.1 | Batched GPU DE/MCMC and the MCMC modes. |
| 0.4.0 | Reunification around `core/`, the new `.dat` format and the rewritten WebUI. |
| 0.3.0 | First GPU acceleration, glafic verification tools and Clave. |
| 0.2.2 | Changelog, glafic export, observation editor and WebUI concurrency fixes. |
| 0.2.0 | The first WebUI: editing parameters and running models in a browser. |
| 0.1.0 | Prototype: glafic plus Differential Evolution. |

## License

MIT — see [LICENSE](LICENSE). glafic2 itself is GPL-licensed upstream software by
Masamune Oguri; cite the papers listed in [glafic2/README.md](glafic2/README.md)
when using it for research.

## Acknowledgments

- **glafic2**: gravitational lensing engine by Masamune Oguri.
- **Rhongomyniad**: the GPU lens-calculation engine used by GLADE.
- **SciPy, NumPy, Astropy, emcee, corner, matplotlib, Flask, Monaco**: the
  ecosystem this workflow is built on.

---

![GREY](source/GREY.jpg)
