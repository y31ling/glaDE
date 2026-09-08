"""GLADE as an importable library (V0.6).

Make any script able to ``import glade`` the same way ``import glafic`` works,
with no manual ``sys.path`` boilerplate::

    import glade

    cfg, issues = glade.load_config(["constants.dat", "lens.dat"], backend="cpu")
    assert not glade.has_errors(issues)
    result = glade.optimize(cfg, backend="gpu")
    glade.make_triptych(result, glade.build_obs(cfg), "triptych.png")

For a ``.dat`` with an active ``fine_tuning`` key, use the staged pipeline
(``optimize`` runs a single stage and only warns)::

    ft = glade.run_fine_tuning(cfg, backend="cpu")
    result = ft.winner

The cost function is editable from Python too (V0.8) — the same ``Loss`` a
``######`` block in the ``.dat`` or the WebUI's Settings > Cost Function page
defines. Write it as a plain function whose parameters name the built-in
variables, as source text, or pick a saved preset::

    def my_loss(chi2_pos, chi2_mag, delta_pos, obs_pos_sigma, n_img, k=10.0):
        pen = sum(k * max(delta_pos[i] - obs_pos_sigma[i], 0.0)
                  for i in range(n_img))
        return chi2_pos + chi2_mag + pen

    glade.set_loss(cfg, my_loss)                       # a function ...
    glade.set_loss(cfg, "1 * chi2_mag + 1 * chi2_pos")  # ... or an expression
    glade.set_loss(cfg, preset="hinge")                 # ... or a saved preset
    glade.set_loss(cfg, my_loss, target="Loss_2")       # fine_tuning round 2

    glade.loss_variables(cfg)       # every building block, with its docs —
                                    # incl. this file's model parameters
                                    # (anfw1_c, sers1_re, source_x, hubble ...)
    glade.set_loss(cfg, "chi2_pos + chi2_mag + 2 * anfw1_c ** 2")   # a prior
    glade.check_loss(my_loss, cfg=cfg)   # compile + evaluate once, before the run
    open("lens.dat", "w").write(    # keep it, as the .dat's own ###### block
        glade.insert_loss(open("lens.dat").read(), my_loss))

Only the *source* of such a function travels (never the object), so a Python
cost function survives the DE worker pool and the MCMC pool unchanged, and a
config exported with ``write_glade_output`` carries it as a fenced block.

Importing this package bootstraps ``sys.path`` for the whole GLADE tree (repo
root, glafic's python bindings, Rhongomyniad), so ``import core`` /
``import glafic`` / ``import rhongomyniad`` all work afterwards too.

Importability: the repo root must be on ``sys.path`` — true automatically when
your CWD is the repo root, and from anywhere after ``source env.sh`` (which
exports it in PYTHONPATH).

Heavy dependencies stay lazy: ``import glade`` itself pulls in neither
matplotlib, emcee, torch nor the glafic C extension — those load on first use
of the corresponding function (``make_triptych``, ``run_mcmc``, engines).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

__version__ = "0.8.1"

# ── path bootstrap: make core / glafic / rhongomyniad importable ────────────
_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT),
           str(_ROOT / "glafic2" / "python"),
           str(_ROOT / "Rhongomyniad")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("GLADE_ROOT", str(_ROOT))

# ── eager exports (light: no engines, no plotting) ──────────────────────────
from core.format import (  # noqa: E402
    Bounds,
    Fixed,
    GladeConfig,
    has_errors,
    lint_text,
    load_config,
)
from core.optimize import (  # noqa: E402
    FineTuningResult,
    FineTuningSpec,
    OptProblem,
    OptResult,
    build_obs,
    make_backend,
    optimize,
    resolve_fine_tuning,
    run_fine_tuning,
)
from core.optimize.costfn import (  # noqa: E402
    LossEvalError,
    check_loss,
    clear_config_loss as clear_loss,
    get_config_loss as get_loss,
    insert_block as insert_loss,
    set_config_loss as set_loss,
)

# ── lazy exports (pull in matplotlib / emcee / engines on first use) ───────
_LAZY = {
    "make_triptych":      ("core.report", "make_triptych"),
    "write_glade_output": ("core.report", "write_glade_output"),
    "make_extend_figure": ("core.report", "make_extend_figure"),
    "run_mcmc":           ("core.mcmc", "run_mcmc"),
    "MCMCConfig":         ("core.mcmc", "MCMCConfig"),
    "MCMCResult":         ("core.mcmc", "MCMCResult"),
    "plot_mcmc":          ("core.mcmc", "plot_mcmc"),
    "plot_corner":        ("core.mcmc", "plot_corner"),
    "plot_trace":         ("core.mcmc", "plot_trace"),
    "verify_with_glafic": ("core.verify", "verify_with_glafic"),
    "verify_extend":      ("core.verify", "verify_extend"),
    "reference_check":    ("core.verify", "reference_check"),
}

__all__ = [
    "__version__",
    # format
    "load_config", "lint_text", "has_errors", "GladeConfig", "Bounds", "Fixed",
    # optimize
    "optimize", "OptResult", "build_obs", "OptProblem", "make_backend",
    "run_fine_tuning", "resolve_fine_tuning", "FineTuningSpec", "FineTuningResult",
    # cost function
    "set_loss", "get_loss", "clear_loss", "check_loss", "loss_presets",
    "loss_variables", "loss_header", "loss_text", "insert_loss", "LossEvalError",
    # lazy: report / mcmc / verify
    *_LAZY.keys(),
    # low-level engine access
    "engine",
]


def __getattr__(name):  # PEP 562
    if name in _LAZY:
        import importlib
        module_name, attr = _LAZY[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value          # cache for subsequent lookups
        return value
    if name == "core":
        import core
        return core
    if name == "costfn":                 # the full cost-function toolbox
        from core.optimize import costfn
        return costfn
    raise AttributeError(f"module 'glade' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))


def loss_presets(cfg=None, mode: str = None) -> list:
    """The cost-function presets a run would see.

    With *cfg*, the registry is looked up next to the files that config came
    from (and ``./InputFiles``), exactly as a run does; without it, only
    ``./InputFiles`` and the current directory are searched. Each entry is
    ``{name, mode, code, builtin, active, description_en, description_zh}``.
    Pass a name to ``set_loss(cfg, preset=...)`` to use one.
    """
    from core.optimize import costfn
    dirs = costfn.config_search_dirs(cfg) if cfg is not None else None
    return costfn.list_presets(dirs, mode)


def loss_variables(cfg=None, mode: str = "point", n_img: int = 4) -> list:
    """Every building block a ``Loss`` block can use, with its docs.

    With *cfg* the list is that file's: its mode, its image count, and its
    model-parameter variables (``anfw1_c``, ``sers1_re``, ``source_x``,
    ``hubble`` ... named after the components in the ``.dat``) so a block can
    price a parameter — ``Loss = chi2_pos + chi2_mag + 2 * anfw1_c ** 2``.
    """
    from core.optimize import costfn
    if cfg is not None:
        return costfn.variable_names(costfn.config_mode(cfg), costfn.config_n_img(cfg),
                                     model=costfn.model_var_docs(cfg))
    return costfn.variable_names(mode, n_img)


def loss_header(cfg=None, mode: str = "point", n_img: int = 4,
                lang: str = "en") -> str:
    """The annotated variable list as Python comments (the WebUI's locked
    header); with *cfg*, for that file (model-parameter names included)."""
    from core.optimize import costfn
    if cfg is not None:
        return costfn.header_text(costfn.config_mode(cfg), costfn.config_n_img(cfg),
                                  lang, model=costfn.model_var_docs(cfg))
    return costfn.header_text(mode, n_img, lang)


def loss_text(loss, target: str = "Loss") -> str:
    """The ``######`` block text for *loss* — what to paste into a ``.dat``.

    *loss* is source text, a function, or a CodeBlock; it is validated on the
    way, so a bad cost function raises :class:`LossEvalError` here rather than
    mid-run. Use :func:`insert_loss` to splice it into a whole file.
    """
    from core.optimize import costfn
    return costfn.fenced_text(costfn.make_block(loss, target=target).source, target)


def engine(name: str = "cpu"):
    """Return the low-level engine module, glafic-style.

    ``glade.engine("cpu")`` / ``("glafic")`` → the ``glafic`` C-extension module;
    ``glade.engine("gpu")`` / ``("rhongomyniad")`` → the ``rhongomyniad`` module.
    Both expose the same imperative API (``init`` / ``startup_setnum`` /
    ``set_lens`` / ``set_point`` / ``model_init`` / ``point_solve`` / ``quit``).
    """
    import importlib
    key = {"cpu": "glafic", "glafic": "glafic",
           "gpu": "rhongomyniad", "rhongomyniad": "rhongomyniad"}.get(name)
    if key is None:
        raise ValueError(f"unknown engine {name!r} (use 'cpu'/'glafic' or 'gpu'/'rhongomyniad')")
    return importlib.import_module(key)
