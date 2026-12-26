"""GLADE as an importable library (V0.6).

Make any script able to ``import glade`` the same way ``import glafic`` works,
with no manual ``sys.path`` boilerplate::

    import glade

    cfg, issues = glade.load_config(["constants.dat", "lens.dat"], backend="auto")
    assert not glade.has_errors(issues)
    print(glade.plan_auto(cfg).describe())
    result = glade.auto(cfg)
    glade.make_triptych(result, glade.build_obs(cfg), "triptych.png")

For a ``.dat`` with an active ``fine_tuning`` key, Auto FIT returns the winner.
Call the staged pipeline directly to inspect all stages::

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

glafic itself comes along. ``glade.glafic`` is the bundled ``glafic`` module —
the same object, so a script written against glafic runs unchanged with
``glafic.`` replaced by ``glade.glafic.`` (or ``from glade import glafic``) —
and the commands of the glafic program that have no Python function are one
call away::

    g = glade.glafic
    g.init(0.3, 0.7, -1.0, 0.7, "out", -5.0, -5.0, 5.0, 5.0, 0.2, 0.2, 5, verb=0)
    g.startup_setnum(1, 0, 1)
    g.set_lens(1, "sie", 0.5, 300.0, 0.0, 0.0, 0.3, 30.0, 0.0, 0.0)
    g.set_point(1, 2.0, 0.1, 0.05)
    g.model_init(verb=0)
    images = g.point_solve(2.0, 0.1, 0.05)

    glade.glafic_command("writetd_point")   # any command of the glafic> prompt,
    glade.glafic_command("mock1", 1000, 2.0, -5, 5, -5, 5)    # on this model
    glade.glafic_run("model.input")         # a classic input file, by the binary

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
from typing import TYPE_CHECKING

__version__ = "0.9.0"

# ── path bootstrap: make core / glafic / rhongomyniad importable ────────────
_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT),
           str(_ROOT / "glafic2" / "python"),
           str(_ROOT / "Rhongomyniad")):
    if _p not in sys.path and os.path.isdir(_p):
        sys.path.insert(0, _p)
os.environ.setdefault("GLADE_ROOT", str(_ROOT))


# ── legacy glafic interface: ``glade.glafic`` IS the glafic module ──────────
class _GlaficAlias:
    """Import hook that makes ``glade.glafic`` the bundled ``glafic`` module.

    Not a copy and not a wrapper: ``glade.glafic is glafic``, the same module
    object, so both names drive the same C-level model and a script written
    against glafic runs unchanged with ``glafic`` replaced by ``glade.glafic``.
    Every spelling works (``glade.glafic.init(...)``, ``from glade import
    glafic``, ``import glade.glafic as glafic``, ``from glade.glafic import
    set_lens``) and the C extension still loads only on first use.

    There is deliberately no ``glade/glafic.py`` file: one would shadow the
    real top-level ``glafic`` whenever this directory itself is on ``sys.path``.
    """

    _alias = __name__ + ".glafic"

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname == cls._alias or fullname.startswith(cls._alias + "."):
            from importlib.machinery import ModuleSpec
            return ModuleSpec(fullname, cls)
        return None

    @staticmethod
    def create_module(spec):
        return None                      # a placeholder; exec_module swaps it

    @staticmethod
    def exec_module(module):
        import importlib
        alias = module.__name__                       # glade.glafic[.sub]
        real = alias[len(__name__) + 1:]              # glafic[.sub]
        try:
            # the import system returns whatever sits in sys.modules afterwards
            sys.modules[alias] = importlib.import_module(real)
        except ImportError as exc:
            raise ImportError(
                f"{alias} is the bundled glafic Python module, which could not "
                f"be imported ({type(exc).__name__}: {exc}). Build it with the "
                f"bootstrap script (bootstrap_linux.sh / bootstrap_macos.sh) or "
                f"`bash update.sh` in {_ROOT}.", name=real) from exc


sys.meta_path[:] = [_f for _f in sys.meta_path           # reload-safe: one hook
                    if getattr(_f, "_alias", None) != _GlaficAlias._alias]
sys.meta_path.insert(0, _GlaficAlias)
if TYPE_CHECKING:        # editors only; at run time the hook above answers
    import glafic as glafic  # noqa: F401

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
    "AutoPlan":            ("core.optimize.auto", "AutoPlan"),
    "plan_auto":           ("core.optimize.auto", "plan_auto"),
    "auto":                ("core.optimize.auto", "run_auto"),
    "run_auto":            ("core.optimize.auto", "run_auto"),
    "read_seed":           ("core.optimize.auto", "read_seed"),
    "register_optimizer":  ("core.plugins", "register_optimizer"),
    "register_backend":    ("core.plugins", "register_backend"),
    "register_model":      ("core.plugins", "register_model"),
    "register_strategy":   ("core.plugins", "register_strategy"),
    "register_evaluator":  ("core.plugins", "register_evaluator"),
    "register_analysis":   ("core.plugins", "register_analysis"),
    "analyze":             ("core.plugins", "analyze"),
    "load_plugins":        ("core.plugins", "load_plugins"),
    "ModelSpec":           ("core.format.schema", "ModelSpec"),
    "ParamSpec":           ("core.format.schema", "ParamSpec"),
    "build_problem":       ("core.optimize.research", "build_problem"),
    "seed_vector":         ("core.optimize.research", "seed_vector"),
    "Circle":              ("core.optimize.research", "Circle"),
    "ParameterRange":      ("core.optimize.research", "ParameterRange"),
    "SearchContext":       ("core.optimize.research", "SearchContext"),
    "LocalEvaluator":      ("core.optimize.local", "LocalEvaluator"),
    "CandidateVerifier":   ("core.optimize.verification", "CandidateVerifier"),
    "HybridOptions":       ("core.optimize.hybrid", "HybridOptions"),
    "NoVerifiedSolution":  ("core.optimize.hybrid", "NoVerifiedSolution"),
    "save_archive":        ("core.optimize.hybrid", "save_archive"),
    "polish":              ("core.optimize.polish", "polish"),
    "scan_shape":          ("core.optimize.shape", "scan_shape"),
    "ShapeResult":         ("core.optimize.shape", "ShapeResult"),
    "load_shape":          ("core.optimize.shape_io", "load_shape"),
    "scan_substructure":   ("core.optimize.substructure", "scan_substructure"),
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
    # the rest of glafic: its prompt commands and its executable
    "glafic_command":     ("core.glafic_cli", "glafic_command"),
    "glafic_run":         ("core.glafic_cli", "glafic_run"),
    "glafic_bin":         ("core.verify", "find_glafic_bin"),
    # glafic files <-> glade .dat text (load_config also takes a glafic input)
    "glafic_to_glade":      ("core.translate", "glafic_to_glade"),
    "glafic_file_to_glade": ("core.translate", "glafic_file_to_glade"),
    "glade_to_glafic":      ("core.translate", "glade_to_glafic"),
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
    # lazy: report / mcmc / verify / glafic commands
    *_LAZY.keys(),
    # low-level engine access
    "engine",
]
# ``glafic`` (the legacy module, see _GlaficAlias) is left out of __all__ so
# that ``from glade import *`` keeps working where glafic is not built.


def __getattr__(name):  # PEP 562
    if name in _LAZY:
        import importlib
        module_name, attr = _LAZY[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value          # cache for subsequent lookups
        return value
    if name == "glafic":                 # the legacy module itself
        import importlib
        try:                             # the import binds glade.glafic too
            return importlib.import_module(_GlaficAlias._alias)
        except ImportError as exc:       # not built: hasattr() stays truthful
            raise AttributeError(str(exc)) from exc
    if name == "core":
        import core
        return core
    if name == "costfn":                 # the full cost-function toolbox
        from core.optimize import costfn
        return costfn
    raise AttributeError(f"module 'glade' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | {"glafic"})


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
