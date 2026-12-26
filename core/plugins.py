"""Explicit Python extensions. No third-party code runs just by parsing a file."""
from __future__ import annotations

from importlib import metadata
import inspect
import re
from types import SimpleNamespace

import numpy as np

from .format import schema


def key(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name):
        raise ValueError(f"invalid plugin name {name!r}")
    return name.lower().replace("_", "-")


_REGISTRY = {k: {} for k in ("optimizer", "strategy", "backend", "analysis", "evaluator")}
_LOADED = set()
_MODELS = {}


def plugin(kind, name):
    return _REGISTRY[kind].get(key(name))


def has_backend(name):
    return isinstance(name, str) and name.lower().replace("_", "-") in _REGISTRY["backend"]


def _register(kind, name, factory):
    k = key(name)
    if k in _REGISTRY[kind]:
        raise ValueError(f"duplicate {kind}: {name}")
    _REGISTRY[kind][k] = factory
    return factory


def register_backend(name, factory):
    """Register a no-argument factory returning a Backend with compute_images(scene)."""
    if key(name) in schema.BACKENDS or not callable(factory):
        raise ValueError("expected a new backend name and a callable factory")
    return _register("backend", name, factory)


def register_model(spec, *, backend):
    """Declare a custom lens for a registered Python backend, never a glafic keyword."""
    owner = key(backend)
    if plugin("backend", owner) is None:
        raise ValueError("register a Python backend first")
    if (not isinstance(spec, schema.ModelSpec) or spec.category not in {"lens", "substructure"}
            or not 0 <= spec.required_min <= len(spec.params) <= schema.GLAFIC_NPARAM
            or spec.key != spec.glafic_key or spec.gpu):
        raise ValueError("expected a Python lens ModelSpec with matching keys and at most seven slots")
    if spec.key in schema.MODELS:
        raise ValueError(f"duplicate model {spec.key}")
    key(spec.key)
    schema.MODELS[spec.key] = spec
    _MODELS[spec.key] = owner
    return spec


def model_backend(name):
    return _MODELS.get(name)


def _register_method(kind, name, method):
    from .optimize.runner import _ALGO_ALIASES
    k = key(name).upper()
    if (k in _ALGO_ALIASES or k.replace("-", "") in _ALGO_ALIASES or
            plugin("optimizer", name) or plugin("strategy", name)):
        raise ValueError(f"duplicate optimizer or strategy {name!r}")
    if not (callable(method) or callable(getattr(method, "optimize", None))):
        raise TypeError("provide a callable or an object implementing optimize()")
    return _register(kind, name, method)


def register_optimizer(name, method):
    """method.optimize(problem, evaluator, budget) -> best search vector."""
    return _register_method("optimizer", name, method)


def register_strategy(name, method):
    """Register a composite search using the same contract as a single optimizer."""
    return _register_method("strategy", name, method)


def register_evaluator(name, factory):
    """factory(context) -> a proposal function taking a search vector."""
    if not callable(factory):
        raise TypeError("evaluator must be a factory")
    return _register("evaluator", name, factory)


def register_analysis(name, fn):
    if not callable(fn):
        raise TypeError("analysis must be callable")
    return _register("analysis", name, fn)


def analyze(name, result, **kwargs):
    fn = plugin("analysis", name)
    if fn is None:
        raise ValueError(f"unknown analysis {name!r}")
    return fn(result, **kwargs)


def load_plugins(names=None):
    """Load trusted 'glade.plugins' entry points, optionally restricted by name."""
    api = SimpleNamespace(register_backend=register_backend, register_model=register_model,
                          register_optimizer=register_optimizer, register_strategy=register_strategy,
                          register_evaluator=register_evaluator, register_analysis=register_analysis)
    selected = {names} if isinstance(names, str) else set(names) if names is not None else None
    for entry in metadata.entry_points(group="glade.plugins"):
        if selected is not None and entry.name not in selected:
            continue
        if entry.name not in _LOADED:
            entry.load()(api)
            _LOADED.add(entry.name)
    if selected is not None and selected - _LOADED:
        raise ValueError(f"missing plugins: {sorted(selected - _LOADED)}")
    return sorted(_LOADED)


class PluginEvaluator:
    """Expose fast proposals and a verified incumbent to Python algorithms."""
    def __init__(self, ctx, proposal=None):
        self.context = ctx
        self.proposal = proposal
        self.best = None
        self.closest = None       # best rejected model, in case none is valid
        self.n_evals = 0

    def verify(self, x):
        from .optimize.hybrid import Candidate
        from .optimize.research import seed_vector
        x = seed_vector(self.context.problem, x)
        result = self.context.verify(x)
        if result.valid:
            if self.best is None or result.loss < self.best[1].loss:
                self.best = x.copy(), result
        elif self.best is None and result.status != "physical_invalid":
            rank = self.context.shortfall(x, result.images)
            if rank is not None and (self.closest is None or rank < self.closest[0]):
                self.closest = rank, Candidate(x.copy(), result, "plugin", 0)
        return result

    def __call__(self, x):
        from .optimize.objective import INVALID_LOSS
        self.n_evals += 1
        if self.proposal is not None:
            return float(self.proposal(x))
        result = self.verify(x)
        return result.loss if result.valid else INVALID_LOSS

    def batch(self, rows):
        return np.array([self(x) for x in rows])


def run_plugin(problem, backend, algorithm, options, seeds, constraints, verify_options):
    from .optimize.de import DEResult
    from .optimize.hybrid import Candidate, closest_model
    from .optimize.research import SearchContext
    from .optimize.runner import OptResult
    ctx = SearchContext(problem, backend, constraints, verify_options, use_local=False)
    opts = dict(options or {})
    budget = int(opts.pop("budget", 10000 * problem.ndim))
    name = opts.pop("evaluator", None)
    make = plugin("evaluator", name) if name else None
    if name and make is None:
        raise ValueError(f"unknown evaluator {name!r}")
    evaluate = PluginEvaluator(ctx, make(ctx) if make else None)
    for x in seeds:
        evaluate.verify(x)
    method = plugin("optimizer", algorithm) or plugin("strategy", algorithm)
    if inspect.isclass(method):
        method = method(**opts)
    elif opts:
        raise ValueError(f"unexpected optimizer options {list(opts)}")
    answer = getattr(method, "optimize", method)(problem, evaluate, budget)
    if answer is not None:
        evaluate.verify(getattr(answer, "x", answer))
    archive = ()
    if evaluate.best is None:
        best, loss = closest_model(algorithm, evaluate.closest)
        x, v = best.x, best.verification
    else:
        x, v = evaluate.best
        loss = v.loss
        archive = (Candidate(x, v, algorithm, 0),)
    return OptResult(x=x, loss=loss, fitted=problem.decode(x), scene=problem.make_scene(x),
                     problem=problem, backend=backend if isinstance(backend, str) else getattr(backend,"name","custom"),
                     algorithm=algorithm, verification=v, metrics=dict(ctx.stats),
                     archive=archive,
                     de=DEResult(x, loss, getattr(answer, "nit", 0),
                                 getattr(answer, "success", False), []))
