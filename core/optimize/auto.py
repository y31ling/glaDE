"""Shared, deterministic task selection for the Python API and FindImage.

Planning never runs a solver. Only execution settings are changed on a private
copy. A fit always ranks by the configured Loss. A q profile is opt-in.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from ..format.validate import is_extend_mode
from .batched import can_batch_gpu, resolve_chunk
from .checkpoint import KEY as AUTOSAVE_KEY
from .checkpoint import Checkpointer
from .de import DEConfig
from .fine_tuning import component_role, resolve_fine_tuning
from .hybrid import HybridOptions
from .local import _SUPPORTED, local_support
from .problem import OptProblem
from .research import Circle, physical_values, seed_vector
from .scene import build_obs

TASKS = ("fit", "refine", "shape", "feasibility", "verify")


def normalize_task(task):
    name = str(task).strip().lower().replace("_", "-").replace(" ", "-")
    name = name.removeprefix("auto-")
    name = {"auto": "fit", "frefine": "refine", "profile": "shape"}.get(name, name)
    if name not in TASKS:
        raise ValueError(f"unknown Auto task {task!r}, choose {', '.join(TASKS)}")
    return name


def parse_seed(text):
    """Parse a pinned GLADE .dat, best_params.txt, JSON or a model archive."""
    text = text.lstrip("\ufeff").strip()
    if "obs_positions_mas_list" in text and "source_z" in text:
        from ..format import has_errors, lint_text
        from .research import build_problem, physical_values
        cfg, issues = lint_text(text, backend="auto", with_defaults=True)
        if has_errors(issues):
            raise ValueError("invalid starting model: " + "; ".join(
                i.message for i in issues if i.is_error))
        problem = build_problem(cfg)
        if problem.ndim:
            raise ValueError("use a fixed output .dat as the seed, with the original ranges as input")
        # GLADE output records shared axes as scalar assignments in addition
        # to the concrete, unit-converted component slots.
        values = {k: v for k, v in cfg.other.items() if isinstance(v, (int, float))}
        values.update(physical_values(problem, []))
        return values
    if text.startswith(("{", "[")):
        data = json.loads(text)
        if isinstance(data, dict):
            if "best" in data and isinstance(data["best"], dict):
                data = data["best"]
            elif data.get("models") and isinstance(data["models"], list):
                data = data["models"][0]
            if isinstance(data, dict):
                if isinstance(data.get("fitted"), dict):
                    return data["fitted"]
                if isinstance(data.get("x"), list):
                    return data["x"]
        return data
    values = {}
    for line in text.splitlines():
        key, sep, value = line.partition("#")[0].partition("=")
        if sep:
            values[key.strip()] = float(value.strip())
    if not values:
        raise ValueError("expected a fixed GLADE .dat, best_params.txt or a JSON seed")
    return values


def read_seed(path):
    """Read an Auto starting model from a local file."""
    return parse_seed(Path(path).read_text(encoding="utf-8-sig"))


@dataclass(frozen=True)
class AutoPlan:
    task: str
    algorithm: str
    backend: str
    dimensions: int
    labels: tuple
    substructures: int
    gpu_zoom: bool
    reason: str
    settings: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)
    profiles: tuple = ()
    q_max: float | None = None
    grid: dict = field(default_factory=dict)
    circles: tuple = ()

    def to_dict(self):
        return asdict(self)

    def configure(self, cfg):
        """Apply the numerical settings, leaving inputs and loss untouched."""
        return replace(cfg, algorithm={**cfg.algorithm, **self.settings})

    def describe(self):
        device = self.backend.upper() + (" + CUDA zoom" if self.gpu_zoom else "")
        fields = {**self.settings, **self.options}
        if self.grid:
            fields["image_grid"] = self.grid
        if self.circles:
            fields["circles"] = self.circles
        if self.profiles:
            fields["profiles"] = self.profiles
        if self.q_max is not None:
            fields["q_max"] = self.q_max
        details = ", ".join(f"{k}={v}" for k, v in fields.items())
        return (f"Auto {self.task.upper()} | {self.dimensions}D | {device} | "
                f"{self.algorithm}\n{self.reason}" + (f"\n{details}" if details else ""))


def _hardware(check_cuda):
    """Torch is optional even when selecting Auto. Never probe CUDA on forced CPU."""
    try:
        import torch
    except (ImportError, OSError, RuntimeError):
        return False, False
    if check_cuda:
        try:
            return True, bool(torch.cuda.is_available())
        except (OSError, RuntimeError):
            pass
    return True, False


def _response_grid(problem, movable):
    """Resolve a subhalo box relative to the angular scale of the image system."""
    from .research import _aliases
    obs = build_obs(problem.cfg)
    scale = max(float(np.max(np.ptp(obs.positions, axis=0))),
                8 * float(np.min(obs.pos_sigma_mas)) / 1000, 1e-6)
    axes = _aliases(problem)
    span = max((abs(axes[f"{name}.{axis}"][1]) *
                (problem.dims[i].hi - problem.dims[i].lo))
               for name, slots in movable.items() for axis, i in slots.items()
               if axis in ("x", "y"))
    # About 64 cells per image-system width, then local rings and adaptive
    # refinement near the images. Bound the work for very wide search boxes.
    return min(64, max(16, 8 * math.ceil(8 * span / scale)))


def _image_grid(cfg, verify):
    """Use a finer proposal mesh for close image pairs without coarsening user limits."""
    positions = build_obs(cfg).positions
    level = int(cfg.grid.get("maxlev", 5))
    pixel = float(cfg.grid.get("pix_poi", .2))
    coarse = 3
    if len(positions) > 1:
        dist = np.linalg.norm(positions[:, None] - positions, axis=-1)
        np.fill_diagonal(dist, np.inf)
        if 0 < dist.min() < pixel:
            coarse = 4
    # Keep the field of view and pixel scale in the .dat. The verifier
    # already rechecks a winning model on a deeper grid.
    return dict(coarse_maxlev=int(verify.get("coarse_maxlev", coarse)),
                maxlev=int(verify.get("maxlev") or max(6, level)))


def _profile_keys(labels, profiles):
    if profiles is None:
        # One useful default projection. High-dimensional fits should never
        # start a scan of every parameter just by opening SHAPE.
        profiles = [next((name for suffix in (".c", ".e", ".mass")
                          for name in labels if name.endswith(suffix)), labels[0])]
    elif isinstance(profiles, str):
        profiles = [profiles]
    axes = tuple((a,) if isinstance(a, str) else tuple(a) for a in profiles)
    if not axes or any(len(a) not in (1, 2) or len(set(a)) != len(a)
                       or not set(a).issubset(labels) for a in axes):
        raise ValueError("SHAPE requires one or two distinct free parameters per profile")
    return axes


def plan_auto(cfg, *, task="fit", backend="auto", options=None, seeds=(),
              profiles=None, q_max=3., constraints=(), verify_options=None):
    """Preview an Auto run. Python options override the inferred search sizes.

    The explicit .dat maximum evaluation count caps automatic budgets. Use
    Manual for exact populations and restart tuning. Where Auto falls back to
    differential evolution, the DE settings of the .dat apply unchanged. No
    observations, model bounds, image cuts or parameters of the final glafic
    grid are rewritten.
    """
    task = normalize_task(task)
    backend = str(backend).lower()
    if backend not in {"auto", "cpu", "glafic", "gpu"}:
        raise ValueError("Auto expects backend='auto', 'cpu', 'glafic' or 'gpu'")
    extend = is_extend_mode(cfg)
    problem = OptProblem(cfg, extend_mode=extend)
    d = problem.ndim
    labels = tuple(dim.label for dim in problem.dims)
    roles = [component_role(c) for c in cfg.components]
    subs = roles.count("substructure")
    opts = (asdict(options) if isinstance(options, HybridOptions) else dict(options or {}))
    verify = dict(verify_options or {})
    settings = {}
    if "Draw_Graph" in cfg.applied_defaults:
        settings["Draw_Graph"] = False
    if not d and not extend and task == "fit":
        task = "verify"
    if extend and task != "fit":
        raise ValueError("extended sources support Auto FIT or Manual")
    if task == "verify" and d:
        raise ValueError("VERIFY needs a fixed model. Choose FIT for a file with free parameters.")
    if not d and task != "verify":
        raise ValueError(f"{task.upper()} needs a model with free parameter ranges")
    if task != "shape" and profiles is not None:
        raise ValueError("select SHAPE to profile parameters")
    for seed in seeds:
        seed_vector(problem, seed)
    circles = tuple(c for c in constraints if isinstance(c, Circle))
    if circles and not extend:
        names = physical_values(problem, [(.5 * (a + b)) for a, b in problem.bounds])
        for circle in circles:
            if circle.x not in names or circle.y not in names:
                raise ValueError(f"unknown circle coordinates {circle.x!r}, {circle.y!r}")
    if task in ("shape", "feasibility") and (not math.isfinite(q_max) or q_max <= 0):
        raise ValueError("q_max must be finite and positive")
    staged = not extend and resolve_fine_tuning(cfg)[0] is not None
    if staged and task not in ("fit", "verify"):
        raise ValueError("disable fine_tuning before starting a separate Auto task")
    torch_ok, cuda = _hardware(backend in {"auto", "gpu"})
    if extend:
        from .batched_extend import can_batch_extend_gpu
        batch, reason = can_batch_extend_gpu(cfg)
    else:
        batch, reason = can_batch_gpu(cfg)
    light = d <= 8 and all(c.type in {"sie", "pow", "pert", "point"} for c in cfg.components)
    zoom = bool(subs and cuda and not extend and
                all(c.type in _SUPPORTED for c in cfg.components) and
                len({c.z for c in problem.baseline_scene().components}) == 1)
    if "gpu_zoom" in verify or verify.get("zoom_solver") is not None:
        zoom = bool(zoom and verify.get("gpu_zoom", False))

    def plan(algorithm, why, *, size=0, local=False, axes=(), params=None):
        if algorithm in ("DE", "FINE_TUNING") and (constraints or verify_options):
            raise ValueError(f"{algorithm} cannot apply Python constraints or verification overrides")
        # Local FP64 batches use only the observed rays. Sizes tuned for the
        # old full-field raster can be far too small here. Retain a machine's
        # GLADE_GPU_CHUNK limit, and keep the .dat limit on full-field methods.
        chunk, origin = resolve_chunk(None if local else cfg)
        chunk = 512 if origin == "auto" else chunk
        gpu = (cuda and batch and size > 0 and
               (backend == "gpu" or (min(size, chunk) >= 32 and
                (not light or algorithm == "SUBSTRUCTURE" or extend))))
        if size:
            if not batch:
                why += f" CPU only ({reason})."
            elif backend in ("cpu", "glafic"):
                why += " CPU requested."
            elif not cuda:
                why += " No CUDA device available."
            elif gpu:
                why += " CUDA batches." + (" Single-model corrections use CPU." if local else "")
            elif min(size, chunk) < 32:
                why += " Small batches favor CPU."
            else:
                why += " A simple low-dimensional lens favors CPU."
        if gpu and local:
            settings["chunk_size"] = min(chunk, size)
        return AutoPlan(task, algorithm, "gpu" if gpu else "cpu", d, labels, subs,
                        bool(local and zoom), why, settings, params or {}, axes,
                        q_max if task in ("shape", "feasibility") else None,
                        _image_grid(cfg, verify) if local else {}, circles)

    if task == "verify":
        if opts or len(seeds):
            raise ValueError("VERIFY uses the fixed input model and takes no search options or seeds")
        return plan("CALCIMAGE", "Fixed model. Solve the full image field with glafic.", local=True)

    if staged:
        if opts or len(seeds):
            raise ValueError("fine_tuning uses its own stage options and starting models")
        return plan("FINE_TUNING", "Keep the configured optimization stages.", size=128)

    supported, why = (False, "FITS image") if extend else local_support(cfg)
    if not torch_ok:
        supported, why = False, "PyTorch unavailable"
    loss = None
    if supported and task in ("fit", "refine"):
        from .local_loss import LocalLoss
        loss = LocalLoss(problem)
        if not loss.sensitive:
            supported, why = False, "the Loss does not depend on the images near the observations"
    if not supported:
        if task != "fit":
            raise ValueError(f"Auto {task.upper()} requires differentiable point-source "
                             f"positions and absolute magnifications ({why})")
        if opts or len(seeds):
            raise ValueError(f"Auto selected DE ({why}). This route does not accept hybrid options or seeds.")
        # The same search as Manual DE. Its size, early stopping and processes
        # come from the .dat or the documented defaults. Auto picks the device.
        size = DEConfig.from_cfg(cfg)
        settings.update(DE_POPSIZE=size.popsize, DE_MAXITER=size.maxiter)
        fallback = plan("DE", f"Direct differential evolution ({why}).", size=size.popsize * d)
        return replace(fallback, settings={**settings, "DE_WORKERS": 1 if fallback.backend == "gpu"
                                           else int(cfg.algorithm.get("DE_WORKERS", -1))})

    seed = int(cfg.algorithm.get("CMAES_SEED", cfg.algorithm.get("DE_SEED", 42)))
    if any(dim.hi <= dim.lo for dim in problem.dims):
        raise ValueError("Auto needs positive-width bounds. Set fixed parameters to a scalar.")
    from .substructure import _groups
    movable = {name: slots for name, slots in _groups(problem).items()
               if "x" in slots or "y" in slots}
    scan = bool(movable and "lens" in roles and
                all("x" not in s or s["x"] != s.get("y") for s in movable.values()))
    macro_count = (256 if d > 16 else 128) if scan and not len(seeds) else 0
    if task in ("shape", "feasibility"):
        corner = task == "shape" and isinstance(profiles, str) and profiles.lower() == "corner"
        axes = _profile_keys(labels, profiles) if task == "shape" and not corner else ()
        paired = any(len(a) == 2 for a in axes)
        sizes = dict(discovery=32 if d <= 8 else 128 if d <= 20 else 256,
                     global_budget=0 if len(seeds) else min(16384, 512 * d),
                     top_k=2 if d <= 8 or subs else 3, maxiter=50 if d <= 16 else 75,
                     seed=seed, steps=(3 if subs else 5) if paired else (6 if subs else 10),
                     bisect=3, refine_2d=1)
        if macro_count:
            sizes["macro_starts"] = macro_count
        if corner:
            sizes["joint_samples"] = 32 if subs else 64
        sizes.update(opts)
        count = sizes.get("joint_samples", 0)
        if not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError("joint_samples must be a nonnegative integer")
        why = ("Explore verified joint models and project all parameter pairs." if corner else
               "Profile q over the chosen axes." if axes else
               "Stop at the first verified model within the q limit.")
        return plan("SHAPE", why,
                    size=max(sizes["discovery"], min(128, sizes["global_budget"]),
                             sizes.get("macro_starts", 0), min(256, 8*count)),
                    local=True, axes=axes, params=sizes)
    if task == "refine":
        if opts.get("budget") not in (None, 0):
            raise ValueError("REFINE has no global search budget")
        params = dict(chains=max(1, len(seeds)), deep_steps=75 if d <= 16 else 150,
                      seed=seed)
        params.update(opts)
        params.update(budget=0, alignment_starts=0)
        HybridOptions(**params)
        return plan("HYBRID", "Refine the supplied model. " + loss.describe(),
                    local=True, params=params)

    # Sizes start close to the measured 8D, 10D and 37D regimes. Keep enough
    # generations at small budgets, and respect explicit ceilings and seeds.
    pop = 32 if d <= 5 else 64 if d <= 8 else 80 if d <= 16 else 128 if d <= 32 else 160
    budget = pop * (80 if d <= 8 else 100 if d <= 16 else 160)
    cap = int(cfg.algorithm.get("CMAES_MAXEVALS", 0))
    if cap > 0:
        budget = min(cap, budget)
    requested = opts.pop("budget", None)
    if requested is not None:
        budget = int(requested)
    pop = int(opts.pop("popsize", min(pop, budget) if budget else pop))
    if pop < 4 or (budget and pop > budget):
        raise ValueError("Auto FIT needs a budget of at least one population (minimum 4)")
    settings.update(CMAES_POPSIZE=pop, CMAES_MAXEVALS=budget, CMAES_WORKERS=1)
    params = dict(seed=seed, budget=budget, alignment_starts=64 if d <= 5 else 128 if d <= 16 else 256,
                  chains=3 if d <= 8 else 4 if d <= 16 else 5, short_steps=4 if d <= 8 else 5,
                  deep_steps=55 if d <= 16 else 80, interval=10)
    if scan:
        params.update(grid_size=_response_grid(problem, movable), beam=8 if len(movable) == 1 else 16,
                      macro_budget=4096 if d <= 16 else 8192, macro_popsize=min(pop, 80),
                      macro_starts=macro_count,
                      chains=2 if d > 16 else 3, deep_steps=150 if d > 16 else 70)
    params.update(opts)
    HybridOptions(**params)
    if scan:
        why = "Scan movable subhalos, combine promising positions and fit the whole model."
        if params.get("macro_starts"):
            why = "Initialize from a simplified macro model. " + why
        size = params["grid_size"] ** 2
    else:
        why = "BIPOP-CMA-ES with automatic differentiation and local refinement."
        size = max(pop, params["alignment_starts"]) if budget else 0
    return plan("SUBSTRUCTURE" if scan else "HYBRID", why + " " + loss.describe(),
                size=size, local=True, params=params)


def _stage_checkpoints(cfg, checkpoint):
    """Translate one checkpoint argument for fine_tuning, which saves a file per stage.

    For fit.pkl they go into the directory fit_stages next to it. A path
    without a suffix, or an existing directory, is that directory itself.
    """
    if checkpoint is None:
        return {}
    ck = (checkpoint if isinstance(checkpoint, Checkpointer)
          else Checkpointer(os.fspath(checkpoint)))
    root, suffix = os.path.splitext(ck.path)
    if ck.every is not None:
        cfg.algorithm[AUTOSAVE_KEY] = ck.every
    return dict(checkpoint_dir=root + "_stages" if suffix and not os.path.isdir(ck.path) else ck.path,
                resume=ck.resume,
                autosave_hook=ck.on_save and (lambda stage, chain, snapshot: ck.on_save(snapshot)))


def run_auto(cfg, *, task="fit", backend="auto", options=None, seeds=(), constraints=(),
             verify_options=None, profiles=None, q_max=3., physical_constraints=(),
             checkpoint=None, on_iteration=None, record_population=False, base_dir=None,
             output=None):
    """Run Auto FIT (default), REFINE, VERIFY, SHAPE or FEASIBILITY.

    Returns an OptResult, or a ShapeResult for the two q tasks. Read the actual
    decisions in result.auto_plan. Run plan_auto() for a read-only preview.
    """
    seeds, constraints = tuple(seeds), tuple(constraints)
    plan = plan_auto(cfg, task=task, backend=backend, options=options, seeds=seeds,
                     profiles=profiles, q_max=q_max, constraints=constraints,
                     verify_options=verify_options)
    return execute_auto(cfg, plan, seeds=seeds, constraints=constraints,
                        verify_options=verify_options, physical_constraints=physical_constraints,
                        profiles=profiles, checkpoint=checkpoint, on_iteration=on_iteration,
                        record_population=record_population, base_dir=base_dir, output=output)


def execute_auto(cfg, plan, *, seeds=(), constraints=(), verify_options=None, profiles=None,
                 physical_constraints=(), checkpoint=None, on_iteration=None,
                 record_population=False, base_dir=None, output=None):
    """Run the same resolved plan shown by the worker, without a second probe."""
    from .runner import calcimage, optimize
    if plan.task == "refine" and not len(seeds):
        raise ValueError("REFINE needs a starting model (seeds=[...])")
    if plan.algorithm != "SHAPE" and (physical_constraints or output is not None):
        raise ValueError("physical_constraints and output apply to SHAPE and FEASIBILITY")
    if not constraints:
        constraints = plan.circles
    verify = {**(verify_options or {}), **plan.grid, "gpu_zoom": plan.gpu_zoom}
    kwargs = dict(backend=plan.backend, checkpoint=checkpoint)
    cfg = plan.configure(cfg)
    if plan.algorithm == "SHAPE":
        from .shape import scan_shape
        if not isinstance(profiles, Mapping):
            profiles = list(plan.profiles)
        mode = ("feasibility" if plan.task == "feasibility" else
                "profile" if plan.profiles else "corner")
        result = scan_shape(cfg, mode=mode,
                            profiles=profiles, q_max=plan.q_max, seeds=seeds,
                            physical_constraints=physical_constraints, constraints=constraints,
                            verify_options=verify, **kwargs, **plan.options)
        result.auto_plan = plan
        if output is not None:
            result.save(output)
        return result
    if plan.algorithm == "CALCIMAGE":
        from .research import SearchContext
        result = calcimage(cfg, backend=plan.backend)
        ctx = SearchContext(result.problem, plan.backend, constraints, verify, use_local=False)
        result.verification = ctx.verify(result.x)
        if result.verification.valid:
            result.loss = result.de.fun = result.verification.loss
    elif plan.algorithm == "FINE_TUNING":
        from .fine_tuning import run_fine_tuning
        result = run_fine_tuning(cfg, backend=plan.backend, on_iteration=on_iteration,
                                 **_stage_checkpoints(cfg, checkpoint)).winner
    else:
        if plan.algorithm != "DE":
            kwargs.update(options=plan.options, constraints=constraints,
                          verify_options=verify, seeds=seeds)
        result = optimize(cfg, algorithm=plan.algorithm, base_dir=base_dir,
                          on_iteration=on_iteration, record_population=record_population, **kwargs)
    result.auto_plan = plan
    if result.metrics is not None:
        result.metrics["auto_plan"] = plan.to_dict()
    return result
