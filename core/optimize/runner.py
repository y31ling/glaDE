"""High-level entry point: optimize a config on a chosen backend."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

from ..format.config import GladeConfig
from .backends import Backend
from .checkpoint import KEY as AUTOSAVE_KEY
from .checkpoint import Checkpointer, config_fingerprint
from .de import DEConfig, DEResult, IterCallback, run_de
from .loss import LossConfig
from .objective import Objective
from .problem import OptProblem
from .scene import Scene, build_obs


@dataclass
class OptResult:
    x: np.ndarray          # best candidate (search space; mass dims are log10)
    loss: float
    fitted: dict           # dimension label -> fitted physical value
    scene: Scene           # best-fit concrete scene
    problem: OptProblem
    de: DEResult           # optimizer result (DEResult-shaped for every algorithm)
    backend: str
    # Extended-source runs only (None for the point-only path):
    extend_spec: object = None        # core.optimize.extend.ExtendSpec
    extend_components: object = None   # best-fit c2calc_each tuple
    mode: str = "point"               # 'point' | 'extend'
    algorithm: str = "DE"             # 'DE' | 'BIPOP-CMA-ES' | 'JSO'
    # V0.8.2: the Checkpointer this run autosaved to / resumed from (None
    # when the caller asked for none); ``checkpoint.resumed_iteration`` tells
    # where it picked up, ``checkpoint.saves`` how many autosaves it wrote.
    checkpoint: object = None
    # Optional point-source research products, populated by hybrid searches.
    verification: object = None
    archive: tuple = ()
    metrics: object = None
    responses: tuple = ()
    auto_plan: object = None


# accepted spellings of the OPTIMIZER .dat key / the ``algorithm`` argument
_ALGO_ALIASES = {
    "AUTO": "AUTO", "AUTOFIT": "AUTO",
    "DE": "DE", "DIFFERENTIAL-EVOLUTION": "DE",
    "BIPOP-CMA-ES": "BIPOP-CMA-ES", "BIPOPCMAES": "BIPOP-CMA-ES",
    "CMA-ES": "BIPOP-CMA-ES", "CMAES": "BIPOP-CMA-ES",
    "JSO": "JSO",
    "HYBRID": "HYBRID",
    "SUBSTRUCTURE": "SUBSTRUCTURE",
}


def normalize_algorithm(name) -> str:
    """Canonical optimizer name for the OPTIMIZER key (case-insensitive)."""
    key = str(name).strip().upper().replace("_", "-").replace(" ", "-")
    key = _ALGO_ALIASES.get(key.replace("-", ""), _ALGO_ALIASES.get(key))
    if key is None:
        from ..plugins import plugin
        if plugin("optimizer", name) or plugin("strategy", name):
            return name.upper().replace("_", "-")
        raise ValueError(
            f"unknown OPTIMIZER '{name}'; expected auto, DE, BIPOP-CMA-ES, jSO, hybrid or substructure")
    return key


def prepare_checkpoint(checkpoint, cfg: GladeConfig, problem: OptProblem,
                       loss_cfg, backend, algorithm: str, mode: str = "point",
                       extend_spec=None) -> Optional[Checkpointer]:
    """Resolve the caller's ``checkpoint`` argument for one optimizer run.

    A path becomes a :class:`Checkpointer`; either way the object is stamped
    with the algorithm, the search fingerprint (so a stale file is refused),
    the ``Iteration_autosave`` cadence from the .dat when the caller left
    ``every`` unset, and a factory that turns each autosave into a provisional
    :class:`OptResult` (``Snapshot.result``) for the ``on_save`` callback.
    The caller's own Checkpointer instance is updated in place and returned.
    """
    if checkpoint is None:
        return None
    ck = (Checkpointer(path=os.fspath(checkpoint))
          if isinstance(checkpoint, (str, os.PathLike)) else checkpoint)
    ck.algorithm = algorithm
    ck.fingerprint = config_fingerprint(problem, backend, loss_cfg, algorithm)
    if ck.every is None and cfg.algorithm.get(AUTOSAVE_KEY) is not None:
        ck.every = max(0, int(cfg.algorithm[AUTOSAVE_KEY]))
    bname = backend if isinstance(backend, str) else getattr(backend, "name", "custom")

    def _result(x, f, iteration):
        x = np.asarray(x, dtype=float)
        return OptResult(
            x=x, loss=float(f), fitted=problem.decode(x),
            scene=problem.make_scene(x), problem=problem,
            de=DEResult(x=x, fun=float(f), nit=int(iteration), converged=False,
                        history=[]),
            backend=bname, mode=mode, algorithm=algorithm,
            extend_spec=extend_spec, checkpoint=ck)

    ck.result_factory = _result
    return ck


def optimize(cfg: GladeConfig,
             backend: Union[str, Backend] = "auto",
             on_iteration: IterCallback = None,
             de_overrides: Optional[dict] = None,
             record_population: bool = True,
             base_dir: Optional[str] = None,
             algorithm: Optional[str] = None,
             checkpoint=None, *, options=None, seeds=(), constraints=(),
             verify_options=None) -> OptResult:
    """Optimize ``cfg`` on ``backend`` with the selected point-source algorithm.

    ``checkpoint`` (V0.8.2) is a path or a :class:`~core.optimize.checkpoint.
    Checkpointer`: the optimizer state is autosaved there every
    ``Iteration_autosave`` iterations (default: a quarter of the run) and an
    existing file is resumed from -- exactly, including the RNG -- when the
    configuration still matches its fingerprint (a mismatch raises
    ``ValueError``). ``Checkpointer.on_save`` receives a provisional
    :class:`OptResult` at every autosave.

    By default Auto FIT picks a device, method and search sizes. An explicit
    ``algorithm`` or ``OPTIMIZER`` .dat value selects the manual path. Use
    ``algorithm="auto"`` to override a manual .dat selection. Manual options include
    Differential Evolution, ``'BIPOP-CMA-ES'`` or ``'jSO'``. All three drive
    the same objective machinery: multi-process glafic on the CPU backends,
    the batched Rhongomyniad objective on ``'gpu'`` (per-candidate fallback
    when the config is not batchable). The opt-in hybrid and substructure
    strategies accept options, seeds, constraints and verify_options. They
    return an audited archive and use local derivatives on supported scenes.

    ``backend`` is normally ``'auto' | 'cpu' | 'glafic' | 'gpu'`` (rebuilt per worker for
    process parallelism); an explicit :class:`Backend` object may be passed for
    testing, in which case the run is single-process.

    If ``cfg`` is an extended-source configuration (a FITS ``extended_file`` or
    any extend-model component), the extended-source CPU path is used instead
    (DE only); ``base_dir`` resolves relative FITS / constraint / prior paths.
    """
    from ..format.validate import is_extend_mode
    custom = not isinstance(backend, str) or backend.lower() not in ("auto", "cpu", "glafic", "gpu")
    default = "DE" if custom or de_overrides is not None else "AUTO"
    algo = normalize_algorithm(algorithm if algorithm is not None
                               else cfg.algorithm.get("OPTIMIZER", default))
    if algo == "AUTO":
        from .auto import run_auto
        if de_overrides is not None:
            raise ValueError("use algorithm='de' with de_overrides")
        return run_auto(cfg, backend=backend, on_iteration=on_iteration,
                        record_population=record_population, base_dir=base_dir,
                        checkpoint=checkpoint, options=options, seeds=seeds,
                        constraints=constraints, verify_options=verify_options)
    if isinstance(backend, str) and backend.lower() == "auto":
        backend = "cpu"  # historical default for explicitly chosen manual algorithms
    if "fine_tuning" in cfg.algorithm:
        # optimize() is single-stage by contract; an ACTIVE fine_tuning key
        # would otherwise be silently ignored on the library path (the staged
        # pipeline is run_fine_tuning / the WebUI runjob dispatch).
        from .fine_tuning import resolve_fine_tuning
        if resolve_fine_tuning(cfg)[0] is not None:
            import warnings
            warnings.warn(
                "the active fine_tuning key is not executed by optimize(); "
                "call glade.run_fine_tuning(cfg, backend=...) for the staged "
                "macro -> substructure -> polish pipeline", stacklevel=2)
    if is_extend_mode(cfg):
        if algo != "DE":
            raise ValueError(
                f"{algo} is point-source only; extended-source runs use DE")
        return _optimize_extend(cfg, backend, on_iteration, de_overrides,
                                record_population, base_dir, checkpoint)

    problem = OptProblem(cfg)
    if problem.ndim == 0:
        raise ValueError(
            "configuration has no optimizable {lo, hi} parameters to search")

    if algo not in _ALGO_ALIASES.values():
        from ..plugins import run_plugin
        if checkpoint is not None or on_iteration is not None:
            raise ValueError("third-party searches manage their own progress and checkpoints")
        return run_plugin(problem, backend, algo, options, seeds, constraints, verify_options)
    if algo in {"HYBRID", "SUBSTRUCTURE"}:
        from .hybrid import run_hybrid
        return run_hybrid(problem, backend=backend, algorithm=algo, options=options,
                          seeds=seeds, constraints=constraints, verify_options=verify_options,
                          on_iteration=on_iteration, checkpoint=checkpoint,
                          record_population=record_population)
    if options is not None or len(seeds) or constraints or verify_options is not None:
        raise ValueError("options, seeds, constraints and verify_options require a research optimizer")

    obs = build_obs(cfg)
    loss_cfg = LossConfig.from_cfg(cfg)
    de_cfg = DEConfig.from_cfg(cfg)

    is_gpu = isinstance(backend, str) and backend.lower() == "gpu"
    objective = None
    vectorized = False
    if is_gpu:
        from .batched import BatchedGPUObjective, can_batch_gpu
        ok, _reason = can_batch_gpu(cfg)
        if ok:
            objective = BatchedGPUObjective(problem, obs, loss_cfg)
            vectorized = True
            de_cfg.gpu_vectorized = True   # whole population in one batched CUDA pass
    if objective is None:
        from ..micro_audit import auto_check_mode
        objective = Objective(
            problem, obs, loss_cfg, backend,
            auto_check=auto_check_mode(cfg.algorithm))
    single_process = is_gpu or not isinstance(backend, str)
    if single_process:
        de_cfg.workers = 1   # GPU/torch and explicit-object backends run single-process

    ck = prepare_checkpoint(checkpoint, cfg, problem, loss_cfg, backend, algo)

    if algo == "BIPOP-CMA-ES":
        from .cmaes import CMAESConfig, run_cmaes
        a_cfg = CMAESConfig.from_cfg(cfg)
        a_cfg.vectorized = vectorized
        if single_process:
            a_cfg.workers = 1
        result = run_cmaes(objective, problem.bounds, a_cfg,
                           on_iteration=on_iteration,
                           record_population=record_population,
                           checkpoint=ck)
    elif algo == "JSO":
        from .jso import JSOConfig, run_jso
        a_cfg = JSOConfig.from_cfg(cfg)
        a_cfg.vectorized = vectorized
        if single_process:
            a_cfg.workers = 1
        result = run_jso(objective, problem.bounds, a_cfg,
                         on_iteration=on_iteration,
                         record_population=record_population,
                         checkpoint=ck)
    else:
        if de_overrides:
            for k, v in de_overrides.items():
                setattr(de_cfg, k, v)
        result = run_de(objective, problem.bounds, de_cfg,
                        on_iteration=on_iteration,
                        record_population=record_population,
                        checkpoint=ck)

    return OptResult(
        x=result.x,
        loss=result.fun,
        fitted=problem.decode(result.x),
        scene=problem.make_scene(result.x),
        problem=problem,
        de=result,
        backend=backend if isinstance(backend, str) else getattr(backend, "name", "custom"),
        mode="point",
        algorithm=algo,
        checkpoint=ck,
    )


def _optimize_extend(cfg: GladeConfig,
                     backend: Union[str, Backend],
                     on_iteration: IterCallback,
                     de_overrides: Optional[dict],
                     record_population: bool,
                     base_dir: Optional[str],
                     checkpoint=None) -> OptResult:
    """Extended-source path: DE over a c2calc_each weighted loss.

    ``backend='cpu'|'glafic'`` drives glafic per candidate (process pool);
    ``backend='gpu'`` drives Rhongomyniad — batched over the whole population
    when the configuration allows it, else per candidate (single process).
    """
    from .extend import ExtendObjective, build_extend_spec
    from .loss import ExtendLossConfig

    name = str(backend if isinstance(backend, str)
               else getattr(backend, "name", "cpu")).lower()
    is_gpu = name == "gpu"

    problem = OptProblem(cfg, extend_mode=True)
    if problem.ndim == 0:
        raise ValueError(
            "configuration has no optimizable {lo, hi} parameters to search")

    spec = build_extend_spec(cfg, base_dir=base_dir)
    loss_cfg = ExtendLossConfig.from_cfg(cfg)
    de_cfg = DEConfig.from_cfg(cfg)

    objective = None
    if is_gpu:
        from .batched_extend import BatchedExtendGPUObjective, can_batch_extend_gpu
        ok, _reason = can_batch_extend_gpu(cfg)
        if ok:
            objective = BatchedExtendGPUObjective(problem, spec, loss_cfg)
            de_cfg.gpu_vectorized = True
        de_cfg.workers = 1     # CUDA is single-process either way
    if objective is None:
        objective = ExtendObjective(problem, spec, loss_cfg,
                                    backend=("gpu" if is_gpu else name))
    if de_overrides:
        for k, v in de_overrides.items():
            setattr(de_cfg, k, v)

    ck = prepare_checkpoint(checkpoint, cfg, problem, loss_cfg,
                            "gpu" if is_gpu else "cpu", "DE",
                            mode="extend", extend_spec=spec)
    result = run_de(objective, problem.bounds, de_cfg,
                    on_iteration=on_iteration,
                    record_population=record_population,
                    checkpoint=ck)
    best_components = objective.components_for(result.x)
    # NB: a temp point file (glade-arrays path) is intentionally left on disk so
    # the result figure / verification can re-read it; the caller owns cleanup.

    return OptResult(
        x=result.x,
        loss=result.fun,
        fitted=problem.decode(result.x),
        scene=problem.make_scene(result.x),
        problem=problem,
        de=result,
        backend=("gpu" if is_gpu else "cpu"),
        extend_spec=spec,
        extend_components=best_components,
        mode="extend",
        checkpoint=ck,
    )


def calcimage(cfg: GladeConfig,
              backend: Union[str, Backend] = "cpu") -> OptResult:
    """Find images at the representative parameter values WITHOUT optimizing.

    Every ``{lo, hi}`` parameter takes its search-space midpoint — the
    geometric mean for mass-like (log10) dimensions, the arithmetic mean
    otherwise, exactly the convention of the glade->glafic export — and the
    images are computed once: glafic on the CPU backends, Rhongomyniad on
    ``'gpu'``. Fully-locked configurations (no optimizable parameters) are
    the primary use case and are fine here. Returns an OptResult (so the
    triptych / verification / glade_output machinery applies unchanged) whose
    ``loss`` is the informative point-source loss at those values.
    """
    from ..format.validate import is_extend_mode
    if is_extend_mode(cfg):
        raise ValueError("calcimage is point-source only")
    from .backends import make_backend
    from .objective import point_source_loss

    problem = OptProblem(cfg)          # ndim == 0 (all locked) is allowed
    obs = build_obs(cfg)
    loss_cfg = LossConfig.from_cfg(cfg)
    x = np.array([0.5 * (d.lo + d.hi) for d in problem.dims], dtype=float)
    scene = problem.make_scene(x)
    b = backend if not isinstance(backend, str) else make_backend(backend)
    images = b.compute_images(scene)
    loss = float(point_source_loss(images, obs, loss_cfg, scene=scene))
    de = DEResult(x=x, fun=loss, nit=0, converged=True, history=[])
    return OptResult(
        x=x, loss=loss, fitted=problem.decode(x), scene=scene,
        problem=problem, de=de,
        backend=backend if isinstance(backend, str) else getattr(backend, "name", "custom"),
        mode="point", algorithm="CALCIMAGE")
