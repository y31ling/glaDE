"""Optimizer checkpoints: periodic autosave + exact resume (V0.8.2).

One :class:`Checkpointer` follows an optimizer loop (``run_de`` / ``run_cmaes``
/ ``run_jso``). Every ``every`` iterations the loop hands it its complete
internal state -- population, energies, RNG state, adaptation memories, loop
counters -- which is written atomically to ``path`` (a pickle of plain
Python / numpy values, never class instances, so the file survives code
changes) and then, optionally, reported to ``on_save`` so the caller can write
provisional deliverables (best_params.txt, glade_output, the result figure).

Resuming is exact: a loop given a Checkpointer whose file exists restores
that state and continues, and because the RNG state is part of it, the
continued run walks the SAME trajectory the uninterrupted run would have
walked (the tests assert bit-identical results). The file carries a
fingerprint of everything that defines the search -- backend, algorithm,
dimensions and bounds, loss, grid, cosmology, the non-execution algorithm
keys -- and a mismatch is a hard error rather than a silently spliced run;
execution-only keys (budgets, patience, workers, plotting) may change between
sessions, so a run can be resumed with a larger budget.

The cadence unit is the algorithm's own progress unit as printed in the run
log: DE generations, BIPOP-CMA-ES / jSO generations *of the base population*
(so a restart with a doubled lambda still saves at the same evaluation
cadence), MCMC steps. ``every=None`` means "a quarter of the run"
(``Iteration_autosave`` absent), ``0`` disables the periodic saves -- the
completed state is still written once at the end, which is what lets a
``de+mcmc`` run resume straight into its MCMC phase.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

#: on-disk format version; bump when the payload layout changes
FORMAT = 1

#: the .dat key (canonical spelling; aliases in core.format.schema)
KEY = "Iteration_autosave"

# Algorithm keys that steer how a run is executed but not what it searches.
# They are left OUT of the fingerprint so a resumed run may change them --
# raising DE_MAXITER to continue a finished search, say. Everything else in
# cfg.algorithm is fingerprinted, so the blacklist is the safe direction.
EXEC_ONLY_KEYS = frozenset({
    "DE_MAXITER", "DE_POLISH", "DE_WORKERS", "DE_ATOL", "DE_TOL",
    "EARLY_STOPPING", "EARLY_STOP_PATIENCE",
    "CMAES_MAXEVALS", "CMAES_RESTARTS", "CMAES_TOLFUN", "CMAES_TOLX",
    "CMAES_WORKERS", "CMAES_STOP_AT_LOSS", "CMAES_EARLY_STOPPING",
    "CMAES_EARLY_STOP_PATIENCE", "CMAES_ATOL", "CMAES_TOL",
    "JSO_MAXEVALS", "JSO_WORKERS",
    KEY, "Draw_Graph", "draw_interval", "PRINT_INTERVAL", "COMPARE_GRAPH",
    "SHOW_2SIGMA", "OUTPUT_PREFIX", "glafic_verified", "chunk_size",
    "MCMC_ENABLED", "MCMC_NWALKERS", "MCMC_NSTEPS", "MCMC_BURNIN", "MCMC_THIN",
    "MCMC_PERTURBATION", "MCMC_PROGRESS", "MCMC_WORKERS", "MCMC_MOVES",
    "MCMC_INIT_COV",
})


def autosave_interval(algorithm_keys: dict, total: int) -> int:
    """The autosave cadence for a run of ``total`` iterations.

    ``Iteration_autosave`` when set (``0`` = periodic saves off), else a
    quarter of the run (at least 1).
    """
    raw = algorithm_keys.get(KEY) if algorithm_keys else None
    if raw is None:
        return max(1, int(total) // 4)
    return max(0, int(raw))


def config_fingerprint(problem, backend, loss_cfg, algorithm: str) -> str:
    """16 hex chars over everything that defines the search.

    Besides the search dimensions this covers the OBSERVATIONS and every
    fixed model value (components, source): a checkpoint's stored population
    energies were scored against them, so editing the data or pinning a
    parameter between sessions is a different search, not a continuation.
    """
    cfg = problem.cfg
    algo = {k: v for k, v in cfg.algorithm.items() if k not in EXEC_ONLY_KEYS}
    name = backend if isinstance(backend, str) else getattr(backend, "name", "custom")
    parts = [str(name), str(algorithm),
             f"extend={int(bool(getattr(problem, 'extend_mode', False)))}",
             repr(sorted(algo.items(), key=lambda kv: kv[0])),
             repr(sorted(getattr(cfg, "grid", {}).items())),
             repr(sorted(getattr(cfg, "cosmology", {}).items())),
             repr(sorted(getattr(cfg, "redshifts", {}).items())),
             repr(sorted(getattr(cfg, "obs", {}).items())),
             repr(sorted(getattr(cfg, "source", {}).items())),
             repr(loss_cfg)]
    parts += [f"{c.index}|{c.name}|{c.type}|{c.z!r}|{list(c.params)!r}|"
              f"{getattr(c, 'category_override', None)!r}"
              for c in getattr(cfg, "components", [])]
    parts += [f"{d.label}|{d.lo!r}|{d.hi!r}|{int(bool(d.log))}"
              for d in problem.dims]
    return hashlib.sha1("\n".join(parts).encode()).hexdigest()[:16]


def light_history(history) -> list:
    """The per-iteration history without its population arrays.

    ``record_population=True`` keeps every generation's population in memory
    (hundreds of MB on a long run); pickling that at every autosave would
    dominate the cost, so the checkpoint keeps only ``iteration`` /
    ``best_energy`` per entry. Resumed history entries from before the
    resume point therefore carry no ``population`` key.
    """
    return [{k: v for k, v in h.items() if k != "population"} for h in history]


@dataclass
class Snapshot:
    """What an autosave hands to ``Checkpointer.on_save``."""
    algorithm: str
    iteration: int
    n_evals: int
    best_x: np.ndarray          # search space (mass dims log10)
    best_f: float
    path: str
    complete: bool = False
    #: filled in by core.optimize.optimize(): the provisional OptResult
    result: object = None


@dataclass
class Checkpointer:
    """Autosave / resume state for one optimizer loop (see module doc)."""
    path: str
    #: cadence in iterations; None = a quarter of the run, 0 = final save only
    every: Optional[int] = None
    fingerprint: Optional[str] = None
    on_save: Optional[Callable[[Snapshot], None]] = None
    #: restore from an existing file (False = overwrite it)
    resume: bool = True
    #: caller-owned state saved alongside (e.g. fine_tuning's basin archive)
    extra: Optional[Callable[[], object]] = None
    algorithm: str = ""
    #: ``(best_x, best_f, iteration) -> object`` attached to each Snapshot as
    #: ``result`` (core.optimize.optimize installs a provisional OptResult)
    result_factory: Optional[Callable] = None
    # -- runtime bookkeeping (not constructor arguments) --
    last_evals: int = field(default=0, init=False)
    saves: int = field(default=0, init=False)
    resumed_iteration: Optional[int] = field(default=None, init=False)
    loaded: Optional[dict] = field(default=None, init=False, repr=False)

    def exists(self) -> bool:
        return os.path.isfile(self.path)

    # -- reading ------------------------------------------------------------
    def peek(self) -> Optional[dict]:
        """The stored payload (no checks), or None when there is no file."""
        if not self.exists():
            return None
        with open(self.path, "rb") as fh:
            return pickle.load(fh)

    def load(self) -> Optional[dict]:
        """The stored payload if this loop may resume from it, else None.

        Raises ``ValueError`` when the file was written by another algorithm
        or against a different search (fingerprint), or in an unknown format.
        """
        if not self.resume:
            return None
        state = self.peek()
        if state is None:
            return None
        if state.get("format") != FORMAT:
            raise ValueError(
                f"checkpoint {self.path} is format {state.get('format')!r}; this "
                f"GLADE reads format {FORMAT}. Move the file aside to start over.")
        if self.algorithm and state.get("algorithm") != self.algorithm:
            raise ValueError(
                f"checkpoint {self.path} was written by {state.get('algorithm')} "
                f"but this run uses {self.algorithm}. Move the file aside (or "
                f"pass --fresh) to start over.")
        old = state.get("fingerprint")
        if self.fingerprint is not None and old is not None and old != self.fingerprint:
            raise ValueError(
                f"checkpoint {self.path} was written against search {old} but "
                f"this config is {self.fingerprint}: the bounds, backend, loss, "
                f"grid or a non-execution algorithm key changed since it was "
                f"written. Resuming would continue a different search. Move the "
                f"file aside (or pass --fresh) to start over.")
        self.loaded = state
        self.last_evals = int(state.get("n_evals", 0))
        self.resumed_iteration = int(state.get("iteration", 0))
        return state

    # -- cadence --------------------------------------------------------------
    def resolve_every(self, algorithm_keys: Optional[dict], total: int) -> int:
        """Fix ``every`` (None -> a quarter of ``total``) and return it."""
        if self.every is None:
            self.every = autosave_interval(algorithm_keys or {}, total)
        return int(self.every)

    def due(self, iteration: int, n_evals: Optional[int] = None,
            unit: int = 1) -> bool:
        """Is a periodic save due after this iteration?

        With ``n_evals`` the cadence is ``every * unit`` evaluations since the
        last save (the base-population generation for the variable-population
        algorithms); without it, every ``every``-th iteration.
        """
        if not self.every or self.every <= 0:
            return False
        if n_evals is not None:
            return n_evals - self.last_evals >= self.every * max(int(unit), 1)
        return iteration % int(self.every) == 0

    # -- writing --------------------------------------------------------------
    def save(self, *, algorithm: str, iteration: int, n_evals: int,
             best_x, best_f: float, state: dict, history=None,
             complete: bool = False) -> str:
        """Write the checkpoint atomically; report a periodic save to ``on_save``."""
        payload = {
            "format": FORMAT,
            "algorithm": algorithm,
            "fingerprint": self.fingerprint,
            "iteration": int(iteration),
            "n_evals": int(n_evals),
            "best_x": np.asarray(best_x, dtype=float).copy(),
            "best_f": float(best_f),
            "complete": bool(complete),
            "saved_at": time.time(),
            "state": state,
            "history": history,
            "extra": (self.extra() if self.extra is not None else None),
        }
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(payload, fh, protocol=4)
        os.replace(tmp, self.path)          # never a torn checkpoint on disk
        self.last_evals = int(n_evals)
        self.saves += 1
        if self.on_save is not None and not complete:
            snap = Snapshot(algorithm=algorithm, iteration=int(iteration),
                            n_evals=int(n_evals),
                            best_x=payload["best_x"], best_f=float(best_f),
                            path=self.path, complete=False)
            try:
                if self.result_factory is not None:
                    snap.result = self.result_factory(payload["best_x"],
                                                      float(best_f), int(iteration))
                self.on_save(snap)
            except Exception as exc:  # noqa: BLE001 - deliverables are best-effort
                print(f"  [warn] autosave callback failed: "
                      f"{type(exc).__name__}: {exc}", flush=True)
        return self.path


def rng_state(rng: np.random.Generator) -> dict:
    return rng.bit_generator.state


def restore_rng(rng: np.random.Generator, state: dict) -> None:
    rng.bit_generator.state = state


def objective_state(objective) -> Optional[dict]:
    """Per-run objective state (e.g. the batched GPU audit gate), if any."""
    fn = getattr(objective, "state_dict", None)
    return fn() if callable(fn) else None


def restore_objective(objective, state) -> None:
    fn = getattr(objective, "load_state_dict", None)
    if callable(fn) and state is not None:
        fn(state)
