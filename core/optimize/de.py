"""The Differential Evolution loop with early stopping.

Faithfully reproduces the legacy ``solver.__next__()`` loop: per-iteration best
tracking, an early-stop counter that needs ``EARLY_STOP_PATIENCE`` consecutive
within-tolerance iterations, and an optional per-iteration callback (used for
plotting / history).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.optimize._differentialevolution import DifferentialEvolutionSolver

from ..format.config import GladeConfig
from .checkpoint import (Checkpointer, light_history, objective_state,
                         restore_objective, restore_rng, rng_state)


@dataclass
class DEConfig:
    maxiter: int = 650
    popsize: int = 64
    atol: float = 1e-4
    tol: float = 1e-4
    seed: int = 42
    polish: bool = True
    workers: int = 1
    early_stopping: bool = True
    early_stop_patience: int = 30
    gpu_vectorized: bool = False   # objective handles the whole population (batched GPU)

    @classmethod
    def from_cfg(cls, cfg: GladeConfig) -> "DEConfig":
        a = cfg.algorithm
        return cls(
            maxiter=int(a.get("DE_MAXITER", 650)),
            popsize=int(a.get("DE_POPSIZE", 64)),
            atol=float(a.get("DE_ATOL", 1e-4)),
            tol=float(a.get("DE_TOL", 1e-4)),
            seed=int(a.get("DE_SEED", 42)),
            polish=bool(a.get("DE_POLISH", True)),
            workers=int(a.get("DE_WORKERS", 1)),
            early_stopping=bool(a.get("EARLY_STOPPING", True)),
            early_stop_patience=int(a.get("EARLY_STOP_PATIENCE", 30)),
        )


@dataclass
class DEResult:
    x: np.ndarray
    fun: float
    nit: int
    converged: bool
    history: list  # list of dicts: {iteration, best_energy, population}


# callback(iteration, population, best_energy, population_energies) -> None
# `population` is in real search space (mass dims are log10); energies align row-wise.
IterCallback = Optional[Callable[[int, np.ndarray, float, np.ndarray], None]]


def run_de(objective, bounds, cfg: DEConfig,
           on_iteration: IterCallback = None,
           record_population: bool = True,
           checkpoint: Optional[Checkpointer] = None) -> DEResult:
    """Differential Evolution over ``bounds``.

    ``checkpoint`` (V0.8.2) autosaves the solver state every
    ``checkpoint.every`` generations and, when its file already exists,
    resumes from it -- population, energies, RNG state and the early-stop
    counter included, so the continued run is the run the uninterrupted one
    would have been (same-seed bit-identical). A checkpoint marked complete
    returns its result without evaluating anything.
    """
    # Pin updating='deferred' on EVERY path (GPU-batched, GPU/CPU per-candidate,
    # and multi-worker). scipy's default for a single-process solver is
    # 'immediate', which advances the population mid-generation and therefore
    # produces a DIFFERENT same-seed DE trajectory than the batched-GPU and
    # multi-worker paths (both of which require 'deferred'). Forcing 'deferred'
    # everywhere preserves the project's same-seed cross-backend parity invariant:
    # the same config + seed walks an identical trajectory regardless of backend
    # or worker count. 'deferred' is valid for workers==1 (serial, one population
    # update per generation).
    if cfg.gpu_vectorized:
        workers, updating, vectorized = 1, "deferred", True
    else:
        workers = cfg.workers if cfg.workers else 1
        updating = "deferred"
        vectorized = False

    solver = DifferentialEvolutionSolver(
        objective,
        list(bounds),
        maxiter=cfg.maxiter,
        popsize=cfg.popsize,
        atol=cfg.atol,
        tol=cfg.tol,
        rng=np.random.default_rng(cfg.seed),
        polish=cfg.polish,
        disp=False,
        workers=workers,
        updating=updating,
        vectorized=vectorized,
    )

    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)

    def _real_population() -> np.ndarray:
        """Population in real search space. scipy stores it normalized to [0,1]."""
        pop = solver.population.copy()
        if pop.size and pop.max() <= 1.0 + 1e-9 and pop.min() >= -1e-9:
            return lb + pop * (ub - lb)
        return pop

    history: list = []

    def _emit(iteration: int, best: float) -> None:
        pop = _real_population()
        energies = np.array(solver.population_energies, dtype=float).copy()
        if record_population:
            history.append({"iteration": iteration, "best_energy": best,
                            "population": pop})
        else:
            history.append({"iteration": iteration, "best_energy": best})
        if on_iteration is not None:
            on_iteration(iteration, pop, best, energies)

    # --- checkpoint: cadence + resume ------------------------------------
    resumed = None
    if checkpoint is not None:
        checkpoint.algorithm = checkpoint.algorithm or "DE"
        every = checkpoint.resolve_every(None, cfg.maxiter)
        resumed = checkpoint.load()
        if resumed is None:
            print(f"  [autosave] DE state every {every} generation(s) -> "
                  f"{checkpoint.path}" if every else
                  f"  [autosave] periodic saves off; final DE state -> "
                  f"{checkpoint.path}", flush=True)

    def _solver_state(iteration, previous, converged_count, best_energy,
                      converged):
        return {
            "population": np.array(solver.population, dtype=float).copy(),
            "energies": np.array(solver.population_energies, dtype=float).copy(),
            "feasible": np.array(solver.feasible, dtype=bool).copy(),
            "constraint_violation": np.array(solver.constraint_violation,
                                             dtype=float).copy(),
            "rng": rng_state(solver.random_number_generator),
            # scipy >= 1.15 draws mutation partners by shuffling ONE persistent
            # index array in place (_select_samples); its current order is
            # state, not a function of the RNG alone
            "sample_index": (np.array(solver._random_population_index).copy()
                             if hasattr(solver, "_random_population_index")
                             else None),
            "scale": solver.scale,
            "nfev": int(solver._nfev),
            "iteration": int(iteration),
            "previous": float(previous),
            "converged_count": int(converged_count),
            "best_energy": float(best_energy),
            "converged": bool(converged),
            "objective": objective_state(objective),
        }

    def _save(iteration, previous, converged_count, best_energy, converged,
              complete=False):
        # solver.x is the promoted best (population[0]) scaled by scipy's own
        # formula -- the same array DEResult.x reports, bit for bit.
        # scipy counts one _nfev per vectorized call, i.e. per generation on
        # the batched GPU rail -- report candidate evaluations either way.
        n_evals = int(solver._nfev) * (int(solver.num_population_members)
                                       if cfg.gpu_vectorized else 1)
        st = _solver_state(iteration, previous, converged_count,
                           best_energy, converged)
        # the last generation that actually ran: an early stop leaves
        # `iteration` AT it, a budget exit one past it (the nit convention)
        st["last_generation"] = int(iteration if converged else iteration - 1)
        checkpoint.save(
            algorithm="DE", iteration=iteration, n_evals=n_evals,
            best_x=np.asarray(solver.x, dtype=float), best_f=float(best_energy),
            state=st, history=light_history(history), complete=complete)

    if resumed is not None:
        st = resumed["state"]
        pop = np.asarray(st["population"], dtype=float)
        if pop.shape != solver.population.shape:
            raise ValueError(
                f"checkpoint {checkpoint.path} holds a {pop.shape} population "
                f"but this run needs {solver.population.shape} (DE_POPSIZE or "
                f"the dimensions changed). Move the file aside to start over.")
        solver.population[...] = pop
        solver.population_energies[...] = np.asarray(st["energies"], dtype=float)
        solver.feasible[...] = np.asarray(st["feasible"], dtype=bool)
        solver.constraint_violation[...] = np.asarray(
            st["constraint_violation"], dtype=float)
        restore_rng(solver.random_number_generator, st["rng"])
        if st.get("sample_index") is not None and hasattr(
                solver, "_random_population_index"):
            solver._random_population_index[...] = np.asarray(st["sample_index"])
        if st.get("scale") is not None:
            solver.scale = st["scale"]
        solver._nfev = int(st["nfev"])
        restore_objective(objective, st.get("objective"))
        history = list(resumed.get("history") or [])
        best_energy = float(st["best_energy"])
        previous = float(st["previous"])
        converged_count = int(st["converged_count"])
        converged = bool(st["converged"])
        iteration = int(st["iteration"])
        if resumed.get("complete"):
            # a finished run: `iteration` is the nit it reported (one past the
            # last generation when the budget ended it). It goes on only when
            # the budget was raised, or when an early-stopped run is resumed
            # with early stopping switched off / its patience raised.
            last_gen = int(st.get("last_generation",
                                  iteration if converged else iteration - 1))
            # an early stop holds only while the criterion that produced it
            # is still in force: EARLY_STOPPING on and the patience not raised
            still_converged = (converged and cfg.early_stopping
                               and converged_count >= cfg.early_stop_patience)
            if still_converged or last_gen + 1 > cfg.maxiter:
                print(f"  [resume] {checkpoint.path}: DE already finished "
                      f"(nit {iteration}, loss {best_energy:.6g}); nothing to "
                      f"optimize", flush=True)
                return DEResult(x=np.asarray(resumed["best_x"], dtype=float),
                                fun=float(resumed["best_f"]), nit=iteration,
                                converged=converged, history=history)
            print(f"  [resume] {checkpoint.path}: DE finished at generation "
                  f"{last_gen} (best {best_energy:.6g}); continuing to "
                  f"DE_MAXITER = {cfg.maxiter}"
                  + (" with the early-stop criterion relaxed" if converged
                     else ""), flush=True)
            converged = False
            iteration = last_gen + 1
        else:
            print(f"  [resume] {checkpoint.path}: continuing DE from generation "
                  f"{iteration} (best {best_energy:.6g}, {solver._nfev} "
                  f"evaluations so far)", flush=True)
            iteration += 1
    else:
        best_energy = float(np.min(solver.population_energies))
        _emit(0, best_energy)
        iteration = 1
        previous = best_energy
        converged_count = 0
        converged = False

    while iteration <= cfg.maxiter:
        next_gen = solver.__next__()
        best_energy = float(np.min(solver.population_energies))

        abs_change = abs(best_energy - previous)
        if abs(previous) > 1e-10 and math.isfinite(previous):
            rel_change = abs_change / abs(previous)
        else:
            rel_change = float("inf")
        within_tol = (abs_change < cfg.atol) or (rel_change < cfg.tol)

        if cfg.early_stopping:
            if within_tol:
                converged_count += 1
                if converged_count >= cfg.early_stop_patience:
                    converged = True
                    _emit(iteration, best_energy)
                    break
            else:
                converged_count = 0

        _emit(iteration, best_energy)
        previous = best_energy

        if next_gen is None:        # solver's own convergence
            converged = True
            break
        if checkpoint is not None and checkpoint.due(iteration):
            _save(iteration, previous, converged_count, best_energy, converged)
        iteration += 1

    # the loop leaves `iteration` at the last generation that ran or, when the
    # budget ended it, one past it -- the historical `nit` convention, which
    # the completed checkpoint records so a resumed result is identical
    if checkpoint is not None:
        _save(iteration, previous, converged_count, best_energy, converged,
              complete=True)

    return DEResult(
        x=np.asarray(solver.x, dtype=float),
        fun=float(np.min(solver.population_energies)),
        nit=iteration,
        converged=converged,
        history=history,
    )
