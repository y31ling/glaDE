"""jSO (Brest, Sepesy Maucec, Boskovic — CEC 2017) for the point-source rail.

A faithful implementation of the jSO algorithm (the winner-class iL-SHADE /
L-SHADE descendant; pseudo-code Algorithm 1 of the paper, vendored at
exception/jSO_CEC2017.pdf, cross-checked against Brest's reference C++):

* NP_init = round(25 * ln(D) * sqrt(D))  (NATURAL log), NP_min = 4, linear
  population size reduction (LPSR) with NP-truncation of the worst;
* success-history memories M_F (init 0.3) / M_CR (init 0.8) of size H = 5;
  reading the LAST slot always yields the fixed terminal pair (0.9, 0.9);
  updates use the weighted Lehmer mean for BOTH F and CR, averaged with the
  old slot value (iL-SHADE), with the CR terminal (⊥ = -1) rule;
* DE/current-to-pBest-w/1/bin: v = x + Fw*(x_pbest - x) + F*(x_r1 - x_r2),
  Fw = 0.7F / 0.8F / 1.2F for nfes < 0.2/0.4/otherwise of max_nfes; r2 drawn
  from population ∪ archive (|A| = NP, random replacement when full);
* p_best rate decays linearly 0.25 -> 0.125 with nfes; p_num >= 2;
* jSO clamps: CR >= 0.7 (nfes < 0.25 max), CR >= 0.6 (< 0.5 max);
  F <= 0.7 (nfes < 0.6 max); F ~ Cauchy(M_F, 0.1) redrawn while <= 0,
  clipped at 1; CR ~ N(M_CR, 0.1) clipped to [0, 1];
* bound repair by midpoint reflection toward the parent;
* selection: child replaces parent on <=; success sets / archive on < only.

Evaluation goes through :class:`core.optimize.evaluator.PopulationEvaluator`
(multi-process CPU/glafic objective, or the batched Rhongomyniad GPU
objective with ``vectorized=True``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..format.config import GladeConfig
from .checkpoint import (Checkpointer, light_history, objective_state,
                         restore_objective, restore_rng, rng_state)
from .evaluator import PopulationEvaluator

IterCallback = Optional[Callable[[int, np.ndarray, float, np.ndarray], None]]


@dataclass
class JSOConfig:
    maxevals: int = 0            # 0 -> 10000 * ndim (CEC convention)
    seed: int = 42
    np_init: int = 0             # 0 -> round(25 ln(D) sqrt(D))
    np_min: int = 4
    h: int = 5
    arc_rate: float = 1.0
    pbest_max: float = 0.25
    workers: int = 1
    vectorized: bool = False

    def budget_for(self, D: int) -> int:
        """Total evaluation budget for a ``D``-dimensional search."""
        return self.maxevals if self.maxevals > 0 else 10000 * D

    def np_init_for(self, D: int) -> int:
        """The initial population size (CEC 2017 formula unless overridden)."""
        np_init = (self.np_init if self.np_init > 0
                   else int(round(25.0 * math.log(D) * math.sqrt(D))) if D > 1
                   else 25)
        return max(np_init, self.np_min, 4)

    @classmethod
    def from_cfg(cls, cfg: GladeConfig) -> "JSOConfig":
        a = cfg.algorithm
        return cls(
            maxevals=int(a.get("JSO_MAXEVALS", 0)),
            seed=int(a.get("JSO_SEED", a.get("DE_SEED", 42))),
            np_init=int(a.get("JSO_NP_INIT", 0)),
            np_min=int(a.get("JSO_NP_MIN", 4)),
            h=int(a.get("JSO_H", 5)),
            arc_rate=float(a.get("JSO_ARC_RATE", 1.0)),
            pbest_max=float(a.get("JSO_PBEST_MAX", 0.25)),
            workers=int(a.get("JSO_WORKERS", a.get("DE_WORKERS", 1))),
        )


@dataclass
class JSOResult:
    x: np.ndarray
    fun: float
    nit: int
    converged: bool
    history: list = field(default_factory=list)
    n_evals: int = 0


def _lehmer(values: np.ndarray, weights: np.ndarray) -> float:
    num = float(np.sum(weights * values * values))
    den = float(np.sum(weights * values))
    return num / den if den != 0.0 else 0.0


def run_jso(objective, bounds, cfg: JSOConfig,
            on_iteration: IterCallback = None,
            record_population: bool = True,
            checkpoint: Optional[Checkpointer] = None) -> JSOResult:
    """jSO over ``bounds`` (search space; mass dims already log10).

    ``checkpoint`` (V0.8.2) autosaves the population, its losses, the
    archive, the F/CR success-history memories, the evaluation counter and
    the RNG every ``checkpoint.every`` initial-population generations
    (``every * NP_init`` evaluations) and resumes from an existing file
    bit-identically. A completed checkpoint returns its result at once.
    """
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    D = len(bounds)
    rng = np.random.default_rng(cfg.seed)
    max_nfes = cfg.budget_for(D)
    np_init = cfg.np_init_for(D)
    H = max(int(cfg.h), 1)

    NP = np_init
    X = lb + rng.uniform(size=(NP, D)) * (ub - lb)
    history: list = []
    it = 0

    M_F = np.full(H, 0.3)
    M_CR = np.full(H, 0.8)
    k_pos = 0
    archive = np.empty((0, D))
    arc_size = int(round(cfg.arc_rate * NP))

    # --- checkpoint: cadence + resume ------------------------------------
    resumed = None
    if checkpoint is not None:
        checkpoint.algorithm = checkpoint.algorithm or "JSO"
        every = checkpoint.resolve_every(None, max(1, max_nfes // np_init))
        resumed = checkpoint.load()
        if resumed is None:
            print(f"  [autosave] jSO state every {every} initial-population "
                  f"generation(s) = {every * np_init:,} evaluations -> "
                  f"{checkpoint.path}" if every else
                  f"  [autosave] periodic saves off; final jSO state -> "
                  f"{checkpoint.path}", flush=True)

    with PopulationEvaluator(objective, vectorized=cfg.vectorized,
                             workers=cfg.workers) as evalf:
        def _state() -> dict:
            return {"X": X.copy(), "F_pop": np.asarray(F_pop, dtype=float).copy(),
                    "NP": int(NP), "archive": archive.copy(),
                    "arc_size": int(arc_size), "M_F": M_F.copy(),
                    "M_CR": M_CR.copy(), "k_pos": int(k_pos), "nfes": int(nfes),
                    "it": int(it), "rng": rng_state(rng),
                    "objective": objective_state(objective)}

        def _save(complete=False):
            k = int(np.argmin(F_pop))
            checkpoint.save(algorithm="JSO", iteration=it, n_evals=evalf.n_evals,
                            best_x=X[k], best_f=float(F_pop[k]), state=_state(),
                            history=light_history(history), complete=complete)

        if resumed is not None:
            st = resumed["state"]
            X = np.asarray(st["X"], dtype=float).copy()
            if X.shape[1] != D:
                raise ValueError(
                    f"checkpoint {checkpoint.path} holds {X.shape[1]}-dim "
                    f"candidates but this run has {D} dimensions. Move the "
                    f"file aside to start over.")
            F_pop = np.asarray(st["F_pop"], dtype=float).copy()
            NP = int(st["NP"])
            archive = np.asarray(st["archive"], dtype=float).copy()
            arc_size = int(st["arc_size"])
            M_F = np.asarray(st["M_F"], dtype=float).copy()
            M_CR = np.asarray(st["M_CR"], dtype=float).copy()
            k_pos = int(st["k_pos"])
            nfes = int(st["nfes"])
            it = int(st["it"])
            restore_rng(rng, st["rng"])
            restore_objective(objective, st.get("objective"))
            evalf.n_evals = int(resumed["n_evals"])
            history = list(resumed.get("history") or [])
            if resumed.get("complete") and nfes >= max_nfes:
                print(f"  [resume] {checkpoint.path}: jSO already finished at "
                      f"generation {it} (loss {float(resumed['best_f']):.6g}); "
                      f"nothing to optimize", flush=True)
                return JSOResult(x=np.asarray(resumed["best_x"], dtype=float),
                                 fun=float(resumed["best_f"]), nit=it,
                                 converged=True, history=history,
                                 n_evals=int(resumed["n_evals"]))
            if resumed.get("complete"):
                print(f"  [resume] {checkpoint.path}: jSO finished its previous "
                      f"budget at {nfes} evaluations (best "
                      f"{float(np.min(F_pop)):.6g}); continuing under the new "
                      f"budget of {max_nfes:,} (the population has already "
                      f"shrunk to NP {NP})", flush=True)
            else:
                print(f"  [resume] {checkpoint.path}: continuing jSO from "
                      f"generation {it} (NP {NP}, best "
                      f"{float(np.min(F_pop)):.6g}, {nfes} evaluations so far)",
                      flush=True)
        else:
            F_pop = evalf(X)
            nfes = NP

        def emit(pop, fvals):
            nonlocal it
            it += 1
            best = float(np.min(fvals))
            if record_population:
                history.append({"iteration": it, "best_energy": best,
                                "population": pop.copy()})
            else:
                history.append({"iteration": it, "best_energy": best})
            if on_iteration is not None:
                on_iteration(it, pop.copy(), best,
                             np.asarray(fvals, dtype=float).copy())

        if resumed is None:
            emit(X, F_pop)

        while nfes < max_nfes:
            order = np.argsort(F_pop, kind="stable")
            frac = nfes / max_nfes
            p_rate = cfg.pbest_max * (1.0 - 0.5 * frac)
            p_num = max(2, int(round(NP * p_rate)))
            p_num = min(p_num, NP)

            # --- per-individual F / CR from the success-history memory ------
            r = rng.integers(0, H, NP)
            mu_F = M_F[r].copy()
            mu_CR = M_CR[r].copy()
            terminal_slot = (r == H - 1)
            mu_F[terminal_slot] = 0.9      # fixed last-slot pair (iL-SHADE)
            mu_CR[terminal_slot] = 0.9

            CR = rng.normal(mu_CR, 0.1)
            CR = np.clip(CR, 0.0, 1.0)
            CR[mu_CR < 0.0] = 0.0          # terminal (⊥) memory -> CR = 0
            if frac < 0.25:
                CR = np.maximum(CR, 0.7)
            elif frac < 0.50:
                CR = np.maximum(CR, 0.6)

            Fs = np.empty(NP)
            for i in range(NP):
                f = mu_F[i] + 0.1 * math.tan(math.pi * (rng.uniform() - 0.5))
                while f <= 0.0:
                    f = mu_F[i] + 0.1 * math.tan(math.pi * (rng.uniform() - 0.5))
                Fs[i] = min(f, 1.0)
            if frac < 0.60:
                Fs = np.minimum(Fs, 0.7)

            if frac < 0.20:
                Fw = 0.7 * Fs
            elif frac < 0.40:
                Fw = 0.8 * Fs
            else:
                Fw = 1.2 * Fs

            # --- mutation: DE/current-to-pBest-w/1 --------------------------
            n_arch = archive.shape[0]
            pb_idx = order[rng.integers(0, p_num, NP)]
            r1 = np.empty(NP, dtype=int)
            r2 = np.empty(NP, dtype=int)   # index into pop (0..NP-1) or archive (NP..)
            for i in range(NP):
                a = int(rng.integers(0, NP))
                while a == i:
                    a = int(rng.integers(0, NP))
                b = int(rng.integers(0, NP + n_arch))
                while b == i or b == a:
                    b = int(rng.integers(0, NP + n_arch))
                r1[i], r2[i] = a, b
            X_r2 = np.where((r2 < NP)[:, None], X[np.minimum(r2, NP - 1)],
                            archive[np.maximum(r2 - NP, 0)] if n_arch
                            else X[np.minimum(r2, NP - 1)])
            V = (X + Fw[:, None] * (X[pb_idx] - X)
                 + Fs[:, None] * (X[r1] - X_r2))

            # --- binomial crossover with guaranteed jrand -------------------
            cross = rng.uniform(size=(NP, D)) <= CR[:, None]
            jrand = rng.integers(0, D, NP)
            cross[np.arange(NP), jrand] = True
            U = np.where(cross, V, X)

            # --- bound repair: midpoint toward the parent -------------------
            low = U < lb[None, :]
            high = U > ub[None, :]
            U = np.where(low, (lb[None, :] + X) / 2.0, U)
            U = np.where(high, (ub[None, :] + X) / 2.0, U)

            # --- evaluate + select ------------------------------------------
            F_trial = evalf(U)
            nfes += NP

            improved = F_trial < F_pop           # strict: success sets + archive
            accepted = F_trial <= F_pop          # ties also replace the parent
            if np.any(improved):
                S_F = Fs[improved]
                S_CR = CR[improved]
                d_f = np.abs(F_pop[improved] - F_trial[improved])
                # archive the replaced parents (random overwrite when full)
                for parent in X[improved]:
                    if archive.shape[0] < arc_size:
                        archive = np.vstack([archive, parent[None, :]])
                    elif arc_size > 0:
                        archive[int(rng.integers(0, arc_size))] = parent

                # --- memory update (weighted Lehmer + iL-SHADE averaging) --
                wsum = float(np.sum(d_f))
                if wsum > 0.0:
                    w = d_f / wsum
                    new_F = _lehmer(S_F, w)
                    M_F[k_pos] = (new_F + M_F[k_pos]) / 2.0
                    if M_CR[k_pos] < 0.0 or float(np.max(S_CR)) <= 0.0:
                        M_CR[k_pos] = -1.0          # terminal ⊥ (sticky)
                    else:
                        new_CR = _lehmer(S_CR, w)
                        M_CR[k_pos] = (new_CR + M_CR[k_pos]) / 2.0
                    k_pos = (k_pos + 1) % H

            X = np.where(accepted[:, None], U, X)
            F_pop = np.where(accepted, F_trial, F_pop)

            # --- LPSR --------------------------------------------------------
            np_next = int(round((cfg.np_min - np_init) / max_nfes * nfes
                          + np_init))
            np_next = max(np_next, cfg.np_min)
            if np_next < NP:
                keep = np.argsort(F_pop, kind="stable")[:np_next]
                X = X[keep]
                F_pop = F_pop[keep]
                NP = np_next
                arc_size = int(round(cfg.arc_rate * NP))
                if archive.shape[0] > arc_size:
                    sel = rng.permutation(archive.shape[0])[:arc_size]
                    archive = archive[sel]

            emit(X, F_pop)
            if checkpoint is not None and checkpoint.due(it, evalf.n_evals,
                                                         np_init):
                _save()

        total = evalf.n_evals
        if checkpoint is not None:
            _save(complete=True)

    k = int(np.argmin(F_pop))
    return JSOResult(x=X[k].copy(), fun=float(F_pop[k]), nit=it,
                     converged=True, history=history, n_evals=total)
