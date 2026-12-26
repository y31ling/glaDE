"""BIPOP-CMA-ES (Hansen 2009) for the point-source optimization rail.

A faithful self-contained implementation — no external CMA library — of the
(mu/mu_w, lambda)-CMA-ES core (Hansen's tutorial, arXiv:1604.00772, incl. the
exact hsig indicator and the (1-hsig)*c_c*(2-c_c)*C covariance correction)
under the BI-POPulation restart strategy: interlaced "large" (IPOP doubling,
lambda = 2^k * lambda_def, fixed sigma0) and "small" (lambda in
[lambda_def, lambda_large/2] with U^2-distributed exponent, sigma0 scaled by
10^(-2U)) regimes, each restart taking whichever regime has consumed fewer
evaluations so far; the first (default) run is charged to the small budget;
the whole search stops after 9 large restarts or when the evaluation budget
is exhausted.

The search runs in normalized [0,1]^n coordinates (mass-like dimensions are
already log10 in the OptProblem search space, exactly as for DE). Box
constraints are handled by clip-repair + a quadratic penalty on the repaired
distance (Hansen's recommended simple scheme): candidates are RANKED by the
penalized value while the best-so-far tracks the raw loss of the repaired
(feasible) point.

Evaluation goes through :class:`core.optimize.evaluator.PopulationEvaluator`,
so the same loop drives the multi-process CPU/glafic objective and the
batched Rhongomyniad GPU objective (``vectorized=True``).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..format.config import GladeConfig
from .checkpoint import (Checkpointer, light_history, objective_state,
                         restore_objective, restore_rng, rng_state)
from .evaluator import PopulationEvaluator

IterCallback = Optional[Callable[[int, np.ndarray, float, np.ndarray], None]]


@dataclass
class CMAESConfig:
    maxevals: int = 0            # 0 -> 10000 * ndim (BBOB/CEC convention)
    seed: int = 42
    sigma0: float = 0.3          # initial step in normalized [0,1] coordinates
    popsize: int = 0             # 0 -> 4 + floor(3 ln n)  (lambda_def)
    max_restarts: int = 9        # BIPOP large-restart limit
    tolfun: float = 1e-10
    tolx: float = 1e-12          # relative to sigma0
    workers: int = 1
    vectorized: bool = False     # objective takes (ndim, N) (batched GPU)

    # --- user termination on the incumbent (V0.8.1) ------------------------
    # Both act on the GLOBAL best-so-far and end the WHOLE BIPOP search, not
    # just the current restart: Hansen's own TolFun/TolX/Stagnation criteria
    # already end a single run (and hand the budget to the next restart),
    # which is not what "stop the job" means.
    #
    # stop_at_loss: stop as soon as the incumbent is at or below this loss.
    # None = off; 0.0 is a legitimate target (a Loss block may even go
    # negative), so the sentinel has to be None rather than 0.
    stop_at_loss: Optional[float] = None
    # early_stopping: DOESN'T WORK on a restart strategy -- use stop_at_loss.
    #
    # It is DE's test (`early_stop_patience` CONSECUTIVE generations whose
    # improvement is within atol/tol, verbatim from core.optimize.de.run_de)
    # applied to the incumbent, the incumbent being the monotone quantity here
    # (CMA-ES is not elitist, so a per-generation best fluctuates where DE's
    # population best cannot). The flaw is structural: after every BIPOP
    # restart the incumbent is frozen BY CONSTRUCTION for hundreds to thousands
    # of generations while a fresh random x0 catches up -- measured at 810+
    # frozen generations on a 20-dim production fit, and a restart's whole
    # budget can be 2000+. The counter therefore reads "no progress" precisely
    # when BIPOP is doing its most valuable work, and no patience value fixes
    # that: the criterion watches the wrong quantity. A restart-aware version
    # would count restarts that end without improving the incumbent.
    #
    # Kept (off by default, never inherited from EARLY_STOPPING) because it is
    # still correct for a search that never restarts -- CMAES_RESTARTS = 0, or
    # a budget that only covers the first run.
    early_stopping: bool = False
    early_stop_patience: int = 30
    atol: float = 1e-4           # absolute incumbent-improvement tolerance
    tol: float = 1e-4            # relative incumbent-improvement tolerance

    def budget_for(self, n: int) -> int:
        """Total evaluation budget for an ``n``-dimensional search."""
        return self.maxevals if self.maxevals > 0 else 10000 * n

    def base_popsize(self, n: int) -> int:
        """lambda_def: the first run's population (restarts scale it)."""
        return self.popsize if self.popsize > 0 else 4 + int(3 * math.log(n))

    @classmethod
    def from_cfg(cls, cfg: GladeConfig) -> "CMAESConfig":
        a = cfg.algorithm
        sal = a.get("CMAES_STOP_AT_LOSS")
        return cls(
            maxevals=int(a.get("CMAES_MAXEVALS", 0)),
            seed=int(a.get("CMAES_SEED", a.get("DE_SEED", 42))),
            sigma0=float(a.get("CMAES_SIGMA0", 0.3)),
            popsize=int(a.get("CMAES_POPSIZE", 0)),
            max_restarts=int(a.get("CMAES_RESTARTS", 9)),
            tolfun=float(a.get("CMAES_TOLFUN", 1e-10)),
            tolx=float(a.get("CMAES_TOLX", 1e-12)),
            workers=int(a.get("CMAES_WORKERS", a.get("DE_WORKERS", 1))),
            stop_at_loss=(None if sal is None else float(sal)),
            early_stopping=bool(a.get("CMAES_EARLY_STOPPING", False)),
            early_stop_patience=int(a.get("CMAES_EARLY_STOP_PATIENCE",
                                          a.get("EARLY_STOP_PATIENCE", 30))),
            atol=float(a.get("CMAES_ATOL", a.get("DE_ATOL", 1e-4))),
            tol=float(a.get("CMAES_TOL", a.get("DE_TOL", 1e-4))),
        )


@dataclass
class CMAESResult:
    x: np.ndarray
    fun: float
    nit: int
    converged: bool
    history: list = field(default_factory=list)
    n_evals: int = 0
    restarts: int = 0
    #: why the whole search ended -- "StopAtLoss(...)", "EarlyStopping(...)",
    #: "MaxRestarts" or "Budget". Printed by the run log.
    stop_reason: str = ""


def _plain(v):
    """A private copy of a state value (arrays / lists are copied)."""
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, list):
        return list(v)
    return v


class _SingleRun:
    """One CMA-ES run in normalized [0,1]^n coordinates."""

    def __init__(self, n: int, lam: int, sigma0: float, x0: np.ndarray,
                 rng: np.random.Generator, tolfun: float, tolx_abs: float):
        self.n, self.lam = n, max(int(lam), 4)
        self.rng = rng
        self.sigma0 = float(sigma0)
        self.sigma = float(sigma0)
        self.m = np.asarray(x0, dtype=float).copy()
        self.tolfun, self.tolx_abs = tolfun, tolx_abs

        lam, mu = self.lam, self.lam // 2
        w = np.log((lam + 1.0) / 2.0) - np.log(np.arange(1, mu + 1))
        self.w = w / w.sum()
        self.mu = mu
        self.mueff = 1.0 / np.sum(self.w ** 2)
        me, nn = self.mueff, float(n)
        self.cc = (4.0 + me / nn) / (nn + 4.0 + 2.0 * me / nn)
        self.cs = (me + 2.0) / (nn + me + 5.0)
        self.c1 = 2.0 / ((nn + 1.3) ** 2 + me)
        self.cmu = min(1.0 - self.c1,
                       2.0 * (me - 2.0 + 1.0 / me) / ((nn + 2.0) ** 2 + me))
        self.ds = 1.0 + 2.0 * max(0.0, math.sqrt((me - 1.0) / (nn + 1.0)) - 1.0) + self.cs
        self.chiN = math.sqrt(nn) * (1.0 - 1.0 / (4.0 * nn) + 1.0 / (21.0 * nn * nn))

        self.C = np.eye(n)
        self.B = np.eye(n)
        self.Dv = np.ones(n)
        self.invsqrtC = np.eye(n)
        self.ps = np.zeros(n)
        self.pc = np.zeros(n)
        self.counteval = 0
        self.eigeneval = 0
        self.gen = 0
        hist_len = 10 + int(math.ceil(30.0 * n / lam))
        self.hist = deque(maxlen=hist_len)
        self.best_hist: list[float] = []
        self.maxiter = int(100 + 50 * (n + 3) ** 2 / math.sqrt(lam))
        self.stop_reason: Optional[str] = None

    # every attribute the loop mutates or reads; the rng is the shared outer
    # generator and is restored by the caller
    _FIELDS = ("n", "lam", "sigma0", "sigma", "m", "tolfun", "tolx_abs", "w",
               "mu", "mueff", "cc", "cs", "c1", "cmu", "ds", "chiN", "C", "B",
               "Dv", "invsqrtC", "ps", "pc", "counteval", "eigeneval", "gen",
               "best_hist", "maxiter", "stop_reason")

    def state_dict(self) -> dict:
        st = {k: _plain(getattr(self, k)) for k in self._FIELDS}
        st["hist"] = list(self.hist)
        st["hist_maxlen"] = self.hist.maxlen
        return st

    @classmethod
    def from_state(cls, st: dict, rng: np.random.Generator) -> "_SingleRun":
        run = cls.__new__(cls)
        run.rng = rng
        for k in cls._FIELDS:
            setattr(run, k, _plain(st[k]))
        run.hist = deque(st["hist"], maxlen=st["hist_maxlen"])
        return run

    def ask(self) -> np.ndarray:
        Z = self.rng.standard_normal((self.lam, self.n))
        Y = Z @ (self.B * self.Dv).T          # y_k = B diag(D) z_k
        return self.m + self.sigma * Y

    def tell(self, X: np.ndarray, F_rank: np.ndarray, best_gen_f: float) -> None:
        idx = np.argsort(F_rank, kind="stable")
        self.counteval += self.lam
        self.gen += 1
        xold = self.m
        elite = X[idx[:self.mu]]
        self.m = self.w @ elite
        yw = (self.m - xold) / self.sigma
        zw = self.invsqrtC @ yw

        self.ps = ((1.0 - self.cs) * self.ps
                   + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * zw)
        denom = math.sqrt(1.0 - (1.0 - self.cs) ** (2.0 * self.gen))
        hsig = (np.linalg.norm(self.ps) / denom
                < (1.4 + 2.0 / (self.n + 1.0)) * self.chiN)
        self.pc = ((1.0 - self.cc) * self.pc
                   + (math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * yw
                      if hsig else 0.0))

        artmp = (elite - xold) / self.sigma
        rank_mu = (artmp.T * self.w) @ artmp
        corr = 0.0 if hsig else self.cc * (2.0 - self.cc)
        self.C = ((1.0 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + corr * self.C)
                  + self.cmu * rank_mu)
        self.sigma *= math.exp((self.cs / self.ds)
                               * (np.linalg.norm(self.ps) / self.chiN - 1.0))

        # flat-fitness escape (INVALID_LOSS plateaus): inflate sigma
        k70 = min(self.lam - 1, int(math.ceil(0.7 * self.lam)))
        if F_rank[idx[0]] == F_rank[idx[k70]]:
            self.sigma *= math.exp(0.2 + self.cs / self.ds)

        # lazy eigendecomposition
        if (self.counteval - self.eigeneval
                > self.lam / ((self.c1 + self.cmu) * self.n * 10.0)):
            self.eigeneval = self.counteval
            self.C = (self.C + self.C.T) / 2.0
            vals, vecs = np.linalg.eigh(self.C)
            vals = np.maximum(vals, 1e-30)
            self.B = vecs
            self.Dv = np.sqrt(vals)
            self.invsqrtC = vecs @ np.diag(1.0 / self.Dv) @ vecs.T

        self.hist.append(best_gen_f)
        self.best_hist.append(best_gen_f)
        self._check_stop(F_rank)

    def _check_stop(self, F_rank: np.ndarray) -> None:
        if self.stop_reason is not None:
            return
        n = self.n
        dmax, dmin = float(self.Dv.max()), float(self.Dv.min())
        if (dmax / max(dmin, 1e-300)) ** 2 > 1e14:
            self.stop_reason = "ConditionCov"
            return
        if self.sigma * dmax > 1e4 * self.sigma0:
            self.stop_reason = "TolXUp"
            return
        stds = self.sigma * np.sqrt(np.maximum(np.diag(self.C), 0.0))
        if np.all(stds < self.tolx_abs) and np.all(
                np.abs(self.sigma * self.pc) < self.tolx_abs):
            self.stop_reason = "TolX"
            return
        if len(self.hist) == self.hist.maxlen:
            lo, hi = min(self.hist), max(self.hist)
            gen_rng = float(np.max(F_rank) - np.min(F_rank))
            if hi - lo < self.tolfun and gen_rng < self.tolfun:
                self.stop_reason = "TolFun"
                return
        # NoEffectAxis (one principal axis per generation, cycled)
        i = self.gen % n
        step = 0.1 * self.sigma * self.Dv[i] * self.B[:, i]
        if np.all(self.m == self.m + step):
            self.stop_reason = "NoEffectAxis"
            return
        # NoEffectCoord
        if np.any(self.m == self.m + 0.2 * stds):
            self.stop_reason = "NoEffectCoord"
            return
        # Stagnation (simplified per Hansen: medians of the best-history)
        min_len = int(120 + 30.0 * n / self.lam)
        if len(self.best_hist) > max(min_len, 40):
            win = self.best_hist[-max(min_len, int(0.2 * len(self.best_hist))):]
            third = max(len(win) // 3, 1)
            if np.median(win[-third:]) >= np.median(win[:third]):
                self.stop_reason = "Stagnation"
        if self.gen >= self.maxiter:
            self.stop_reason = "MaxIter"


def run_cmaes(objective, bounds, cfg: CMAESConfig,
              on_iteration: IterCallback = None,
              record_population: bool = True,
              checkpoint: Optional[Checkpointer] = None, *,
              stop_requested=None) -> CMAESResult:
    """BIPOP-CMA-ES over ``bounds`` (search space; mass dims already log10).

    ``checkpoint`` (V0.8.2) autosaves the whole BIPOP state -- the current
    run's mean / covariance / paths / step size, the restart bookkeeping,
    the incumbent and the RNG -- every ``checkpoint.every`` base-population
    generations (``every * lambda_def`` evaluations, so a doubled-lambda
    restart keeps the same cadence), and resumes from an existing file
    bit-identically. A completed checkpoint returns its result at once.
    An optional stop_requested() predicate lets a strategy check its own
    audited objective, independently of the population ranking score.
    """
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    span = np.where(ub > lb, ub - lb, 1.0)
    n = len(bounds)
    budget = cfg.budget_for(n)
    lam_def = cfg.base_popsize(n)
    rng = np.random.default_rng(cfg.seed)
    tolx_abs = cfg.tolx * cfg.sigma0

    history: list = []
    it_global = 0
    best_x = None
    best_f = float("inf")
    converged = False
    # user termination on the incumbent; both span restarts (see CMAESConfig)
    stop_reason = ""
    outer_reason = "Budget"
    previous = float("inf")   # incumbent at the end of the previous generation
    stall = 0                 # consecutive within-tolerance generations
    budget_small = 0
    budget_large = 0
    runs_small = 0
    irun = 0

    def to_real(Xn: np.ndarray) -> np.ndarray:
        return lb + Xn * span

    # --- checkpoint: cadence + resume ------------------------------------
    resumed = None
    pending = None            # (run, regime, run_budget, used0) restored mid-run
    if checkpoint is not None:
        checkpoint.algorithm = checkpoint.algorithm or "BIPOP-CMA-ES"
        every = checkpoint.resolve_every(None, max(1, budget // lam_def))
        resumed = checkpoint.load()
        if resumed is None:
            print(f"  [autosave] BIPOP-CMA-ES state every {every} base "
                  f"generation(s) = {every * lam_def:,} evaluations -> "
                  f"{checkpoint.path}" if every else
                  f"  [autosave] periodic saves off; final BIPOP-CMA-ES state "
                  f"-> {checkpoint.path}", flush=True)

    def _state(run, regime, run_budget, used0) -> dict:
        return {
            "it_global": int(it_global),
            "best_x": None if best_x is None else np.asarray(best_x).copy(),
            "best_f": float(best_f),
            "converged": bool(converged),
            "stop_reason": stop_reason,
            "outer_reason": outer_reason,
            "previous": float(previous),
            "stall": int(stall),
            "budget_small": int(budget_small),
            "budget_large": int(budget_large),
            "runs_small": int(runs_small),
            "irun": int(irun),
            "rng": rng_state(rng),
            "run": None if run is None else run.state_dict(),
            "regime": regime,
            "run_budget": int(run_budget),
            "used0": int(used0),
            "objective": objective_state(objective),
        }

    if resumed is not None:
        st = resumed["state"]
        it_global = int(st["it_global"])
        best_x = (None if st["best_x"] is None
                  else np.asarray(st["best_x"], dtype=float).copy())
        best_f = float(st["best_f"])
        converged = bool(st["converged"])
        stop_reason = st["stop_reason"]
        outer_reason = st["outer_reason"]
        previous = float(st["previous"])
        stall = int(st["stall"])
        budget_small = int(st["budget_small"])
        budget_large = int(st["budget_large"])
        runs_small = int(st["runs_small"])
        irun = int(st["irun"])
        restore_rng(rng, st["rng"])
        restore_objective(objective, st.get("objective"))
        history = list(resumed.get("history") or [])
        if resumed.get("complete") and (
                stop_reason or outer_reason == "MaxRestarts"
                or budget <= int(st.get("budget", budget))):
            # (a run ends below its budget when the remainder cannot fund
            # one more restart -- only a RAISED budget re-opens it)
            print(f"  [resume] {checkpoint.path}: BIPOP-CMA-ES already finished "
                  f"({st.get('final_stop_reason', '')}, generation {it_global}, "
                  f"loss {resumed['best_f']:.6g}); nothing to optimize", flush=True)
            return CMAESResult(
                x=np.asarray(resumed["best_x"], dtype=float),
                fun=float(resumed["best_f"]), nit=it_global,
                converged=converged, history=history,
                n_evals=int(resumed["n_evals"]),
                restarts=int(st.get("restarts", max(irun - 1, 0))),
                stop_reason=st.get("final_stop_reason", ""))
        if st.get("run") is not None:
            pending = (_SingleRun.from_state(st["run"], rng), st["regime"],
                       int(st["run_budget"]), int(st["used0"]))
        if resumed.get("complete"):
            # the budget was raised: the finished search goes on with the next
            # BIPOP restart (its last run ended with the old budget)
            print(f"  [resume] {checkpoint.path}: BIPOP-CMA-ES finished its "
                  f"previous budget at {int(resumed['n_evals'])} evaluations "
                  f"(best {best_f:.6g}); continuing under the new budget of "
                  f"{budget:,}", flush=True)
        else:
            print(f"  [resume] {checkpoint.path}: continuing BIPOP-CMA-ES from "
                  f"generation {it_global} (restart {irun}, best {best_f:.6g}, "
                  f"{int(resumed['n_evals'])} evaluations so far)", flush=True)

    with PopulationEvaluator(objective, vectorized=cfg.vectorized,
                             workers=cfg.workers) as evalf:
        if resumed is not None:
            evalf.n_evals = int(resumed["n_evals"])
        while evalf.n_evals < budget:
            n_large_done = irun - runs_small
            restored = pending is not None
            if restored:
                # mid-run resume: the run, its regime and budget come from
                # the checkpoint; no restart is selected and no RNG draw made
                run, regime, run_budget, used0 = pending
                pending = None
            elif irun == 0:
                lam, s0, regime = lam_def, cfg.sigma0, "small"
                x0 = np.full(n, 0.5)
                cap = budget
            elif budget_small < budget_large:
                regime = "small"
                runs_small += 1
                lam_large_next = lam_def * (2 ** n_large_done)
                u = rng.uniform()
                lam = max(lam_def, int(math.floor(
                    lam_def * (0.5 * lam_large_next / lam_def) ** (u * u))))
                s0 = cfg.sigma0 * 10.0 ** (-2.0 * rng.uniform())
                x0 = rng.uniform(0.0, 1.0, n)
                cap = max(lam * 10, int(0.5 * budget_large))
            else:
                regime = "large"
                if n_large_done + 1 > cfg.max_restarts:
                    outer_reason = "MaxRestarts"
                    break
                lam = lam_def * (2 ** (n_large_done + 1))
                s0 = cfg.sigma0
                x0 = rng.uniform(0.0, 1.0, n)
                cap = budget
            if not restored:
                run_budget = min(cap, budget - evalf.n_evals)
                if run_budget < lam:
                    outer_reason = "Budget"
                    break

            if irun and not restored:
                # Without this line a restart is invisible: the per-iteration
                # log prints the GLOBAL incumbent, which a run starting from a
                # fresh random x0 cannot move for hundreds of generations. That
                # reads exactly like a hung optimizer.
                print(f"  [cmaes] restart {irun} ({regime}): lambda {lam}, "
                      f"sigma0 {s0:.3g}, fresh random start, budget "
                      f"{run_budget:,} evals ({run_budget // lam} generations). "
                      f"The incumbent {best_f:.4f} is KEPT -- best_loss below "
                      f"stays frozen until this run beats it.", flush=True)
            if not restored:
                run = _SingleRun(n, lam, s0, x0, rng, cfg.tolfun, tolx_abs)
                used0 = evalf.n_evals
            while (run.stop_reason is None
                   and evalf.n_evals - used0 + run.lam <= run_budget):
                X = run.ask()
                Xc = np.clip(X, 0.0, 1.0)
                f_raw = evalf(to_real(Xc))
                dist2 = ((X - Xc) ** 2).sum(axis=1)
                finite = f_raw[np.isfinite(f_raw)]
                scale = 100.0 * (1.0 + (abs(float(np.median(finite)))
                                        if finite.size else 1.0))
                f_rank = f_raw + scale * dist2

                k = int(np.argmin(f_raw))
                if f_raw[k] < best_f:
                    best_f = float(f_raw[k])
                    best_x = to_real(Xc[k]).copy()
                gen_best = float(np.min(f_raw))
                run.tell(X, f_rank, gen_best)

                it_global += 1
                if record_population:
                    history.append({"iteration": it_global,
                                    "best_energy": best_f,
                                    "population": to_real(Xc)})
                else:
                    history.append({"iteration": it_global,
                                    "best_energy": best_f})
                if on_iteration is not None:
                    on_iteration(it_global, to_real(Xc), best_f,
                                 np.asarray(f_raw, dtype=float))

                # --- user termination on the incumbent -------------------
                # After the emit, so the generation that triggers the stop is
                # still recorded and drawn.
                if stop_requested is not None and stop_requested():
                    stop_reason = "VerifiedTarget"
                    break
                if cfg.stop_at_loss is not None and best_f <= cfg.stop_at_loss:
                    converged = True
                    stop_reason = (f"StopAtLoss (best {best_f:.6g} <= "
                                   f"CMAES_STOP_AT_LOSS {cfg.stop_at_loss:g})")
                    break
                if cfg.early_stopping:
                    # identical test to run_de(): abs OR rel, and a non-finite
                    # `previous` (the first generation) can never be within it
                    abs_change = abs(best_f - previous)
                    if abs(previous) > 1e-10 and math.isfinite(previous):
                        rel_change = abs_change / abs(previous)
                    else:
                        rel_change = float("inf")
                    if (abs_change < cfg.atol) or (rel_change < cfg.tol):
                        stall += 1
                        if stall >= cfg.early_stop_patience:
                            converged = True
                            stop_reason = (
                                f"EarlyStopping ({stall} consecutive "
                                f"generations without progress > atol "
                                f"{cfg.atol:g} / rtol {cfg.tol:g})")
                            break
                    else:
                        stall = 0
                previous = best_f
                if checkpoint is not None and checkpoint.due(
                        it_global, evalf.n_evals, lam_def):
                    checkpoint.save(
                        algorithm="BIPOP-CMA-ES", iteration=it_global,
                        n_evals=evalf.n_evals,
                        best_x=(best_x if best_x is not None
                                else to_real(np.full(n, 0.5))),
                        best_f=best_f,
                        state=_state(run, regime, run_budget, used0),
                        history=light_history(history))
            used = evalf.n_evals - used0
            if regime == "small":
                budget_small += used
            else:
                budget_large += used
            if run.stop_reason in ("TolFun", "TolX"):
                converged = True
            irun += 1
            if stop_reason:      # a user criterion ends the whole search
                break
        total_evals = evalf.n_evals

    if best_x is None:
        best_x = to_real(np.full(n, 0.5))
    if checkpoint is not None:
        final = _state(None, None, 0, 0)
        final["restarts"] = irun - 1
        final["final_stop_reason"] = stop_reason or outer_reason
        final["budget"] = int(budget)
        checkpoint.save(algorithm="BIPOP-CMA-ES", iteration=it_global,
                        n_evals=total_evals, best_x=best_x, best_f=best_f,
                        state=final, history=light_history(history),
                        complete=True)
    return CMAESResult(x=np.asarray(best_x, dtype=float), fun=best_f,
                       nit=it_global, converged=converged, history=history,
                       n_evals=total_evals, restarts=irun - 1,
                       stop_reason=stop_reason or outer_reason)
