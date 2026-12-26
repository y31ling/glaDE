"""BIPOP discovery with local proposals and a separate, fully audited archive."""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from dataclasses import dataclass, replace
from copy import deepcopy
from pathlib import Path

import numpy as np

from .cmaes import CMAESConfig, run_cmaes
from .fine_tuning import select_diverse
from .objective import INVALID_LOSS
from .research import (UNSOLVED, SearchContext, active_bounds, constraint_signature,
                       search_metadata, seed_vector)


@dataclass(frozen=True)
class HybridOptions:
    """Global evaluation budget excludes explicitly counted local/audit work."""
    budget: int | None = None
    seed: int | None = None
    target_loss: float | None = None   # stop only on a verified configured loss
    variant: str = "periodic"     # periodic, all, full
    screen: str = "inverse"       # inverse, abs, local
    interval: int = 10
    # Limit intermediate full-field calls. Additional coarse checks continue
    # after this quota. Admission and final validation are never skipped.
    progress_audits: int = 3
    alignment_starts: int = 128
    chains: int = 8
    short_steps: int = 5
    deep_steps: int = 50
    leader_rounds: int = 8       # further fits of the best model until it settles
    diversity: float = 0.05
    archive_size: int = 32
    grid_size: int = 32
    beam: int = 16
    macro_budget: int = 4096
    macro_popsize: int = 0       # 0 keeps CMA-ES's default for manual runs
    rescan: bool = True
    macro_starts: int = 0        # optional simple-macro initialization

    def __post_init__(self):
        if self.target_loss is not None and not np.isfinite(self.target_loss):
            raise ValueError("target_loss must be finite")
        if self.variant not in {"periodic", "all", "full"}:
            raise ValueError("variant must be periodic, all or full")
        if self.screen not in {"inverse", "abs", "local"}:
            raise ValueError("unknown screening objective")
        for name in ("interval", "chains", "short_steps", "deep_steps", "archive_size", "beam"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if (min(self.alignment_starts, self.progress_audits, self.macro_budget,
                self.macro_popsize, self.macro_starts, self.leader_rounds) < 0
                or self.grid_size < 2 or not 0 <= self.diversity <= 1):
            raise ValueError("grid_size must be >= 2 and diversity in [0,1]")


@dataclass
class Candidate:
    x: np.ndarray
    verification: object
    origin: str
    generation: int

    @property
    def loss(self):
        return self.verification.loss

    def to_dict(self, problem):
        return dict(x=self.x.tolist(), fitted=problem.decode(self.x),
                    active_bounds=active_bounds(problem, self.x),
                    origin=self.origin, generation=int(self.generation),
                    verification=self.verification.to_dict())


class NoVerifiedSolution(RuntimeError):
    """The search met no model with images at all, so there is nothing to return."""


def closest_model(algorithm, closest, detail=""):
    """The nearest rejected model of a search without any valid one, with its Loss."""
    if closest is None:
        raise NoVerifiedSolution(f"{algorithm} found no model that forms images{detail}")
    rank, candidate = closest
    warnings.warn(f"{algorithm} found no model that passes every check. The result is the "
                  f"closest candidate ({candidate.verification.describe()}). See "
                  "result.verification.", RuntimeWarning, stacklevel=3)
    return candidate, rank[-1]


def _margin(gap):
    """Standard errors to keep from the edges of a Loss, for solvers that differ by gap."""
    return min(.05, max(1e-6, 3. * gap))


class _Population:
    """The CMA population stays in sampling coordinates, even under local ranking."""

    def __init__(self, ctx, options, seed):
        self.ctx = ctx
        self.opt = options
        self.generation = 0
        self.rng = np.random.default_rng(seed)
        self.archive = []
        self.closest = None       # best rejected model, in case none is valid
        self.settled = set()      # ends of converged descents, nothing to gain from there
        self.gap = 0.             # largest disagreement between checked and local images
        self.recent = []
        self.best_proposals = []
        self.best_screen = np.inf
        self.span = np.diff(ctx.bounds, axis=1).ravel()

    def reached(self):
        return (self.opt.target_loss is not None and bool(self.archive)
                and self.archive[0].loss <= self.opt.target_loss)

    def state_dict(self):
        return dict(generation=self.generation, rng=self.rng.bit_generator.state,
                    best_screen=self.best_screen,
                    archive=self.archive, closest=self.closest,
                    settled=self.settled, gap=self.gap, recent=self.recent,
                    best_proposals=self.best_proposals, stats=dict(self.ctx.stats))

    def load_state_dict(self, state):
        self.generation = state["generation"]
        self.rng.bit_generator.state = state["rng"]
        self.archive = state["archive"]
        self.closest = state["closest"]
        self.settled = state["settled"]
        self.gap = state["gap"]
        self.best_screen = state["best_screen"]
        self.recent = state["recent"]
        self.best_proposals = state["best_proposals"]
        self.ctx.stats.clear()
        self.ctx.stats.update(state["stats"])

    def _distance(self, x, y):
        delta, turns = np.abs(x - y), self.ctx.angles
        delta[turns] = np.abs((delta[turns] + 90.) % 180. - 90.)
        return np.max(delta / self.span)

    def pick(self, X, scores, kinds):
        """Diverse starts, the best first.

        A local step keeps the parity of every image. The two leading parity
        families therefore have about a third of the places each.
        """
        ctx, opt, scores = self.ctx, self.opt, np.asarray(scores)

        def diverse(rows):
            found = select_diverse(X[rows], scores[rows].tolist(), ctx.bounds, opt.chains,
                                   opt.diversity, ctx.angles)
            return [int(rows[k]) for k in found]

        solved = (kinds >= 0) & (scores < UNSOLVED)
        families = [np.flatnonzero(solved & (kinds == kind)) for kind in np.unique(kinds[solved])]
        families.sort(key=lambda rows: scores[rows].min())
        picks = [k for rows in families[:2] for k in diverse(rows)[:round(opt.chains / 3)]]
        picks += [k for k in diverse(np.arange(len(X))) if k not in picks][:opt.chains - len(picks)]
        return sorted(picks, key=lambda k: scores[k])

    def reject(self, x, v, origin):
        """Remember a rejected model if it is the closest to a valid one so far."""
        if v.status == "physical_invalid":
            return
        rank = self.ctx.shortfall(x, v.images)
        if rank is not None and (self.closest is None or rank < self.closest[0]):
            self.closest = rank, Candidate(np.array(x, copy=True), v, origin, self.generation)

    def disagreement(self, x, v):
        """How far the checked images of x lie from its local ones, if that matters."""
        loss = self.ctx.loss
        if loss is None or loss.quadratic:
            return 0.
        try:
            b = self.ctx.single.branch(x)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return 0.
        return loss.disagreement(b.theta, b.mu, v.images)

    def descend(self, x, center=None, images=None, **options):
        """A local fit from x. One that converged need not be repeated.

        The local images do not show an additional one. The whole field is
        therefore checked on a coarse grid after every turn. images are those of
        a full check of x, where it found more of them than the coarse grid.
        """
        from .descent import descend
        ctx = self.ctx

        def known(y):
            return images is not None and np.array_equal(y, x)

        fit = descend(ctx, x, loss=ctx.loss.guarded(_margin(self.gap)), center=center,
                      maxiter=self.opt.deep_steps,
                      check=lambda y: not known(y) and ctx.verifier.coarse(y),
                      images=lambda y: ctx.verifier.visible(y, images if known(y) else None),
                      **options)
        if fit.success:
            self.settled.add(fit.x.tobytes())
        return fit

    def admit(self, x, origin, repair=False):
        """Admission is defined by full verification, not by optimizer success.

        repair tries to remove additional images: it dims a bright central image,
        and brings the source back outside the caustic of a pair.
        """
        v = self.ctx.verify(x)
        if repair and self.ctx.local is not None and v.status == "extra_images":
            fit = self.descend(x, v.center_image, v.images)
            if not np.array_equal(fit.x, x):
                self.reject(x, v, origin)
                return self.admit_fit(x, fit, origin + "/repaired", repair=False)
        if not v.valid or not np.isfinite(v.loss) or v.loss >= INVALID_LOSS:
            self.reject(x, v, origin)
            return INVALID_LOSS
        self.gap = max(self.gap, self.disagreement(x, v))
        c = Candidate(np.array(x, copy=True), v, origin, self.generation)
        for i, old in enumerate(self.archive):
            if (old.verification.parity == v.parity and
                    self._distance(c.x, old.x) <= self.opt.diversity):
                if old.loss <= c.loss:
                    return v.loss
                self.archive.pop(i)
                break
        self.archive.append(c)
        self.archive.sort(key=lambda item: item.loss)
        if len(self.archive) > self.opt.archive_size:
            # Avoid pruning an entire parity family just because it is rare.
            seen, keep, extra = set(), [], []
            for item in self.archive:
                key = item.verification.parity
                (extra if key in seen else keep).append(item)
                seen.add(key)
            self.archive = sorted((keep + extra)[:self.opt.archive_size],
                                  key=lambda item: item.loss)
        return v.loss

    def admit_fit(self, start, fit, origin, repair=True):
        """Admit the end of a descent, or else the last good model on the way."""
        coarse, path = self.ctx.verifier.coarse, [start, *fit.path]
        loss = self.admit(fit.x, origin, repair)
        if loss < INVALID_LOSS or len(path) < 2:
            return loss
        good, bad = 0, len(path) - 1
        while bad - good > 1:
            k = (good + bad) // 2
            if coarse(path[k]):
                good = k
            else:
                bad = k
        return self.admit(path[good], origin) if good else loss

    def refine_candidates(self, X, origin, deep=False):
        """Short, batched local proposals. Keep originals as separate fallbacks."""
        if not len(X):
            return
        X = np.atleast_2d(np.asarray(X, dtype=float))
        ctx = self.ctx
        # Inherited models have a known topology. Do not discard the raw
        # starting point (and its central-image constraint) in favour of a
        # slightly lower proxy on an unaudited branch.
        if (ctx.local is not None and self.opt.variant != "full"
                and origin not in {"seed", "archive", "alignment"}):
            improved = ctx.local.polish_batch(X, steps=self.opt.short_steps)
            ctx.stats["short_proposals"] += len(improved)
            trials = np.vstack([improved, X])
        else:
            trials = X
        scores, kinds = ctx.scores(trials, "loss", parity=True)
        order = np.argsort(scores, kind="stable")
        # A small random holdout checks the screen for missed basins.
        picks = self.pick(trials, scores, kinds)
        if len(order) > self.opt.chains and origin == "final":
            picks.append(int(self.rng.choice(order[self.opt.chains:])))
        for k in picks:
            if self.reached():
                break
            x = trials[k]
            if scores[k] >= INVALID_LOSS:
                continue
            # A warm start can already identify the central image. Track its
            # brightness while descending, not only after a failed fit.
            matching = next((a for a in self.archive if np.array_equal(a.x, x)), None)
            center = matching.verification.center_image if matching is not None else None
            if (ctx.local is not None and origin not in {"seed", "archive"}
                    and not ctx.verifier.coarse(x)):
                ctx.stats["coarse_rejected"] += 1
                if (not deep or origin in {"response", "alignment"}
                        or (self.opt.macro_starts and self.archive)):
                    continue
            if (deep and ctx.local is not None and self.opt.variant != "full"
                    and x.tobytes() not in self.settled):
                fit = self.descend(x, center)
                if not np.array_equal(x, fit.x):
                    self.admit_fit(x, fit, origin + "/deep")
            if not self.reached():
                self.admit(x, origin)

    def approach(self, sigma):
        """Without any valid model, search the full field around the closest one.

        The proposals follow images near the observed ones. Where some of these
        do not exist, only the number and the Loss of all images show the way.
        """
        from .cmaes import _SingleRun
        ctx = self.ctx
        if self.closest is None:
            # Every proposal was dropped before a full check. Look at the best.
            for _, x in sorted(self.best_proposals + self.recent, key=lambda p: p[0])[:self.opt.chains]:
                self.admit(x, "closest")
        if self.archive or self.closest is None:
            return
        level = max(4, ctx.verifier.coarse_maxlev)

        def cost(x):
            try:
                scene = replace(ctx.problem.make_scene(x), maxlev=level)
                rank = ctx.shortfall(x, ctx.verifier._solve(scene))
            except Exception:
                rank = None
            return INVALID_LOSS if rank is None or rank[0] else 1e9 * rank[1] + rank[-1]

        lo, n = ctx.bounds[:, 0], len(self.span)
        start = self.closest[1].x
        run = _SingleRun(n, max(16, 4 + int(3 * np.log(n))), sigma, (start - lo) / self.span,
                         self.rng, 1e-3, 0.)
        best, found = cost(start), None
        while not run.stop_reason and run.counteval < 100 * n:
            Z = run.ask()
            inside = np.clip(Z, 0., 1.)
            X = np.clip(lo + self.span * inside, *ctx.bounds.T)
            F = ctx.penalize(X, [cost(x) for x in X], parameters=False)
            i = int(np.argmin(F))
            if F[i] < best:
                best, found = float(F[i]), X[i].copy()
            solved = F[F < INVALID_LOSS]
            away = np.square(Z - inside).sum(axis=1) * (np.ptp(solved) + 1. if len(solved) else 1.)
            run.tell(Z, F + away, float(F.min()))
        ctx.stats["field_evals"] += run.counteval
        if found is not None and self.admit(found, "closest", repair=True) < INVALID_LOSS:
            self.refine_candidates([found], "archive", deep=True)

    def finish(self, c):
        """Tiers and hinges: finish one basin without derivatives."""
        from .descent import settle
        margin = _margin(self.disagreement(c.x, c.verification))
        for _ in range(2):
            fit = settle(self.ctx, c.x, loss=self.ctx.loss.guarded(margin),
                         center=c.verification.center_image,
                         seed=int(self.rng.integers(2**31)))
            if fit.message == "no further decrease":
                self.settled.add(fit.x.tobytes())
            if not self.ctx.scores(fit.x, "loss")[0] < c.loss:
                return
            # The margin makes fit.score an upper bound for the checked Loss.
            if not fit.score < self.admit(fit.x, "leader/settled", repair=True) < INVALID_LOSS:
                return
            c = Candidate(fit.x, self.ctx.verify(fit.x), "leader/settled", self.generation)
            margin *= 3.

    def follow_leader(self):
        """Refine the best model again until its verified Loss stops falling."""
        from .descent import _TURN
        ctx, k, turn, folds = self.ctx, 0, _TURN, ()
        if not ctx.loss.quadratic and self.opt.leader_rounds:
            # The best model of every image parity, or only the best one in a large space.
            leaders = {}
            for c in self.archive[:1] if len(self.span) > 16 else self.archive:
                leaders.setdefault(c.verification.parity, c)
            for c in leaders.values():
                best = self.archive[0].loss
                if self.reached():
                    return
                if c.loss - best <= .5 * abs(best) + 1.:
                    self.finish(c)
        while self.archive and k < self.opt.leader_rounds and not self.reached():
            k += 1
            leader = self.archive[0]
            center = leader.verification.center_image
            floor = 1e-4 * max(1., abs(leader.loss))
            if leader.x.tobytes() in self.settled:
                break
            fit = self.descend(leader.x, center, turn=turn, folds=folds)
            score = fit.score if ctx.loss.quadratic else ctx.scores(fit.x, "loss")[0]
            if not fit.path or not leader.loss - score > floor:
                break
            self.admit_fit(leader.x, fit, "leader")
            if np.array_equal(self.archive[0].x, fit.x):
                folds = fit.folds
                if fit.message == "stopped by the check":
                    break           # shorter turns from here were tried already
            elif self.archive[0] is leader:
                # Only the full check saw the additional images.
                turn //= 2
                if turn < 3:
                    break
        ctx.stats["leader_rounds"] += k

    def __call__(self, XT):
        start = time.perf_counter()
        ctx, opt = self.ctx, self.opt
        X = np.array(XT.T, dtype=float, copy=True)
        self.generation += 1
        if opt.variant == "full" or ctx.local is None:
            # A custom engine (or a non-differentiable model) can still search.
            return np.array([self.admit(x, "full") for x in X])
        if opt.screen == "local":
            scores = ctx.scores(X, "loss")
        else:
            fast, X = ctx.local.evaluate_fast(X, inverse=opt.screen == "inverse",
                                              fit_source=True)
            ctx.stats["fast"] += len(X)
            scores = ctx.penalize(X, fast)
        if opt.variant == "all":
            X = ctx.local.polish_batch(X, steps=opt.short_steps)
            ctx.stats["short_proposals"] += len(X)
            scores = ctx.scores(X, "loss")
        ctx.stats["population_seconds"] += time.perf_counter() - start
        i = int(np.argmin(scores))
        if scores[i] < INVALID_LOSS:
            self.recent.append((float(scores[i]), X[i].copy()))
        if self.generation % opt.interval == 0 or self.generation == 1:
            ix = select_diverse(X, scores.tolist(), ctx.bounds, opt.chains, opt.diversity,
                                ctx.angles)
            if not ix:
                ix = [i]
            if len(ix) < len(X):
                unused = np.setdiff1d(np.arange(len(X)), ix)
                ix.append(int(self.rng.choice(unused)))
            raw = X[ix]
            Y = raw if opt.variant == "all" else ctx.local.polish_batch(raw, steps=opt.short_steps)
            if opt.variant != "all":
                ctx.stats["short_proposals"] += len(Y)
            local_scores = ctx.scores(Y, "loss")
            for j in np.argsort(local_scores):
                k = ix[j]
                if local_scores[j] >= UNSOLVED:
                    continue
                y = Y[j]
                if not ctx.verifier.coarse(y):
                    scores[k] = INVALID_LOSS
                    ctx.stats["coarse_rejected"] += 1
                    continue
                if (ctx.stats["progress_audits"] >= opt.progress_audits
                        or local_scores[j] >= .99 * self.best_screen):
                    break
                ctx.stats["progress_audits"] += 1
                # Recheck the leading local model, plus distinct competitive
                # basins. The full score does not replace a different proxy.
                if self.admit(y, "all" if opt.variant == "all" else "periodic") == INVALID_LOSS:
                    scores[k] = INVALID_LOSS
                else:
                    self.best_screen = min(self.best_screen, float(local_scores[j]))
                    break
            proposals = self.best_proposals + self.recent + [
                (float(s), y.copy()) for s, y in zip(local_scores, Y) if s < INVALID_LOSS]
            if proposals:
                xx = np.stack([p[1] for p in proposals])
                ff, kinds = ctx.scores(xx, "loss", parity=True)
                self.best_proposals = [(float(ff[j]), xx[j].copy())
                                       for j in self.pick(xx, ff, kinds)]
            self.recent.clear()
        return scores


def run_hybrid(problem, *, backend, algorithm, options, seeds, constraints,
               verify_options, on_iteration, checkpoint, record_population):
    from .runner import OptResult, prepare_checkpoint
    t0 = time.perf_counter()
    opts = options if isinstance(options, HybridOptions) else HybridOptions(**(options or {}))
    cfg = problem.cfg
    params = CMAESConfig.from_cfg(cfg)
    if opts.target_loss is None and params.stop_at_loss is not None:
        opts = replace(opts, target_loss=params.stop_at_loss)
    if opts.target_loss is not None:
        # An early exit must already have passed the final grid check.
        verify_options = {"grid_check": True, **(verify_options or {})}
    ctx = SearchContext(problem, backend, constraints, verify_options, use_loss=True)
    params.workers = 1
    params.vectorized = True
    if opts.budget is not None:
        params.maxevals = opts.budget
        if opts.budget < 0:
            raise ValueError("budget must be nonnegative")
    if opts.seed is not None:
        params.seed = opts.seed
    # The stopping threshold on a configured Loss does not apply to a proxy.
    params.stop_at_loss = None
    params.early_stopping = False
    state = _Population(ctx, opts, params.seed)
    initial = [seed_vector(problem, seed) for seed in seeds]
    ck = prepare_checkpoint(checkpoint, cfg, problem, ctx.loss_cfg, backend, algorithm)
    responses = ()
    resume = None
    if ck is not None:
        # The child stores the internal CMA incumbent. Only an audited point
        # may be advertised in the public checkpoint and progress callbacks.
        signature = ("hybrid-8", ck.fingerprint, replace(opts, budget=None), params.seed,
                     bool(ctx.local), bool(opts.budget == 0),
                     constraint_signature(ctx.constraints), ctx.verify_options,
                     [v.tolist() for v in initial])
        ck.fingerprint = hashlib.sha256(repr(signature).encode()).hexdigest()
        resume = ck.load()
        if resume is not None:
            state.load_state_dict(resume["state"]["objective"])
            responses = resume["state"].get("responses", ())
    align_early = (opts.target_loss is not None and opts.alignment_starts > 0
                   and ctx.local is not None and algorithm == "HYBRID"
                   and opts.variant != "full" and opts.budget != 0)
    if resume is None:
        for x in initial:
            state.admit(x, "inherited")
        anchors = initial
        if (not initial and opts.macro_starts and ctx.local is not None and
                opts.variant != "full" and opts.budget):
            from .substructure import macro_starts
            anchors = macro_starts(ctx, opts.macro_starts, params.seed)
            for x in anchors:
                if state.admit(x, "macro_start") < INVALID_LOSS:
                    break
        if algorithm == "SUBSTRUCTURE" and ctx.local is not None and not state.reached():
            from .substructure import generate_combinations
            combos, responses = generate_combinations(ctx, anchors, opts, state.rng)
            if combos:
                state.refine_candidates(combos, "response", deep=True)
        if initial and not state.reached():
            state.refine_candidates(initial, "seed", deep=True)
        if align_early and not state.reached():
            state.refine_candidates(ctx.multistart(opts.alignment_starts, params.seed),
                                    "alignment", deep=True)

    def report(iteration, population, _best, scores):
        if on_iteration is not None:
            best = state.archive[0].loss if state.archive else float("inf")
            on_iteration(iteration, population, best, scores)

    child = None
    if ck is not None:
        from .checkpoint import Checkpointer

        class SearchCheckpoint(Checkpointer):
            def load(self):
                return resume

            def save(self, **kwargs):
                kwargs["algorithm"] = algorithm
                kwargs["state"]["responses"] = responses
                if state.archive:
                    kwargs.update(best_x=state.archive[0].x, best_f=state.archive[0].loss)
                else:
                    kwargs.update(best_f=float("inf"))
                callback = ck.on_save
                if not state.archive:
                    ck.on_save = None
                try:
                    return ck.save(**kwargs)
                finally:
                    ck.on_save = callback
                    self.last_evals = ck.last_evals

        child = SearchCheckpoint(ck.path, every=ck.every)
        child.last_evals = ck.last_evals

    if opts.budget == 0 or state.reached():
        from .cmaes import CMAESResult
        if not initial and not state.archive:
            raise ValueError("budget=0 requires seeds or a substructure scan")
        saved = resume or {}
        raw = CMAESResult(np.zeros(problem.ndim), np.inf, saved.get("iteration", 0), False,
                          history=saved.get("history", []), n_evals=saved.get("n_evals", 0),
                          stop_reason="VerifiedTarget" if state.reached() else "SeedsOnly")
    else:
        if params.budget_for(problem.ndim) < max(4, params.base_popsize(problem.ndim)):
            raise ValueError("budget must cover at least one complete CMA-ES generation")
        raw = run_cmaes(state, problem.bounds, params, on_iteration=report,
                        record_population=record_population, checkpoint=child,
                        stop_requested=state.reached)
    completed = (resume and resume.get("complete") and resume["state"].get("finalized")
                 and raw.n_evals == resume["n_evals"])
    if ctx.local is not None and opts.variant != "full" and not completed and not state.reached():
        final = state.best_proposals + state.recent
        if opts.budget != 0 and opts.alignment_starts and algorithm == "HYBRID" and not align_early:
            Y = ctx.multistart(opts.alignment_starts, params.seed)
            costs, kinds = ctx.scores(Y, "loss", parity=True)
            final += [(float(costs[j]), Y[j]) for j in state.pick(Y, costs, kinds)]
        if final:
            state.refine_candidates([p[1] for p in final], "final", deep=True)
        if not state.reached() and state.archive and (raw.n_evals or algorithm == "SUBSTRUCTURE"):
            leaders = [c.x for c in state.archive]
            # Out of the whole archive, so that a second parity gets its places too.
            state.refine_candidates(leaders, "archive", deep=True)
            if algorithm == "SUBSTRUCTURE" and opts.rescan and not state.reached():
                from .substructure import recombine
                state.refine_candidates(recombine(ctx, leaders[:opts.chains], opts, state.rng),
                                        "recombination", deep=True)
    if not completed and not state.archive:
        state.approach(.3 if opts.budget != 0 else .03)
    if ctx.local is not None and opts.variant != "full" and not completed and not state.reached():
        state.follow_leader()
    if (not completed and ctx.local is not None and
            ctx.verify_options.get("grid_check", True)):
        # A new fine-grid discrepancy must not promote the next unchecked
        # candidate. Continue down the archive until the leader is confirmed.
        while state.archive:
            candidate = state.archive[0]
            if "fine" in candidate.verification.cross_check:
                break
            checked = ctx.verify(candidate.x, grid_check=True)
            if checked.valid:
                candidate.verification = checked
                break
            state.archive.pop(0)
            state.reject(candidate.x, checked, candidate.origin)
    if not completed:
        ctx.stats["wall_seconds"] += time.perf_counter() - t0
    if state.archive:
        best, loss = state.archive[0], state.archive[0].loss
    else:
        best, loss = closest_model(algorithm, state.closest,
                                   f" in {raw.n_evals} global proposals: {dict(ctx.stats)}")
        raw.stop_reason = "NoVerifiedModel"
    raw.x, raw.fun = best.x.copy(), loss
    # The proxy's tolerance flags do not certify scientific convergence.
    if opts.variant != "full":
        raw.converged = False
    if state.reached():
        raw.stop_reason = "VerifiedTarget"
    if ck is not None and raw.n_evals == 0 and not completed:
        ck.save(algorithm=algorithm, iteration=0, n_evals=0, best_x=raw.x, best_f=raw.fun,
                state=dict(objective=state.state_dict(), responses=responses, finalized=True),
                complete=True)
    elif ck is not None and child is not None and not completed:
        last = ck.peek()
        if last is not None:
            last["state"].update(objective=state.state_dict(), responses=responses, finalized=True)
            ck.save(algorithm=algorithm, iteration=raw.nit, n_evals=raw.n_evals,
                    best_x=raw.x, best_f=raw.fun, state=last["state"],
                    history=last["history"], complete=True)
    metrics = dict(ctx.stats, global_evals=raw.n_evals, seed=params.seed,
                   strategy=vars(opts), constraints=constraint_signature(ctx.constraints),
                   cold_start=not bool(initial), target_reached=state.reached(),
                   local_fallback=ctx.local_reason)
    return OptResult(x=raw.x, loss=raw.fun, fitted=problem.decode(raw.x),
                     scene=problem.make_scene(raw.x), problem=problem, de=raw,
                     backend=backend if isinstance(backend, str) else getattr(backend, "name", "custom"),
                     checkpoint=ck, algorithm=algorithm, verification=best.verification,
                     archive=tuple(state.archive), responses=tuple(responses),
                     metrics=metrics)


def save_archive(result, output):
    """Write small reproducible artifacts without including the population history."""
    from ..report import write_glade_output
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    models = []
    for index, item in enumerate(result.archive):
        entry = item.to_dict(result.problem)
        entry["dat"] = f"model_{index:03}.dat"
        problem = deepcopy(result.problem)
        problem.cfg.grid.update(item.verification.grid)
        for name in ("center_image_ignore", "ignore_center_mag", "ignore_global_mag"):
            if name in item.verification.thresholds:
                problem.cfg.algorithm[name] = item.verification.thresholds[name]
        write_glade_output(replace(result, problem=problem, x=item.x, loss=item.loss,
                                   verification=item.verification,
                                   scene=problem.make_scene(item.x),
                                   fitted=problem.decode(item.x)), str(out), entry["dat"])
        models.append(entry)
    for i, response in enumerate(result.responses):
        response.save(out / f"response_{i:03}.npz")
    data = {"algorithm": result.algorithm, "metrics": result.metrics, "models": models,
            "input": search_metadata(result.problem)}
    if not models:
        data["closest"] = dict(Candidate(result.x, result.verification, "closest", 0)
                               .to_dict(result.problem), loss=result.loss)
    (out / "archive.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
