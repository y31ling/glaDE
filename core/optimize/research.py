"""Shared point-source search space, physical constraints and strict verification.

Candidates always use OptProblem coordinates. Public constraints receive physical
values, including fixed and shared lens slots, and return non-negative slack.
The proposal scores in this module never certify a model.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import time
import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from ..format import schema
from ..format.validate import is_extend_mode
from ..format.values import SharedBounds
from .loss import LossConfig
from .objective import INVALID_LOSS, point_source_loss
from .problem import OptProblem
from .scene import build_obs

# Proposals whose local images were not all found rank after every solved one,
# whatever the scale of the configured Loss.
UNSOLVED = 1e12


def build_problem(cfg):
    """Build a point-source problem without loading a physics engine."""
    if is_extend_mode(cfg):
        raise ValueError("point-source research tools do not support extended sources")
    return OptProblem(cfg)


def search_metadata(problem):
    """Describe the input coordinates alongside any exported physical model."""
    from .costfn import get_config_loss
    return dict(loss_block=get_config_loss(problem.cfg),
                dimensions=[dict(label=d.label, log10=d.log,
                                 lower=d.to_value(d.lo), upper=d.to_value(d.hi))
                            for d in problem.dims])


def active_bounds(problem, x):
    """Input edges touched to 1e-7 of the width in search coordinates."""
    turning = full_turns(problem)
    return {d.label: "lower" if v - d.lo <= d.hi - v else "upper"
            for i, (d, v) in enumerate(zip(problem.dims, x))
            if not turning[i] and min(v - d.lo, d.hi - v) <= 1e-7 * (d.hi - d.lo)}


def physical_values(problem, x):
    """Physical label -> number, including fixed parameters and shared aliases."""
    values = problem.decode(x)
    scene = problem.make_scene(x)
    values.update(source_x=scene.source_x, source_y=scene.source_y, hubble=scene.hubble)
    for c, lens in zip(problem.cfg.components, scene.components):
        values[c.name + ".z"] = lens.z
        model = schema.model(c.type)
        if model:
            for param, value in zip(model.params, lens.params):
                values[c.name + "." + param.name] = value
    return values


def angle_axes(problem):
    """Coordinates that only turn lenses. The same model returns after 180 degrees."""
    kinds = {c.name: c.type for c in problem.cfg.components}
    x = np.asarray(problem.bounds, float).reshape(-1, 2).mean(axis=1)
    before = physical_values(problem, x)

    def turns(i, dim):
        if dim.log or not dim.hi > dim.lo:
            return False
        y = x.copy()
        y[i] = dim.lo + .3 * (dim.hi - dim.lo)
        after = physical_values(problem, y)
        moved = [k for k in after if after[k] != before[k] and ("." in k or k != dim.label)]
        for name in moved:
            lens, _, axis = name.rpartition(".")
            if not (axis == "pa" or axis == "theta_gamma" and kinds.get(lens) == "pert"):
                return False
            if not math.isclose(after[name] - before[name], y[i] - x[i], abs_tol=1e-9):
                return False
        return bool(moved)

    return np.array([turns(i, d) for i, d in enumerate(problem.dims)], dtype=bool)


def full_turns(problem):
    """Angles whose box covers whole turns: its two ends are the same model."""
    width = np.array([d.hi - d.lo for d in problem.dims], dtype=float)
    turns = np.round(width / 180.)
    whole = (turns >= 1) & np.isclose(width, 180. * turns, rtol=0., atol=1e-9)
    return angle_axes(problem) & whole if np.any(whole) else whole


def seed_vector(problem, value):
    """Coerce a search vector, a physical parameter dictionary, or an OptResult.

    Allow reuse across nested models by looking up the component labels in the
    old scene. Never silently substitute missing slots or clamp incompatible seeds.
    """
    if hasattr(value, "problem") and hasattr(value, "x"):
        value = physical_values(value.problem, value.x)
    if isinstance(value, Mapping):
        try:
            value = [math.log10(value[d.label]) if d.log else float(value[d.label])
                     for d in problem.dims]
        except KeyError as exc:
            raise ValueError(f"seed is missing physical parameter {exc.args[0]!r}") from exc
    x = np.asarray(value, dtype=float)
    if x.shape != (problem.ndim,) or not np.isfinite(x).all():
        raise ValueError(f"expected {problem.ndim} finite search coordinates")
    lo, hi = np.asarray(problem.bounds, float).reshape(-1, 2).T
    eps = 1e-12 * np.maximum(hi - lo, 1.)
    if np.any(x < lo - eps) or np.any(x > hi + eps):
        raise ValueError("candidate outside the configured bounds")
    return np.clip(x, lo, hi)


@dataclass(frozen=True)
class Circle:
    """A hard circular cut on two physical parameters (in engine units)."""
    x: str
    y: str
    center: tuple[float, float]
    radius: float

    def __post_init__(self):
        if (not np.isfinite(self.radius) or self.radius <= 0 or len(self.center) != 2
                or not np.isfinite(self.center).all() or self.x == self.y):
            raise ValueError("a circle requires two distinct axes, a finite centre and positive radius")

    def __call__(self, p):
        return (1. - ((p[self.x] - self.center[0]) / self.radius) ** 2
                - ((p[self.y] - self.center[1]) / self.radius) ** 2)


@dataclass(frozen=True)
class ParameterRange:
    """An additional closed physical interval, for example a concentration cut."""
    name: str
    lower: float = -math.inf
    upper: float = math.inf

    def __post_init__(self):
        if not (self.lower <= self.upper and
                (math.isfinite(self.lower) or math.isfinite(self.upper))):
            raise ValueError("a parameter interval needs ordered bounds and a finite end")

    def __call__(self, p):
        return min(p[self.name] - self.lower, self.upper - p[self.name])

    def nearest(self, value):
        """The closest value inside, a hair off the ends because of rounding."""
        ends = [abs(v) for v in (self.lower, self.upper) if math.isfinite(v)]
        hair = min(1e-10 * max(ends), .5 * (self.upper - self.lower))
        return min(self.upper - hair, max(self.lower + hair, value))


def constraint_signature(constraints):
    """Fingerprint e.g. two lambdas with different thresholds for resume."""
    parts = []
    for f in constraints:
        if inspect.isfunction(f):
            parts.append((f.__module__, f.__qualname__, f.__code__.co_code,
                          f.__code__.co_consts, f.__code__.co_names, f.__defaults__,
                          f.__kwdefaults__, tuple(c.cell_contents for c in f.__closure__ or ())))
        else:
            parts.append(repr(f))
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def slacks(problem, x, constraints):
    if not constraints:
        return np.empty(0)
    params = physical_values(problem, x)
    out = []
    for fn in constraints:
        v = np.asarray(fn(params))
        if v.dtype.kind == "b":
            v = np.where(v, 1., -1.)
        out.extend(v.astype(float).ravel())
    return np.asarray(out)


def solver_margins(fn, x, bounds, free):
    """(units, margins) for the rows of a limit function in SLSQP.

    Its tolerances are absolute, while a cut on a mass of 1e11 is itself only
    good to 1e-4: a unit reduces such rows, and is 1 for positions or ratios.
    It also ends within rounding of a limit, on either side, and allowed() is
    strict: aim a hair inside. Not where only pinned parameters enter a row,
    since a pin may lie right on the limit.
    """
    lo, hi = np.asarray(bounds, float).reshape(-1, 2).T
    rows = []
    for t in np.random.default_rng(0).uniform(size=(4, len(lo))):
        y = np.array(x, dtype=float)
        y[free] = (lo + t * (hi - lo))[free]
        rows.append(fn(y))
    rows = np.nan_to_num(np.array(rows), nan=0., posinf=0., neginf=0.)
    units = np.maximum(1., 1e-3 * np.abs(rows).max(axis=0))
    return units, np.where(np.ptp(rows, axis=0) > 0, 1e-9, 0.)


def box_jacobian(fn, x, bounds, axes):
    """Central differences of a cheap fn in units of the box, a column per axis."""
    lo, hi = np.asarray(bounds, float).T
    columns = []
    for i in axes:
        width = hi[i] - lo[i]
        p, q = x.copy(), x.copy()
        p[i], q[i] = min(hi[i], x[i] + 1e-6 * width), max(lo[i], x[i] - 1e-6 * width)
        columns.append((fn(p) - fn(q)) / (p[i] - q[i]) * width)
    return np.stack(columns, axis=-1)


class Tracked:
    """Follow one point of the image plane from model to model.

    solve(x, start, jac=) returns its position in the model x, a value and the
    derivative of the value, or raises ValueError. It starts from the nearest
    model solved so far. Where the point has moved too far for that, it is
    followed in steps along the line between the two models.
    """

    def __init__(self, ctx, solve, x, position):
        self.solve = solve
        self.width, self.periodic = np.diff(ctx.bounds, axis=1).ravel(), ctx.periodic
        self.known = [(np.array(x, dtype=float), np.array(position, dtype=float))]

    def _way(self, model, x):
        """The displacement between two models, the short way for an angle."""
        d = x - model
        d[self.periodic] = (d[self.periodic] + 90.) % 180. - 90.
        return d

    def __call__(self, x, *, jac=True):
        """Position, value and derivative. ValueError if the point is lost."""
        x = np.array(x, dtype=float)
        ways = [np.abs(self._way(model, x) / self.width).max() for model, _ in self.known]
        model, pos = self.known[int(np.argmin(ways))]
        way, done, step = self._way(model, x), 0., 1.
        for _ in range(24):
            t = min(1., done + step)
            try:
                found = self.solve(x if t == 1. else model + t * way, pos, jac=jac and t == 1.)
            except ValueError:
                step /= 2.
                if step < 1. / 64.:
                    raise
                continue
            done, pos = t, found[0]
            if done == 1.:
                self.known.append((x, pos))
                return found
        raise ValueError("lost the way to this model")


class TrackedImage(Tracked):
    """One extra root, e.g. the central image (x, y, signed mu) of the model x."""

    def __init__(self, ctx, x, image):
        def solve(x, start, *, jac=True):
            found = ctx.single.point_branch(x, start, jac=jac)
            if np.sign(found[1]) != np.sign(image[2]):
                raise ValueError("lost the original central image")
            return found

        super().__init__(ctx, solve, x, image[:2])


def _aliases(problem):
    """Resolve physical component slots to their search axis and unit factor."""
    table = {d.label: (i, 1.) for i, d in enumerate(problem.dims)}
    shared = {d.target[1]: i for i, d in enumerate(problem.dims) if d.target[0] == "var"}
    for comp in problem.cfg.components:
        spec = schema.model(comp.type)
        if spec is None:
            continue
        for j, (slot, param) in enumerate(zip(comp.params, spec.params)):
            if isinstance(slot, SharedBounds):
                factor = comp.unit_scales[j] if comp.unit_scales is not None else 1.
                table[comp.name + "." + param.name] = (shared[slot.name], factor)
    return table


def squared_errors(r):
    """Turn 3N residuals into 2N squared errors, grouping each (x, y) pair."""
    r = np.asarray(r)
    n = r.shape[-1] // 3
    pos = r[..., :2*n].reshape(*r.shape[:-1], n, 2)
    return np.concatenate([(pos ** 2).sum(axis=-1), r[..., 2*n:] ** 2], axis=-1)


class SearchContext:
    """Shared evaluator for hybrid optimization, profiles and local experiments.

    With use_loss the target "loss" is the configured Loss, evaluated on local
    images, and the batched proposals carry its chi-square weights. Without it
    (the q tasks) that target is the plain chi2_pos + chi2_mag.
    """

    def __init__(self, problem, backend="cpu", constraints=(), verify_options=None,
                 *, use_local=True, use_loss=False):
        from .verification import CandidateVerifier
        self.problem = problem
        self.backend = backend
        self.obs = build_obs(problem.cfg)
        self.loss_cfg = LossConfig.from_cfg(problem.cfg)
        self.bounds = np.asarray(problem.bounds, float).reshape(-1, 2)
        self.constraints = tuple(constraints)
        self._axes = _aliases(problem) if self.constraints else {}
        self.verify_options = dict(verify_options or {})
        self.verifier = CandidateVerifier(problem, backend=backend, **self.verify_options)
        self._verified = {}
        self.stats = Counter()
        self.local = None
        self.single = None
        self.local_reason = None
        if use_local and isinstance(backend, str) and backend.lower() in {"cpu", "glafic", "gpu"}:
            try:
                from .local import LocalEvaluator
                self.local = LocalEvaluator(problem, device="cuda" if backend.lower() == "gpu" else "cpu")
                # A scipy callback transfers a single model on every call.
                # Avoid a stream synchronisation per Newton step on CUDA.
                self.single = (LocalEvaluator(problem, device="cpu")
                               if self.local.device.type == "cuda" else self.local)
            except (ImportError, NotImplementedError) as exc:
                self.local_reason = str(exc)
                warnings.warn(f"local evaluator unavailable ({exc}); using full evaluations",
                              RuntimeWarning, stacklevel=2)
        else:
            self.local_reason = "custom backend"
        self.loss = None
        if use_loss and self.local is not None:
            from .local_loss import LocalLoss
            self.loss = LocalLoss(problem)
            for evaluator in {self.local, self.single}:
                evaluator.set_weights(self.loss.pos_weights, self.loss.mag_weights)
        self.angles = angle_axes(problem)
        self.periodic = self._periodic()
        if self.local is not None:
            for evaluator in {self.local, self.single}:
                evaluator.set_periodic(self.periodic)

    def _periodic(self):
        """Angles that a local step may turn through the end of their box.

        One that enters a limit or the Loss itself keeps its box: the two ends
        are the same lens, but not the same Loss.
        """
        mask = full_turns(self.problem)
        if self.loss is not None:
            mask[self.loss.dims] = False
        if self.constraints:
            x = self.bounds[:, 0] + .37 * np.diff(self.bounds, axis=1).ravel()
            before = self.slack(x)
            for i in np.flatnonzero(mask):
                y = x.copy()
                y[i] = self.bounds[i, 0] + .61 * (self.bounds[i, 1] - self.bounds[i, 0])
                mask[i] = np.array_equal(self.slack(y), before)
        return mask

    def into_box(self, X, axes=slice(None)):
        """Turn periodic angles back into the box and stop at all other edges."""
        lo, hi = self.bounds[axes].T
        X = np.asarray(X, dtype=float)
        turn = self.periodic[axes] & ((X < lo) | (X > hi))
        if np.any(turn):
            X = np.where(turn, lo + np.mod(X - lo, np.where(hi > lo, hi - lo, 1.)), X)
        return np.clip(X, lo, hi)

    def slack(self, x):
        return slacks(self.problem, x, self.constraints)

    def allowed(self, x):
        s = self.slack(x)
        return bool(np.isfinite(s).all() and np.all(s >= 0.))

    def project(self, x, fixed=()):
        """Bring trial points inside named circles or ranges without moving pins.

        This preconditioner is for proposals only. Overlapping cuts, shared
        slots and arbitrary functions still require the exact admission test.
        """
        y = np.clip(np.asarray(x, dtype=float), *self.bounds.T)
        if not self.constraints:
            return y
        axes = self._axes if hasattr(self, "_axes") else _aliases(self.problem)

        def put(name, value):
            i, factor = axes[name]
            if i in fixed:
                return
            value /= factor
            if self.problem.dims[i].log:
                if value <= 0:
                    return
                value = math.log10(value)
            y[i] = np.clip(value, *self.bounds[i])

        for c in self.constraints:
            if isinstance(c, ParameterRange) and c.name in axes:
                p = physical_values(self.problem, y)
                if c(p) < 0:
                    put(c.name, c.nearest(p[c.name]))
            elif isinstance(c, Circle):
                p = physical_values(self.problem, y)
                if c(p) >= 0:
                    continue
                labels = (c.x, c.y)
                move = [name in axes and axes[name][0] not in fixed for name in labels]
                v = np.subtract([p[c.x], p[c.y]], c.center)
                mobile = np.where(move, v, 0.)
                remaining = c.radius**2 - np.dot(v - mobile, v - mobile)
                if remaining < 0 or not np.any(mobile):
                    continue
                delta = mobile * (math.sqrt(remaining) * (1 - 1e-10) / np.linalg.norm(mobile))
                for i, name in enumerate(labels):
                    if move[i]:
                        put(name, c.center[i] + delta[i])
        return y

    def verify(self, x, grid_check=None):
        from .verification import CandidateVerifier, Verification
        try:
            x = seed_vector(self.problem, x)
        except ValueError as exc:
            return Verification.invalid("physical_invalid", str(exc))
        if not self.allowed(x):
            return Verification.invalid("physical_invalid", "constraint failed")
        key = (x.tobytes(), grid_check)
        if key in self._verified:
            self.stats["verification_cache_hits"] += 1
            return self._verified[key]
        verifier = self.verifier
        if grid_check is not None and grid_check != self.verify_options.get("grid_check", False):
            verifier = CandidateVerifier(self.problem, backend=self.backend,
                                         **dict(self.verify_options, grid_check=grid_check))
        start = time.perf_counter()
        answer = verifier.verify(x)
        self.stats["verify_seconds"] += time.perf_counter() - start
        self.stats["verify"] += 1
        self.stats["status_" + answer.status] += 1
        if answer.status != "unverified":
            if len(self._verified) >= 128:
                self._verified.pop(next(iter(self._verified)))
            self._verified[key] = answer
        return answer

    def shortfall(self, x, images):
        """Rank a model that is not valid, the nearest to a valid one first.

        Returns (rejected by the Loss, wrong images, missing images, Loss), or
        None without any image. A missing image costs missing_img_penalty as in
        a full-field search. Of too many images the best matches count.
        """
        verifier, scene = self.verifier, self.problem.make_scene(x)
        kept = verifier._select(scene, images) if images else []
        if not kept:
            return None
        missing = self.obs.n - len(kept)
        try:
            if missing > 0:
                cfg = verifier.loss_cfg
                cfg = replace(cfg, missing_img_penalty=max(cfg.missing_img_penalty, 1e-300))
                loss = point_source_loss(images, self.obs, cfg, scene=scene)
            else:
                rows = np.asarray(verifier._match(kept))
                loss = verifier._score(scene, rows[:, :2] + self.obs.center_offset, rows[:, 2])[0]
        except FloatingPointError:
            return None
        return bool(loss >= INVALID_LOSS), abs(missing), max(0, missing), float(loss)

    def scores(self, X, target="q", *, parity=False):
        """Batch proposal objective. Unsolved roots keep a graded exploration score.

        parity=True also returns one label per row: rows with the same image
        parities share it, and it is -1 where not every image was found.
        """
        if target not in ("q", "loss"):
            raise ValueError("target must be 'q' or 'loss'")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        self.stats["screened"] += len(X)
        kinds = np.full(len(X), -1)
        if self.local is None:
            # Black-box engines can still participate, without autograd.
            scores = []
            for x in X:
                v = self.verifier.verify(x)
                scores.append(getattr(v, target) if v.valid else INVALID_LOSS)
            out = np.array(scores, dtype=float)
        else:
            configured = target == "loss" and self.loss is not None
            r, theta, mu, good = self.local.evaluate_batch(X, images=True)
            if parity and np.any(good):
                kinds[good] = np.unique(mu[good] > 0, axis=0, return_inverse=True)[1].ravel()
            out = np.full(len(X), INVALID_LOSS, dtype=float)
            self.stats["local_roots"] += int(good.sum())
            if configured:
                out[good] = self.loss.scores(theta[good], mu[good], X[good])
            elif target == "q":
                out[good] = np.sqrt(squared_errors(r[good]).max(axis=-1))
            else:
                out[good] = np.sum(r[good] ** 2, axis=-1)
            if not np.all(good):
                fast, _ = self.local.evaluate_fast(X[~good], fit_source=False)
                if configured:
                    fast = fast + self.loss.parameter_costs(X[~good])
                out[~good] = UNSOLVED + np.log1p(np.maximum(0., fast)) * 1e10
        out = self.penalize(X, out, parameters=False)
        return (out, kinds) if parity else out

    def penalize(self, X, scores, *, parameters=True):
        """Add graded constraint violations, and what the Loss charges for the
        parameters themselves. Scores at solved images already include it."""
        out = np.array(scores, dtype=float, copy=True)
        if self.constraints:
            weight = 1e6 * (1. if self.loss is None else self.loss.scale)
            for i, x in enumerate(X):
                s = self.slack(x)
                out[i] += weight * np.square(np.minimum(s, 0.)).sum()
        if parameters and self.loss is not None:
            out += self.loss.parameter_costs(X)
        return np.where(np.isfinite(out), np.minimum(out, INVALID_LOSS), INVALID_LOSS)

    def jacobian(self, x):
        if self.local is None:
            raise ValueError(f"no local Jacobian: {self.local_reason}")
        return self.single.residual_jacobian(x)[1]

    def multistart(self, n, seed, *, bounds=None, steps=48):
        """Independent, stratified warm starts, with no access to archived fits."""
        from scipy.stats import qmc
        if self.local is None or n <= 0:
            return np.empty((0, self.problem.ndim))
        lo, hi = self.bounds.T if bounds is None else bounds
        design = qmc.Sobol(self.problem.ndim, seed=int(seed)).random_base2(
            int(math.ceil(math.log2(n))))[:n]
        X = lo + design * (hi - lo)
        for _ in range(2):
            _, X = self.local.evaluate_fast(X)
            X = np.clip(X, lo, hi)
            X = self.local.align_batch(X, steps=steps // 2)
            X = np.clip(X, lo, hi)
        _, X = self.local.evaluate_fast(X)
        X = self.local.polish_batch(np.clip(X, lo, hi), steps=10)
        self.stats["alignment_starts"] += n
        return np.clip(X, lo, hi)

    def refine(self, x, target="q", fixed=None, maxiter=50, **kwargs):
        from .polish import refine_local
        return refine_local(self, x, target=target, fixed=fixed,
                            maxiter=maxiter, **kwargs).x
