"""Descent on the configured Loss from a model with known local images.

Every lens solve gives the images and their implicit derivatives, and the
user's function is called directly on them. SLSQP runs in short turns, each in
coordinates whitened by the Gauss-Newton metric of its first model: the stiff
and the free directions of a lens then start with matching scales. The turns
respect the limits written in the block, the physical constraints and the
brightness cut of a tracked central image.

Tiers and hinges put the optimum on an edge where no slope points to it. A
small CMA-ES population finishes such a Loss, sampled in the same metric.

The results are proposals. Only the full verifier admits a model.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from .costfn import INVALID_LOSS
from .research import Tracked, TrackedImage, box_jacobian, seed_vector, solver_margins

_CENTER_MARGIN = 5e-4       # keeps roundoff between the engines off the cut
_FOLD_MARGIN = 2e-5         # arcsec between the source and the caustic of a pair to avoid
_FOLD_UNIT = 1e-3           # arcsec, brings that distance to order one
_TURN = 25                  # SLSQP iterations before the metric is renewed
_ROUNDS = 20                # linear models in one run of settle
_CHECKED = 32               # samples of each round that are solved exactly
_ANALYTIC = {"sie", "pow", "pert", "point"}     # cheap enough to solve every sample
_LOST = (ValueError, FloatingPointError, np.linalg.LinAlgError)


@dataclass
class _Model:
    """A solved model: its Loss, violation of all limits, and image motion."""
    x: np.ndarray
    branch: object
    loss: float
    violation: float
    center: tuple = ()      # position, signed mu and its derivative
    folds: tuple = ()       # (room, derivative) for every pair of images to avoid

    @property
    def image(self):
        """The tracked central image as (x, y, signed mu), or None."""
        return (*self.center[0], self.center[1]) if self.center else None

    def better(self, other):
        """Restore the limits first, then lower the Loss."""
        if self.violation > 0. or other.violation > 0.:
            return (self.violation < .5 * other.violation
                    or (self.violation == 0. < other.violation))
        return self.loss < other.loss


class _Descent:
    def __init__(self, ctx, loss, center=None, fixed=None):
        self.ctx, self.loss, self.local = ctx, loss, ctx.single
        self.lo, self.hi = ctx.bounds.T
        fixed = dict(fixed or {})
        self.free = np.array([i for i in range(len(self.lo)) if i not in fixed], dtype=int)
        self.width = (self.hi - self.lo)[self.free]
        if not np.all(self.width > 0):
            raise ValueError("zero-width coordinates must be fixed in the config")
        self.edged = ~ctx.periodic[self.free]       # an angle with a full turn has no edge
        self.center, self.tracked = center, None
        self.cut = (1. - _CENTER_MARGIN) * ctx.verifier.thresholds["ignore_center_mag"]
        self.signs = None
        self.folds = []
        self.calls = self.steps = 0
        self.rows = [fn for fn, used in ((ctx.slack, ctx.constraints),
                                         (loss.margins, loss.limits is not None)) if used]
        x = self.lo.copy()
        for i, value in fixed.items():
            x[i] = value
        found = [solver_margins(fn, x, ctx.bounds, self.free) for fn in self.rows]
        self.units = [units for units, _ in found]
        self.margins = np.concatenate([margins for _, margins in found]) if found else 0.
        self.dims = self._limit_dims()

    # -- limits --------------------------------------------------------------
    def slack(self, x):
        """Signed distances to the physical constraints and the block's limits."""
        rows = [fn(x) / unit for fn, unit in zip(self.rows, self.units)]
        return np.nan_to_num(np.concatenate(rows), nan=-1.) if rows else np.empty(0)

    def _limit_dims(self):
        """(column, coordinate) of the free parameters that move any limit."""
        moving = set(self.loss.dims) if self.loss.limits is not None else set()
        if self.ctx.constraints:
            x = self.lo + .37 * (self.hi - self.lo)
            before = self.ctx.slack(x)
            for i in self.free:
                y = x.copy()
                y[i] = self.lo[i] + .61 * (self.hi[i] - self.lo[i])
                if not np.array_equal(self.ctx.slack(y), before):
                    moving.add(i)
        return [(k, i) for k, i in enumerate(self.free) if i in moving]

    def slack_jacobian(self, x):
        """Derivatives in box-normalized free coordinates. No lens is solved."""
        rows = np.zeros((len(self.slack(x)), len(self.free)))
        columns, axes = zip(*self.dims)
        rows[:, columns] = box_jacobian(self.slack, x, self.ctx.bounds, axes)
        return rows

    # -- one lens solve ------------------------------------------------------
    def solve(self, x):
        """Images and derivatives. ValueError when a branch or its parity is lost."""
        self.calls += 1
        b = self.local.branch(x)
        if self.signs is None:
            self.signs = np.sign(b.mu)
        elif np.any(np.sign(b.mu) != self.signs):
            raise ValueError("image parity changed")
        loss = self.loss.open_value(b.theta, b.mu, x)
        violation = float(np.sum(np.maximum(0., -self.slack(x))))
        center = ()
        if self.center is not None:
            if self.tracked is None:
                self.tracked = TrackedImage(self.ctx, x, self.center)
            center = self.tracked(x)
            mu = center[1]
            violation += max(0., abs(mu) / self.cut - 1. - .5 * _CENTER_MARGIN)
        if not np.isfinite(loss) or loss >= INVALID_LOSS:
            raise ValueError("the Loss rejects these images")
        folds = tuple(self._room(fold, x) for fold in self.folds)
        violation += sum(max(0., -room - .1 * _FOLD_MARGIN / _FOLD_UNIT) for room, _ in folds)
        return _Model(x.copy(), b, loss, violation, center, folds)

    @staticmethod
    def _room(fold, x):
        """How far the source may still move towards this caustic."""
        try:
            _, distance, slope = fold(x)
        except ValueError:          # the fold is gone, or too far away to matter
            return 1., np.zeros(len(x))
        return (distance - _FOLD_MARGIN) / _FOLD_UNIT, slope / _FOLD_UNIT

    def keep(self, folds, x):
        """Go on with the folds of an earlier fit, as far as this start respects them."""
        for fold in folds:
            try:
                if fold(x, jac=False)[1] >= .9 * _FOLD_MARGIN:
                    self.folds.append(fold)
            except ValueError:
                pass

    def avoid(self, bad, back, images, center, clean=True):
        """Constrain the images of the model `bad` that belong to no observed one.

        A pair of them appears where the source crosses a fold caustic. The
        distance to it is smooth, so that a fit can move along the caustic
        instead of stopping in front of it, or leave it again. The central image
        has to stay below its cut. The fit goes on from the model `back`, and
        clean says that `back` has none of these images. Returns False if
        nothing new was understood.
        """
        known = [*bad.branch.theta, *([bad.center[0]] if bad.center else [])]
        rest = [r for r in images if min(np.linalg.norm(t - r[:2]) for t in known) > 2e-4]
        count, dimmed = len(self.folds), False
        if self.center is None and center in rest and self.cut > 0.:
            tracked = TrackedImage(self.ctx, bad.x, center)
            try:
                tracked(back.x, jac=False)
            except ValueError:
                pass
            else:
                self.center, self.tracked, dimmed = center, tracked, True
                rest.remove(center)
        plus = [np.array(r[:2]) for r in rest if r[2] > 0]
        pairs = []
        for r in (np.array(r[:2]) for r in rest if r[2] < 0):
            # The other image of a very close pair can be missing in the list.
            near = min(plus, key=lambda p: np.linalg.norm(r - p), default=None)
            if near is not None:
                plus = [p for p in plus if p is not near]
            pairs.append(r if near is None else [r, near])
        for near in pairs + plus:
            try:
                point, distance, _ = self.local.fold(bad.x, near, jac=False)
                fold = Tracked(self.ctx, self.local.fold, bad.x, point)
                if (distance < _FOLD_MARGIN and (not clean or fold(back.x, jac=False)[1] > 0.)
                        and not any(np.linalg.norm(point - f(bad.x, jac=False)[0]) < 1e-4
                                    for f in self.folds)):
                    self.folds.append(fold)
            except ValueError:
                continue
        return dimmed or len(self.folds) > count

    def jacobian(self, m):
        """Weighted residual derivatives in box-normalized free coordinates."""
        loss, b = self.loss, m.branch
        # A position without weight still has to stay on its image branch.
        wp = np.sqrt(np.maximum(loss.pos_weights, 1e-4 * loss.scale)) * loss._pos
        J = np.vstack((b.dtheta.reshape(-1, len(self.lo)) * np.repeat(wp, 2)[:, None],
                       b.dmu * (np.sqrt(loss.mag_weights) * loss._mag)[:, None]))
        return J[:, self.free] * self.width

    # -- one turn ------------------------------------------------------------
    def turn(self, m, steps):
        """Up to `steps` SLSQP iterations. Returns the best model on the way."""
        free, w = self.free, self.width
        z0 = (m.x[free] - self.lo[free]) / w
        scale = max(1., abs(m.loss))
        # The scaled Loss has nearly unit curvature in u = inv(T) (z - z0).
        _, s, basis = np.linalg.svd(self.jacobian(m), full_matrices=True)
        curvature = np.zeros(len(free))
        curvature[:len(s)] = 2. * s[:len(free)]**2 / scale
        T = (basis.T / np.sqrt(1. + curvature)) @ basis
        columns = T * w[:, None]
        nu = len(free)
        best, cache = m, [None, None]
        lensed = len(self.folds) + (self.center is not None)    # limits that need a lens solve

        def place(u):
            x = m.x.copy()
            x[free] = self.ctx.into_box(self.lo[free] + w * (z0 + T @ u), free)
            return x

        def evaluate(u):
            """(value, gradient, slack of the central image and of the folds, derivatives)"""
            nonlocal best
            key = u.tobytes()
            if cache[0] != key:
                x = place(u)
                try:
                    p = self.solve(x)
                    b = p.branch
                    f, dt, dm, dx = self.loss.gradient(b.theta, b.mu, x)
                    g = (np.einsum("ij,ijk->k", dt, b.dtheta) + dm @ b.dmu + dx)[free] @ columns
                    rows = [(room, slope[free] @ columns) for room, slope in p.folds]
                    if p.center:
                        _, mu, dmu = p.center
                        rows.append((1. - abs(mu) / self.cut,
                                     -np.sign(mu) / self.cut * dmu[free] @ columns))
                    c, dc = np.array([v for v, _ in rows]), np.array([d for _, d in rows])
                    if not np.isfinite(g).all():
                        raise ValueError("nonfinite derivative")
                    if p.better(best):
                        best = p
                    row = f / scale, g / scale, c, dc
                except _LOST:
                    row = 1e8, np.zeros(nu), -np.ones(lensed), np.zeros((lensed, nu))
                cache[:] = key, row
            return cache[1]

        def limits(u):
            z = (z0 + T @ u)[self.edged]
            rows = [z, 1. - z]
            if self.dims:
                rows.append(self.slack(place(u)) - self.margins)
            if lensed:
                rows.append(evaluate(u)[2])
            return np.concatenate(rows)

        def limits_jacobian(u):
            rows = [T[self.edged], -T[self.edged]]
            if self.dims:
                rows.append(self.slack_jacobian(place(u)) @ T)
            if lensed:
                rows.append(evaluate(u)[3])
            return np.vstack(rows)

        fit = minimize(lambda u: evaluate(u)[0], np.zeros(nu), jac=lambda u: evaluate(u)[1],
                       method="SLSQP", options={"ftol": 1e-12, "maxiter": steps},
                       constraints={"type": "ineq", "fun": limits, "jac": limits_jacobian})
        self.steps += max(1, fit.nit)
        # An interrupted run can end a hair outside a curved limit. Step back.
        u = fit.x
        for _ in range(3):
            if not np.isfinite(u).all() or evaluate(u)[0] >= min(1e8, best.loss / scale):
                break
            c = limits(u)
            out = c < 0.
            if not np.any(out):
                break
            u = u + np.linalg.lstsq(limits_jacobian(u)[out], 1e-8 - c[out], rcond=None)[0]
        return best


def descend(ctx, x, *, loss=None, maxiter=50, center=None, fixed=None, tol=1e-7,
            turn=_TURN, check=None, images=None, folds=()):
    """Follow a Loss downhill, ctx.loss by default. Returns a LocalFit proposal.

    center = (x, y, signed mu) keeps that extra image below the central cut.
    fixed maps a coordinate index to a search value. The start may violate a
    limit: the first steps then restore it, and only allowed points are returned.
    check(x) is asked after every turn. Where it returns False the search goes
    back to the last good model and continues with shorter turns. With images(x),
    all visible images of the rejected model and its central image, it first tries
    to go on with a constraint: along the caustic where an additional pair appears,
    or with a central image below its cut. A start with such images is repaired in
    the same way. folds are caustics of an earlier fit.
    success means that a whole turn found no further decrease.
    """
    from .polish import LocalFit
    start = perf_counter()
    x = seed_vector(ctx.problem, x)
    for i, value in (fixed or {}).items():
        x[i] = value
    task = _Descent(ctx, loss or ctx.loss, center, fixed)
    message, done, path, safe = "step budget", False, [], None
    task.keep(folds, x)
    try:
        m = task.solve(x)
        clean = check is None or images is None or check(x)
        if not clean and task.avoid(m, m, *images(x), clean=False):
            m = task.solve(x)
    except _LOST as exc:
        m, message = None, str(exc)
    if m is not None and len(task.free):
        while task.steps < maxiter:
            if clean and m.violation == 0.:
                safe = m
            before, used, steps = m, task.steps, min(turn, maxiter - task.steps)
            m = task.turn(m, steps)
            if check is not None and m is not before and m.violation == 0.:
                if check(m.x):
                    clean = True
                elif images is not None and task.avoid(m, before, *images(m.x), clean=clean):
                    m = task.solve(before.x)
                    continue
                elif clean:
                    m, turn = before, turn // 2
                    if turn < 3:
                        message = "stopped by the check"
                        break
                    continue
            if m.violation == 0. and m is not before:
                path.append(m.x)
            if (m is before or before.violation == 0.
                    and before.loss - m.loss <= tol * max(1., abs(before.loss))):
                if steps == turn or task.steps - used < steps:
                    message, done = "converged", True
                break
        if m.violation > 0.:
            # Also a constraint added on the way can turn out to be out of reach.
            m, done = safe, False
            message = "no model inside the limits" if m is None else "stopped by the check"
    seconds = perf_counter() - start
    ctx.stats["local_seconds"] += seconds
    ctx.stats["local_evals"] += task.calls
    ctx.stats["local_runs"] += 1
    return LocalFit(x if m is None else m.x, np.inf if m is None else m.loss, done,
                    "descent", message, task.calls, seconds, path=tuple(path),
                    folds=tuple(task.folds))


def settle(ctx, x, *, loss=None, center=None, seed=0, runs=12, patience=3, popsize=128,
           tol=1e-6):
    """Finish a general Loss without derivatives, on the same image branches.

    Each run samples with CMA-ES in the metric of its first model, starting with
    a step of one standard error. The first run starts from x, the others
    from fits with randomly rescaled weights: they reach other combinations of
    tiers. The search ends after `patience` runs in a row without a decrease.
    """
    from .polish import LocalFit
    start = perf_counter()
    loss = loss or ctx.loss
    task = _Descent(ctx, loss, center)
    x = seed_vector(ctx.problem, x)
    try:
        m = task.solve(x)
    except _LOST as exc:
        return LocalFit(x, np.inf, False, "settle", str(exc), 1, perf_counter() - start)
    begin, idle = m, 0
    # Nothing is left to gain once every image is matched.
    floor = loss.open_value(loss.theta, ctx.obs.magnifications, x)
    if m.violation == 0. and m.loss - floor <= tol * max(1., abs(floor)):
        runs = 0
    for k in range(runs):
        rng = np.random.default_rng([seed, k])
        origin = m
        if k:
            other = _Descent(ctx, loss.surrogate(10. ** rng.uniform(-1., 1., 2 * ctx.obs.n)), m.image)
            try:
                origin = task.solve(other.turn(other.solve(m.x), 8).x)
            except _LOST:
                pass
            task.calls += other.calls
        trial = _population(task, origin, popsize, rng, tol)
        idle += 1
        if trial.better(m):
            if m.violation > 0. or m.loss - trial.loss > tol * max(1., abs(m.loss)):
                idle = 0
            m = trial
        if idle >= patience:
            break
    seconds = perf_counter() - start
    ctx.stats["local_seconds"] += seconds
    ctx.stats["local_evals"] += task.calls
    ctx.stats["local_runs"] += 1
    fit = descend(ctx, m.x, loss=loss, center=m.image)
    if not fit.score < m.loss:
        fit.x, fit.score = m.x, m.loss if m.violation == 0. else np.inf
    return LocalFit(fit.x, fit.score, m is not begin or fit.score < begin.loss, "settle",
                    "no further decrease" if idle >= patience or not runs else "run budget",
                    task.calls + fit.evaluations, perf_counter() - start)


class _Linear:
    """The images of a solved model, continued linearly in its parameters.

    Positions and inverse magnifications change slowly within a few standard
    errors, also close to a critical curve.
    """

    def __init__(self, m, periodic):
        def inverse(mu, dmu):
            return 1. / mu, -dmu / np.square(mu)[..., None]

        b = m.branch
        self.x, self.theta, self.dtheta, self.periodic = m.x, b.theta, b.dtheta, periodic
        self.w, self.dw = inverse(b.mu, b.dmu)
        self.center = None
        if m.center:
            mu, dmu = m.center[1:]
            self.center = inverse(np.asarray(mu), dmu)

    def __call__(self, X):
        """(theta, signed mu, |mu| of the central image) for rows of X. A row
        that crosses a critical curve gets NaN."""
        def signed(w, w0):
            return 1. / np.where(w * w0 > 0., w, np.nan)

        d = X - self.x
        d[:, self.periodic] = (d[:, self.periodic] + 90.) % 180. - 90.
        theta = self.theta + np.einsum("ijk,bk->bij", self.dtheta, d)
        mu = signed(self.w + d @ self.dw.T, self.w)
        center = None
        if self.center is not None:
            center = np.abs(signed(self.center[0] + d @ self.center[1], self.center[0]))
        return theta, mu, center


class _Exact:
    """The same interface with every lens solved. Only for analytic lenses."""

    def __init__(self, task, m):
        self.task, self.start = task, m.branch.theta
        self.extra = m.center[0] if m.center else None

    def __call__(self, X):
        task, center = self.task, None
        out = task.ctx.local.evaluate_batch(X, images=True, start=self.start, extra=self.extra)
        theta, mu, good = out[1:4]
        task.calls += len(X)
        good = good & np.all(np.sign(mu) == task.signs, axis=1)
        if task.center is not None:
            center = np.where(np.sign(out[4]) == np.sign(task.center[2]), np.abs(out[4]), np.nan)
        return theta, np.where(good[:, None], mu, np.nan), center


def _sample(task, m, images, lam, reach, rng, tol):
    """CMA-ES around m, within `reach` (scaled) standard errors of its data.

    Returns _CHECKED points and the Loss found for the first, the best one. The
    others follow at growing distance in rank: next to an edge of the Loss some
    of them stay on the good side when linear images are solved exactly.
    """
    from .cmaes import _SingleRun
    ctx, loss, lo = task.ctx, task.loss, task.lo
    width, n = task.hi - lo, len(lo)
    _, s, basis = np.linalg.svd(task.jacobian(m), full_matrices=True)
    stiff = np.zeros(n)
    stiff[:len(s)] = s[:n]
    size = max(1., abs(m.loss))
    std = np.minimum(.1, np.sqrt(max(1., .01 * size)) / np.maximum(stiff, 1e-300))
    z0 = (m.x - lo) / width
    run = _SingleRun(n, lam, min(1., reach), z0, rng, tol * size, 0.)
    run.C, run.B, run.Dv = (basis.T * std**2) @ basis, basis.T.copy(), std.copy()
    run.invsqrtC = white = (basis.T / std) @ basis
    weight, rows, values = 1e6 * loss.scale, [], []
    low, last = np.inf, 0
    # At an edge the values in a generation never become equal, so stop once
    # the best one has not moved for a while.
    while not run.stop_reason and run.gen < 500 and run.gen - last <= 20 + n:
        Z = run.ask()
        clipped = np.where(ctx.periodic, Z, np.clip(Z, 0., 1.))
        X = ctx.into_box(lo + width * clipped)
        theta, mu, center = images(X)
        good = np.isfinite(mu).all(axis=1)
        f = np.full(lam, 1e14)
        if np.any(good):
            f[good] = loss.scores(theta[good], mu[good], X[good])
        if center is not None:
            f += weight * np.nan_to_num(np.maximum(0., center / task.cut - 1.), nan=1.)
        if ctx.constraints:
            f += weight * np.array([np.square(np.minimum(ctx.slack(v), 0.)).sum() for v in X])
        if reach < np.inf:
            far = np.maximum(0., np.abs((clipped - z0) @ white) / (5. * reach) - 1.)
            f += size * np.square(far).sum(axis=1)
        rows.append(X)
        values.append(f)
        if f.min() < low - tol * size:
            low, last = float(f.min()), run.gen
        away = np.square((Z - clipped) / np.sqrt(np.maximum(np.diag(run.C), 1e-300))
                         / run.sigma).sum(axis=1)
        run.tell(Z, f + away * max(1., np.ptp(f[good]) if np.any(good) else 1.), float(f.min()))
    values = np.concatenate(values)
    order = np.argsort(values, kind="stable")
    ranks = np.unique(np.geomspace(1, len(order), _CHECKED).astype(int)) - 1
    return np.concatenate(rows)[order[ranks]], float(values[order[0]])


def _population(task, m, lam, rng, tol):
    """Search around m by sampling. Returns its best allowed model.

    The Loss has edges, but the images move smoothly. The sampling therefore
    uses their linear motion, and only its result is solved. The next round
    starts there, and reaches as far as the last prediction was good.
    An analytic lens is so cheap that a wider search with exact images is first.
    """
    loss, exact, best = task.loss, _Exact(task, m), m
    if {c.type for c in task.ctx.problem.cfg.components} <= _ANALYTIC:
        best = _best_of(task, exact, _sample(task, m, exact, lam, np.inf, rng, tol)[0], m)
    base, reach, idle = best, 1., 0
    for _ in range(_ROUNDS):
        linear = _Linear(base, task.ctx.periodic)
        X, hoped = _sample(task, base, linear, lam, reach, rng, tol)
        before, best = best, _best_of(task, exact, X, best)
        floor = tol * max(1., abs(before.loss))
        gain = before.violation > best.violation or before.loss - best.loss > floor
        idle = 0 if gain else idle + 1
        if idle >= 2 or best.violation == 0. and best.loss - hoped <= floor:
            break
        # The images at the predicted optimum correct the next linear model,
        # even if the optimum itself fell on the wrong side of an edge.
        try:
            p = task.solve(X[0])
        except _LOST:
            base, reach = best, .2 * reach
            continue
        theta, mu, _ = linear(X[:1])
        there = loss.residuals(p.branch.theta, p.branch.mu)
        error = np.linalg.norm(there - loss.residuals(theta[0], mu[0]))
        moved = np.linalg.norm(there - loss.residuals(base.branch.theta, base.branch.mu))
        if error <= .3 * moved:
            base, reach = p, min(2. * reach, 4.) if error <= .1 * moved else reach
        else:
            base, reach = p if p.better(base) else best, .2 * reach
    return best


def _best_of(task, exact, X, best):
    """The best allowed model among X, or `best` if none of them is better."""
    theta, mu, center = exact(X)
    good = np.isfinite(mu).all(axis=1)
    if center is not None:
        good &= center <= task.cut
    f = np.full(len(X), np.inf)
    if np.any(good):
        f[good] = task.loss.scores(theta[good], mu[good], X[good])
    for i in np.argsort(f, kind="stable"):
        if f[i] >= 1e11 or best.violation == 0. and not f[i] < best.loss:
            break
        if not task.dims or np.all(task.slack(X[i]) >= 0.):
            try:
                p = task.solve(X[i])
            except _LOST:
                continue
            if p.better(best):
                return p
    return best
