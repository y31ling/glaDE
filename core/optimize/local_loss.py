"""The configured Loss at local image roots, for proposals.

A back-projection score needs chi-square weights, a descent step needs values
and derivatives, and both need the distance to a limit written inside the block
(`if sers1_x**2 + sers1_y**2 > R**2: Loss = INVALID`), not a rejected plateau.
All of them are measured here from the user's own function.

Nothing in this module certifies a model. The verifier always evaluates the
original block on the full image set, so a poor approximation can waste
proposals but cannot change a reported Loss.
"""
from __future__ import annotations

import ast
import math
from copy import copy
from dataclasses import dataclass, replace

import numpy as np

from ..format.values import CodeBlock
from .costfn import INVALID_LOSS, POINT_VARIABLES, SAFE_BUILTINS
from .loss import LossConfig, UNUSED_ERR, ml_loss
from .scene import build_obs

_PROBES = (1.5, 3., 6.)     # standard errors, for the weights of a general Loss
_STEEP = 100.               # cost of a 10% violation that makes a soft limit a wall
_REJECTED = 1e11            # score of images that the Loss itself rejects


# --------------------------------------------------------------------------- #
# limits on model parameters inside a block
# --------------------------------------------------------------------------- #

def _loads(node):
    return {n.id for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _stores(node):
    return {n.id for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}


def _number(node):
    """The value of a literal expression such as 0.0473**2 + 1e-16, else None."""
    if any(isinstance(n, (ast.Name, ast.Call, ast.Attribute)) for n in ast.walk(node)):
        return None
    try:
        code = compile(ast.fix_missing_locations(ast.Expression(node)), "<limit>", "eval")
        value = float(eval(code, {"__builtins__": {}}))  # literals only
    except (ArithmeticError, TypeError, ValueError, SyntaxError):
        return None
    return value if math.isfinite(value) else None


def _gap(high, low):
    """high - low, in units of the literal side when there is one."""
    node = ast.BinOp(high, ast.Sub(), low)
    unit = next((abs(v) for v in (_number(high), _number(low)) if v), None)
    return node if unit is None else ast.BinOp(node, ast.Div(), ast.Constant(unit))


def _call(name, args):
    return args[0] if len(args) == 1 else ast.Call(ast.Name(name, ast.Load()), args, [])


def _margins(test, truth):
    """Expressions that are all >= 0 where `test` has this truth value, or None."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _margins(test.operand, not truth)
    if isinstance(test, ast.BoolOp):
        parts = [_margins(v, truth) for v in test.values]
        if any(p is None for p in parts):
            return None
        if isinstance(test.op, ast.And) == truth:
            return [m for p in parts for m in p]
        return [_call("max", [_call("min", p) for p in parts])]
    if isinstance(test, ast.Compare):
        terms, rows = [test.left, *test.comparators], []
        for a, op, b in zip(terms, test.ops, terms[1:]):
            if isinstance(op, (ast.Gt, ast.GtE)):
                a, b = b, a
            elif not isinstance(op, (ast.Lt, ast.LtE)):
                return None
            rows.append(_gap(b, a) if truth else _gap(a, b))
        return rows if truth else [_call("max", rows)]
    return None


class _Hinges(ast.NodeTransformer):
    """Replace the calls max(0, e) by numbers and remember every e."""

    def __init__(self, values=()):
        self.found, self.values = [], values

    def visit_Call(self, node):
        self.generic_visit(node)
        name = getattr(node.func, "id", getattr(node.func, "attr", ""))
        if name in ("max", "maximum") and len(node.args) == 2 and not node.keywords:
            a, b = node.args
            for zero, e in ((a, b), (b, a)):
                if _number(zero) == 0.:
                    self.found.append(e)
                    k = len(self.found) - 1
                    return ast.Constant(self.values[k] if k < len(self.values) else 0.)
        return node


def _copy(node):
    return ast.parse(ast.unparse(node), mode="eval").body


def _walls(expression):
    """Margins of steep penalties K*max(0, e)**p in a parameter-only term."""
    seen = _Hinges()
    seen.visit(_copy(expression))
    rows = []
    for k, e in enumerate(seen.found):
        sides = (e.left, e.right) if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Sub) else ()
        unit = next((abs(v) for v in map(_number, sides) if v), 1.)
        trial = _Hinges([.1 * unit if j == k else 0. for j in range(len(seen.found))])
        cost = _number(trial.visit(_copy(expression)))
        if cost is not None and cost >= _STEEP:
            rows.append(ast.BinOp(ast.UnaryOp(ast.USub(), e), ast.Div(), ast.Constant(unit)))
    return rows


@dataclass
class Limits:
    """Signed distances to the limits of a block, compiled from its own text."""
    code: object
    hard: int          # `if ...: Loss = INVALID`, removed from the open block
    steep: int         # steep penalties, still charged by the open block

    def __call__(self, params):
        """(hard, steep) margins, >= 0 inside. NaN where the code cannot run."""
        ns = dict(params, np=np, math=math, INVALID=INVALID_LOSS, _hard=[], _steep=[])
        ns["__builtins__"] = SAFE_BUILTINS
        try:
            exec(self.code, ns)  # noqa: S102 - statements of the user's own block
            hard, steep = (np.array(ns[k], dtype=float) for k in ("_hard", "_steep"))
            if len(hard) == self.hard and len(steep) == self.steep:
                return hard, steep
        except Exception:  # noqa: BLE001 - the block itself reports this
            pass
        return np.full(self.hard, np.nan), np.full(self.steep, np.nan)


def split_limits(block, parameters):
    """Separate a block into its open part and its limits on `parameters`.

    Only plain top-level statements are recognized: rejections by a condition on
    model parameters, and steep hinges on them. Everything else stays in the
    open block and is searched as a general function.
    """
    try:
        body = ast.parse(block.source).body
    except SyntaxError:
        return block, None
    name = block.name
    known = set(parameters) | set(SAFE_BUILTINS) | {"np", "math", "INVALID"}

    def rejects(node):
        return (isinstance(node, ast.If) and len(node.body) == 1
                and isinstance(node.body[0], ast.Assign)
                and _stores(node.body[0]) == {name}
                and isinstance(node.body[0].value, ast.Name)
                and node.body[0].value.id == "INVALID")

    # A later plain assignment to Loss would overwrite an earlier rejection.
    start = max((i for i, node in enumerate(body)
                 if not rejects(node) and name in _stores(node)
                 and not isinstance(node, ast.AugAssign)), default=-1)
    kept, steps, counts = [], [], dict(_hard=0, _steep=0)

    def record(kind, rows):
        for row in rows:
            steps.append(ast.Expr(ast.Call(ast.Attribute(ast.Name(kind, ast.Load()), "append",
                                                         ast.Load()), [row], [])))
            counts[kind] += 1

    for i, node in enumerate(body):
        if i > start and rejects(node) and _loads(node.test) <= known:
            rows = _margins(node.test, False)
            if rows is not None:
                record("_hard", rows)
                kept.extend(node.orelse)
                continue
        kept.append(node)
        stored = _stores(node)
        if (isinstance(node, ast.AugAssign) and stored == {name}
                and isinstance(node.op, ast.Add) and _loads(node.value) <= known):
            record("_steep", _walls(node.value))
        elif isinstance(node, (ast.Assign, ast.AugAssign)) and name not in stored:
            value = _loads(node.value)
            if isinstance(node, ast.AugAssign):
                value |= stored
            if value <= known and all(isinstance(t, ast.Name) for t in getattr(
                    node, "targets", [getattr(node, "target", None)])):
                steps.append(node)
                known |= stored
            else:
                known -= stored
        else:
            known -= stored
    if not sum(counts.values()):
        return block, None
    code = compile(ast.fix_missing_locations(ast.Module(steps, [])), "<limits>", "exec")
    source = ast.unparse(ast.Module(kept, [])) + "\n"
    return (CodeBlock(source=source, name=name, origin=block.origin),
            Limits(code, counts["_hard"], counts["_steep"]))


# --------------------------------------------------------------------------- #
# the Loss at given image positions and magnifications
# --------------------------------------------------------------------------- #

class LocalLoss:
    """Value, derivatives and chi-square weights of one configured Loss.

    ``pos_weights`` and ``mag_weights`` multiply the squared standardized
    residuals. With ``quadratic`` they reproduce the data part of the Loss
    exactly. ``direct`` also says that no model parameter enters. Otherwise the
    weights only steer the global proxies, and every local step and comparison
    uses the function itself.
    """

    def __init__(self, problem):
        self.problem = problem
        self.obs = obs = build_obs(problem.cfg)
        self.cfg = cfg = LossConfig.from_cfg(problem.cfg)
        self.theta = obs.positions - obs.center_offset
        used = obs.pos_sigma_mas < UNUSED_ERR
        self.unit_pos = np.where(used, obs.pos_sigma_mas, 1.) / 1000.
        self._pos = np.where(used, 1. / self.unit_pos, 0.)
        used = obs.mag_errors < UNUSED_ERR
        self.unit_mag = np.where(used, obs.mag_errors, 1.)
        self._mag = np.where(used, 1. / self.unit_mag, 0.)
        self._ids = np.arange(obs.n)
        self._bounds = np.asarray(problem.bounds, float).reshape(-1, 2)
        fn = cfg.loss_fn()
        self.uses_model = cfg.wants_model(fn)
        self.limits, self._open, self.dims = None, cfg, []
        if self.uses_model:
            builtin = {v.name for v in POINT_VARIABLES}
            names = (fn.needed & cfg._model_set()) - builtin
            block, self.limits = split_limits(cfg.loss_block, names)
            self._open = replace(cfg, loss_block=block)
            self.dims = self._dependencies(sorted(names))
        self.scale = 1.
        self.guard = 0.             # see guarded()
        self._measure()

    # -- parameters ----------------------------------------------------------
    def _dependencies(self, names):
        """Search coordinates that move a parameter used in the block."""
        lo, hi = self._bounds.T

        def used(x):
            values = self.cfg.model_vars(self.problem.make_scene(x))
            return [values[n] for n in names]

        x = lo + .37 * (hi - lo)
        before, rows = used(x), []
        for i in range(len(x)):
            y = x.copy()
            y[i] = lo[i] + .61 * (hi[i] - lo[i])
            if used(y) != before:
                rows.append(i)
        return rows

    def _scene(self, x):
        return self.problem.make_scene(x) if self.uses_model else None

    def margins(self, x):
        """Signed distances to every recognized limit, hard ones first."""
        if self.limits is None:
            return np.empty(0)
        return np.concatenate(self.limits(self.cfg.model_vars(self._scene(x))))

    # -- values --------------------------------------------------------------
    def _evaluate(self, cfg, theta, mu, scene):
        o = self.obs
        if self.guard:              # longer residuals, unchanged at an exact fit
            d = theta - self.theta
            size = np.linalg.norm(d, axis=1) * self._pos
            theta = theta + (self.guard / np.maximum(1., size))[:, None] * d
            d = mu - np.copysign(o.magnifications, mu)
            mu = mu + self.guard / np.maximum(1., np.abs(d) * self._mag) * d
        pos = theta + o.center_offset
        delta = np.linalg.norm(pos - o.positions, axis=1) * 1000.
        return ml_loss(delta, mu, o.magnifications, o.mag_errors, o.pos_sigma_mas, cfg,
                       pred_pos=pos, obs=o, obs_idx=self._ids, scene=scene)

    def value(self, theta, mu, x):
        """The configured Loss, INVALID_LOSS outside its limits."""
        return self._evaluate(self.cfg, theta, mu, self._scene(x))

    def open_value(self, theta, mu, x):
        """The same function continued beyond the recognized hard limits."""
        return self._evaluate(self._open, theta, mu, self._scene(x))

    def disagreement(self, theta, mu, images):
        """Largest difference between two solutions of the same model, in standard
        errors: its local images, and the rows (x, y, mu) of the full check."""
        rows = np.asarray(images, float).reshape(-1, 3)
        if not len(rows):
            return 0.
        rows = rows[np.linalg.norm(theta[:, None] - rows[:, :2], axis=2).argmin(axis=1)]
        return float(max(np.max(np.linalg.norm(theta - rows[:, :2], axis=1) * self._pos),
                         np.max(np.abs(np.abs(mu) - np.abs(rows[:, 2])) * self._mag)))

    def guarded(self, margin):
        """The same Loss with every residual longer by `margin` standard errors.

        Tiers put the optimum right on an edge, where the images of the full
        check can fall on the other side. A margin beyond the disagreement() of
        the two solvers prevents this, and hardly moves an optimum between the
        edges. A quadratic Loss has no edge and stays as it is.
        """
        if self.quadratic:
            return self
        other = copy(self)
        other.guard = float(margin)
        return other

    def residuals(self, theta, mu):
        """Standardized (x, y) and |mu| residuals, as in LocalEvaluator."""
        r = (theta - self.theta) * self._pos[:, None]
        return np.r_[r.ravel(), (np.abs(mu) - np.abs(self.obs.magnifications)) * self._mag]

    def surrogate(self, factors=1.):
        """A weighted chi-square with the same recognized limits.

        factors (2N,) rescale the weights of the positions and of the fluxes.
        Its minima trade the images off against each other, which is where the
        optimum of any Loss that grows with every residual has to lie.
        """
        n = self.obs.n
        w = np.r_[self.pos_weights, self.mag_weights] * factors
        terms = [f"{v!r}*chi2_{'pos' if i < n else 'mag'}_img{i % n + 1}"
                 for i, v in enumerate(w.tolist())]
        block = CodeBlock(source="Loss = " + " + ".join(terms) + "\n", name="Loss")
        other = copy(self)
        other._open = replace(self._open, loss_block=block)
        other.pos_weights, other.mag_weights = w[:n], w[n:]
        other.quadratic, other.guard = True, 0.
        other.dims = self.dims if self.limits is not None else []
        return other

    def squared(self, theta, mu):
        """The weighted chi-square that stands in for a general Loss."""
        r = self.residuals(theta, mu)
        return float(np.r_[np.repeat(self.pos_weights, 2), self.mag_weights] @ r**2)

    def scores(self, theta, mu, X):
        """Rank proposals by the open Loss, plus graded violations of hard limits.

        Images that the Loss rejects rank after all others, by the weighted
        chi-square, so that a population can still find the accepted region.
        """
        out = np.array([self.open_value(t, m, x) for t, m, x in zip(theta, mu, X)])
        for i in np.flatnonzero(out >= INVALID_LOSS):
            chi2 = self.squared(theta[i], mu[i])
            out[i] = _REJECTED * (1. + chi2 / (1. + chi2))
        if self.limits is not None and self.limits.hard:
            out += self._violations(X)
        return np.minimum(out, INVALID_LOSS)

    def _violations(self, X):
        rows = np.array([self.margins(x)[:self.limits.hard] for x in X]).reshape(len(X), self.limits.hard)
        rows = np.nan_to_num(np.minimum(rows, 0.), nan=-1.)
        return 1e6 * self.scale * np.square(rows).sum(axis=1)

    def parameter_costs(self, X):
        """What the parameters alone cost, at a perfect fit to every image.

        Rows that agree in the coordinates used by the block share one call, so
        a scan over other components costs nothing.
        """
        X = np.atleast_2d(X)
        if not self.dims:
            return np.zeros(len(X))
        rows, index = np.unique(X[:, self.dims], axis=0, return_index=True, return_inverse=True)[1:]
        Z = X[rows]
        cost = np.array([self.open_value(self.theta, self.obs.magnifications, x) for x in Z])
        cost = np.where(cost < INVALID_LOSS, cost - self._zero, INVALID_LOSS)
        if self.limits is not None and self.limits.hard:
            cost = cost + self._violations(Z)
        return cost[index.ravel()]

    # -- derivatives ---------------------------------------------------------
    @staticmethod
    def _slope(f, plus, minus, h):
        """Central difference, one-sided next to a jump, zero at a kink's floor."""
        a = (plus - f) / h if plus < INVALID_LOSS else np.inf
        b = (f - minus) / h if minus < INVALID_LOSS else -np.inf
        if a > 0. > b:
            return 0.
        if abs(a - b) > .1 * min(abs(a), abs(b)):
            return a if abs(a) < abs(b) else b
        return .5 * (a + b)

    def gradient(self, theta, mu, x):
        """(open Loss, d/dtheta, d/dmu, explicit d/dx) at one set of images."""
        scene = self._scene(x)
        f = self._evaluate(self._open, theta, mu, scene)
        if self.quadratic:
            dt = 2. * (self.pos_weights * self._pos**2)[:, None] * (theta - self.theta)
            dm = (2. * self.mag_weights * self._mag**2 * np.sign(mu)
                  * (np.abs(mu) - np.abs(self.obs.magnifications)))
        else:
            dt, dm = np.zeros_like(theta), np.zeros_like(mu)
            for i, j in np.ndindex(theta.shape):
                h = 1e-5 * self.unit_pos[i]
                p, m = theta.copy(), theta.copy()
                p[i, j] += h
                m[i, j] -= h
                dt[i, j] = self._slope(f, self._evaluate(self._open, p, mu, scene),
                                       self._evaluate(self._open, m, mu, scene), h)
            for i in range(len(mu)):
                h = 1e-5 * self.unit_mag[i]
                p, m = mu.copy(), mu.copy()
                p[i] += h
                m[i] -= h
                dm[i] = self._slope(f, self._evaluate(self._open, theta, p, scene),
                                    self._evaluate(self._open, theta, m, scene), h)
        return f, dt, dm, self.explicit_gradient(theta, mu, x, f)

    def explicit_gradient(self, theta, mu, x, f=None):
        dx = np.zeros(len(x))
        if self.dims:
            f = self.open_value(theta, mu, x) if f is None else f
            lo, hi = self._bounds.T
            for i in self.dims:
                h = 1e-6 * (hi[i] - lo[i])
                trials = []
                for s in (h, -h):
                    y = x.copy()
                    y[i] = np.clip(y[i] + s, lo[i], hi[i])
                    trials.append(self.open_value(theta, mu, y) if y[i] != x[i] else INVALID_LOSS)
                dx[i] = self._slope(f, *trials, h)
        return dx

    # -- weights -------------------------------------------------------------
    def _images(self, r):
        """Image positions and signed mu with these standardized residuals."""
        n = self.obs.n
        mags = self.obs.magnifications
        sign = np.where(mags < 0, -1., 1.)
        return (self.theta + r[:2*n].reshape(n, 2) * self.unit_pos[:, None],
                sign * np.maximum(np.abs(mags) + r[2*n:] * self.unit_mag, 0.))

    def _references(self):
        """Models at which to measure the weights, cheapest parameters first."""
        lo, hi = self._bounds.T
        middle = .5 * (lo + hi)
        if not self.dims:
            return [middle]
        from scipy.stats import qmc
        X = np.tile(middle, (65, 1))
        X[1:, self.dims] = (lo + (hi - lo) * qmc.Sobol(len(lo), seed=1).random(64))[:, self.dims]
        cost = self.parameter_costs(X)
        order = np.argsort(cost, kind="stable")
        return [X[i] for i in order[:3] if cost[i] < INVALID_LOSS]

    def _measure(self):
        n = self.obs.n
        self._zero = 0.
        self.quadratic = False
        self.pos_weights = np.ones(n)
        self.mag_weights = np.ones(n)
        self.sensitive = True       # does the Loss react to the images at all?
        models = self._references()
        if not models:
            return                  # rejected everywhere we looked: unit weights
        x = models[0]
        zero = np.zeros(3 * n)
        self._zero = base = self.open_value(*self._images(zero), x)
        active = np.r_[np.repeat(self._pos > 0, 2), self._mag > 0]

        def rise(i, t):
            r = zero.copy()
            r[i] = t
            images = self._images(r)
            t = self.residuals(*images)[i]
            f = self.open_value(*images, x)
            return np.inf if f >= INVALID_LOSS else (f - base) / t**2 if t else 0.

        single = np.array([rise(i, 3.) if active[i] else 0. for i in range(3 * n)])
        pairs = single[:2*n].reshape(n, 2)
        if (np.isfinite(single).all() and np.all(single >= 0) and
                np.allclose(pairs[:, 0], pairs[:, 1], rtol=1e-9, atol=1e-12)):
            self.quadratic = self._confirm(single, models, active)
        if self.quadratic:
            # Remove the roundoff of the finite probe from weights like 0.1.
            weights = np.r_[pairs.mean(axis=1), single[2*n:]]
            tidy = np.round(weights, 9)
            weights = np.where(np.isclose(weights, tidy, rtol=1e-9, atol=1e-12), tidy, weights)
            self.pos_weights, self.mag_weights = weights[:n], weights[n:]
        else:
            rows = np.array([[rise(i, s * t) for t in _PROBES for s in (1., -1.)]
                             if active[i] else [0.] * (2 * len(_PROBES)) for i in range(3 * n)])
            rows = np.maximum(rows, 0.)
            finite = rows[np.isfinite(rows)]
            # A rejection at some deviation acts like a very heavy weight.
            rows[~np.isfinite(rows)] = 1e2 * max(1., finite.max(initial=0.))
            mean = rows.mean(axis=1)
            self.pos_weights = mean[:2*n].reshape(n, 2).mean(axis=1)
            self.mag_weights = mean[2*n:]
        weights = np.r_[self.pos_weights, self.mag_weights]
        self.sensitive = bool(np.any(weights > 0))
        self.scale = max(1., float(weights.max()))
        for row, unit in ((self.pos_weights, self._pos), (self.mag_weights, self._mag)):
            # An observation without an error bar has no residual to weight.
            row[unit == 0] = row[unit > 0].mean() if np.any(unit > 0) else 1.
        if not self.sensitive:
            self.pos_weights, self.mag_weights = np.ones(n), np.ones(n)

    def _confirm(self, w, models, active):
        """Is the data part a weighted sum of squares, at any size and any model?"""
        rng = np.random.default_rng(3)
        for x in models:
            base = self.open_value(*self._images(np.zeros(len(w))), x)
            for size in np.geomspace(.03, 1000., 24):
                r = rng.normal(size=len(w)) * size * active * (rng.random(len(w)) < .7)
                images = self._images(r)
                r = self.residuals(*images)
                expected = base + w @ r**2
                f = self.open_value(*images, x)
                if not abs(f - expected) <= 1e-9 * max(1., abs(f), abs(base)):
                    return False
        return True

    @property
    def direct(self):
        return self.quadratic and not self.uses_model

    @property
    def plain(self):
        """Exactly chi2_pos + chi2_mag, apart from an irrelevant constant."""
        return self.direct and bool(np.all(np.r_[self.pos_weights, self.mag_weights] == 1.))

    def describe(self):
        def text(values):
            v = np.unique(np.round(values, 6))
            return f"{v[0]:g}" if len(v) == 1 else "[" + ", ".join(f"{x:.3g}" for x in values) + "]"

        weights = f"{text(self.pos_weights)}*chi2_pos + {text(self.mag_weights)}*chi2_mag"
        extra = ""
        if self.limits is not None:
            extra = f", {self.limits.hard + self.limits.steep} parameter limit(s) from the block"
        if self.quadratic:
            more = " plus its parameter terms" if self.uses_model else ""
            return f"Loss: {weights}{more}, minimized directly{extra}."
        return (f"Loss: general function. Global proposals use {weights}, "
                f"local steps minimize the Loss itself{extra}.")
