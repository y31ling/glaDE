"""Local proposals. Keep this layer independent of global image selection.

All fits work in a scaled box. The Jacobian supplied by LocalEvaluator is in
search coordinates, including log10 masses. An augmented fit adds the image
offsets in units of their astrometric errors and enforces the lens equations.

A context built with use_loss=True descends on the configured Loss itself
(descent.py). The residual methods below also serve that context as long as the
Loss is a weighted sum of squares.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, minimize

from .research import (SearchContext, TrackedImage, box_jacobian, build_problem,
                       seed_vector, solver_margins, squared_errors)


@dataclass
class LocalFit:
    x: np.ndarray
    score: float
    success: bool
    method: str
    message: str
    evaluations: int
    seconds: float
    verification: object = None
    path: tuple = ()         # allowed models on the way, the last one is x
    folds: tuple = ()        # caustics that the fit had to stay outside of


def _error_jacobian(r, J):
    """Derivative of the squared radial position and flux residuals."""
    n = r.size // 3
    d = 2 * r[:, None] * J
    return np.vstack([d[:2*n:2] + d[1:2*n:2], d[2*n:]])


def refine_local(ctx, x, *, target="loss", method="auto", fixed=None,
                 maxiter=50, autodiff=True, center=None, arc=None,
                 axis=None, q_max=3., repair_steps=0):
    """Return a *proposal*, not an audited solution. fixed maps index to search value.

    method="auto" selects "descent" for a configured Loss, and otherwise TRF,
    or SLSQP with constraints or a q target.
    """
    limit = target in {"lower", "upper"}
    if target not in {"loss", "q"} and not limit:
        raise ValueError("target must be 'loss', 'q', 'lower' or 'upper'")
    if not limit and axis is not None:
        raise ValueError("axis is only for a lower or upper limit")
    if repair_steps < 0 or (repair_steps and not limit):
        raise ValueError("repair_steps is a nonnegative budget for a lower or upper limit")
    if method not in {"auto", "descent", "trf", "slsqp", "augmented", "gn", "powell"}:
        raise ValueError(f"unknown local optimizer {method!r}")
    loss = getattr(ctx, "loss", None) if target == "loss" else None
    if method == "descent" and (loss is None or not autodiff or arc is not None):
        raise ValueError("descent needs a configured Loss and analytic derivatives")
    if loss is not None and method in {"trf", "slsqp", "augmented"} and not loss.direct:
        raise ValueError(f"{method} needs a Loss that is a weighted chi2_pos + chi2_mag; use descent")
    start = perf_counter()
    x = seed_vector(ctx.problem, x)
    fixed = dict(fixed or {})
    for i, value in fixed.items():
        if i not in range(len(x)) or not ctx.bounds[i, 0] <= value <= ctx.bounds[i, 1]:
            raise ValueError(f"invalid pinned parameter {i}={value}")
        x[i] = value
    free = np.array([i for i in range(len(x)) if i not in fixed], dtype=int)
    if limit:
        labels = [ctx.problem.dims[i].label for i in free]
        if axis not in labels or not np.isfinite(q_max) or q_max <= 0:
            raise ValueError("a limit requires a free axis label and positive finite q_max")
        index = labels.index(axis)
        # At an exact fit all squared-error gradients vanish. Start SLSQP
        # with a small first displacement, not a jump across the entire box.
        direction = .001 if target == "lower" else -.001
        if method == "auto":
            method = "slsqp"
        if method not in {"slsqp", "augmented"}:
            raise ValueError("a limit requires SLSQP or an augmented fit")
    if loss is not None and autodiff and arc is None and method in {"auto", "descent"}:
        if maxiter < 1:
            raise ValueError("maxiter must be positive")
        from .descent import descend
        return descend(ctx, x, maxiter=maxiter, center=center, fixed=fixed)
    if method == "auto":
        method = ("powell" if ctx.local is None else
                  "slsqp" if target == "q" or ctx.constraints or center is not None or arc is not None else "trf")
        if loss is not None and not loss.direct and method != "powell":
            # Without derivatives only Powell evaluates a general Loss itself.
            if center is not None or arc is not None:
                raise ValueError("without descent, a central image or an arc needs a Loss "
                                 "that is a weighted chi2_pos + chi2_mag")
            method = "powell"
    if arc is not None:
        if method not in {"slsqp", "augmented"} or fixed:
            raise ValueError("an arclength correction uses free, box-normalized coordinates")
        tangent, offset = arc
        tangent = np.asarray(tangent, float)
        if tangent.shape != x.shape or not np.isfinite(tangent).all() or not np.isfinite(offset):
            raise ValueError("invalid arclength hyperplane")
    if center is not None and method not in {"slsqp", "augmented"}:
        raise ValueError("a tracked central image requires SLSQP or an augmented fit")
    if method in {"trf", "gn"} and (target == "q" or ctx.constraints):
        raise ValueError("q and nonlinear constraints require SLSQP or augmented fits")
    if method != "powell" and ctx.local is None:
        raise ValueError(f"local evaluator unavailable: {ctx.local_reason}")
    if method == "gn" and fixed:
        raise ValueError("use trf or slsqp to pin individual coordinates")
    if maxiter < 1:
        raise ValueError("maxiter must be positive")

    calls = 0

    def result(candidate, score, success, reason):
        dt = perf_counter() - start
        ctx.stats["local_seconds"] += dt
        ctx.stats["local_evals"] += calls
        ctx.stats["local_runs"] += 1
        return LocalFit(candidate.copy(), float(score), bool(success), method,
                        str(reason), calls, dt)

    if not len(free):
        ok = ctx.allowed(x)
        if center is not None:
            try:
                _, mu, _ = ctx.single.point_branch(x, center[:2], jac=False)
                ok &= (np.sign(mu) == np.sign(center[2]) and
                       abs(mu) <= ctx.verifier.thresholds["ignore_center_mag"])
            except ValueError:
                ok = False
        return result(x, ctx.scores(x, target)[0] if ok else np.inf, ok, "all coordinates pinned")
    if method == "gn":
        proposed = ctx.local.polish_batch(x[None, :], steps=maxiter)[0]
        scores = ctx.scores([x, proposed], target)
        calls = maxiter
        k = int(scores[1] < scores[0])
        return result((x, proposed)[k], scores[k], k, "fixed step budget")

    lo, hi = ctx.bounds[free].T
    width = hi - lo
    if not np.all(width > 0):
        raise ValueError("zero-width coordinates must be fixed in the config")
    z0 = (x[free] - lo) / width
    nf = len(free)
    # Angles with a full turn in their box have no edge to stop at.
    turning = ctx.periodic[free] & (arc is None and method != "powell")
    if limit:
        turning[index] = False
    bounds = [(None, None) if t else (0., 1.) for t in turning]

    def unpack(z):
        p = x.copy()
        p[free] = ctx.into_box(lo + width * z[:nf], free)
        return p

    if method == "powell":
        def black_box(z):
            nonlocal calls
            calls += 1
            return ctx.scores(unpack(z), target)[0]

        baseline = black_box(z0)
        fit = minimize(black_box, z0, bounds=bounds, method="Powell",
                       options={"maxfev": maxiter * max(1, nf), "maxiter": maxiter})
        if fit.fun < baseline and ctx.allowed(unpack(fit.x)):
            return result(unpack(fit.x), fit.fun, fit.success, fit.message)
        return result(x, baseline, False, "no feasible improvement")

    obs = ctx.obs
    n = obs.n
    sigma = obs.pos_sigma_mas[:, None] / 1000.
    theta_obs = obs.positions - obs.center_offset
    augmented = method == "augmented"
    if augmented:
        try:
            pos = ctx.single.evaluate_local(x).positions
        except ValueError:
            pos = theta_obs
        if limit:
            # Images move by many standard errors across the box. Without a unit
            # of that size SLSQP takes tiny steps, and ends on the way to a limit.
            try:
                E = ctx.single.augmented(x, pos)[3]
                moves = np.linalg.solve(E[:, len(x):] * np.repeat(sigma.ravel(), 2),
                                        E[:, free] * width)
                sigma = sigma * max(1., np.linalg.norm(moves, 2))
            except (ValueError, np.linalg.LinAlgError):
                pass
        z0 = np.r_[z0, ((pos - theta_obs) / sigma).ravel()]
        bounds += [(None, None)] * (2*n)
    # The weights of a configured Loss act on the residuals of a loss fit only.
    weights = (None if loss is None or loss.plain else
               np.sqrt(np.r_[np.repeat(loss.pos_weights, 2), loss.mag_weights]))
    # Cache the last residual/Jacobian pair: SLSQP requests them in separate
    # callbacks for the objective, epigraph inequalities and lens equations.
    cached = None
    nr = nf + (2*n if augmented else 0)
    best_x, best_score = x.copy(), np.inf
    failed = 0
    original_sign = None
    tracked = None if center is None else TrackedImage(ctx, x, center)
    central_cache = None

    def central(z):
        """Follow only the identified extra root. A new census is still mandatory."""
        nonlocal central_cache
        key = z[:nf].tobytes()
        if central_cache is not None and key == central_cache[0]:
            return central_cache[1]
        limit = ctx.verifier.thresholds["ignore_center_mag"]
        # A small interior margin prevents roundoff between the two engines
        # from putting every boundary proposal on the wrong side of the cut.
        gradient = np.zeros(nr + int(target == "q"))
        try:
            _, mu, dm = tracked(unpack(z), jac=autodiff)
            slack = (1. - 5e-4) * limit - abs(mu)
            if autodiff:
                gradient[:nf] = -np.sign(mu) * dm[free] * width
        except ValueError:
            slack = -1e4
        central_cache = key, (slack, gradient)
        return central_cache[1]

    def evaluate(z):
        nonlocal cached, calls, failed, best_x, best_score, original_sign
        key = z[:nr].tobytes()
        if cached is not None and cached[0] == key:
            return cached[1]
        calls += 1
        p = unpack(z)
        try:
            if augmented:
                pos = theta_obs + z[nf:nr].reshape(n, 2) * sigma
                r, eq, J, E = ctx.single.augmented(p, pos, jac=autodiff)
                if autodiff:
                    ids = np.r_[free, np.arange(len(x), len(x) + 2*n)]
                    scale = np.r_[width, np.repeat(sigma.ravel(), 2)]
                    J, E = J[:, ids] * scale, E[:, ids] * scale
            else:
                eq, E = np.empty(0), None
                if autodiff:
                    r, J, mu = ctx.single.residual_jacobian(p, return_mu=True)
                    J = J[:, free] * width
                else:
                    point = ctx.single.evaluate_local(p)
                    r, J = point.residuals, None
                    mu = point.mu
                parity = np.sign(mu)
                if original_sign is None:
                    original_sign = parity
                if np.any(parity != original_sign):
                    raise ValueError("image parity changed")
            if weights is not None:
                r = r * weights
                J = None if J is None else J * weights[:, None]
            if not all(np.isfinite(v).all() for v in (r, eq, J, E) if v is not None):
                raise ValueError("nonfinite residual or derivative")
            f = np.max(squared_errors(r)) ** .5 if target == "q" else r @ r
            if limit:
                # Optimize one coordinate directly under all 2N observational
                # inequalities. A feasible endpoint is only a witness, not a
                # statement about connectedness or the global extremum.
                f = (direction * z[index] if np.max(squared_errors(r)) <= q_max**2 + 1e-9
                     else np.inf)
            # A temporary iterate can be better than the final one. Never retain
            # an augmented trial unless the lens equations are actually satisfied.
            if (f < best_score and (not augmented or np.abs(eq).max() <= 1e-6)
                    and (arc is None or abs(tangent @ z[:nf] - offset) < 1e-8)
                    and ctx.allowed(p) and (center is None or central(z)[0] >= -1e-9)):
                best_x, best_score = p.copy(), float(f)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            failed += 1
            r, J = np.full(3*n, 1e8), np.zeros((3*n, nr))
            eq, E = np.full(2*n, 1e8), np.zeros((2*n, nr))
        cached = (key, (r, J, eq, E))
        return cached[1]

    r0 = evaluate(z0)[0]
    if failed:
        return result(x, np.inf, False, "unresolved or singular initial image")
    if method == "trf":
        fit = least_squares(lambda z: evaluate(z)[0], z0,
                            jac=(lambda z: evaluate(z)[1]) if autodiff else "2-point",
                            bounds=(np.where(turning, -np.inf, 0.), np.where(turning, np.inf, 1.)),
                            method="trf", max_nfev=maxiter, x_scale="jac")
    else:
        conditions = []
        # Scale the objective to O(1) at the initial guess. The epigraph
        # variable is proportional to q². No derivative of a norm at zero.
        scale = max(1., float(squared_errors(r0).max()))
        if limit:
            unit = np.zeros(nr)
            unit[index] = direction
            cap = (q_max * (1 - 1e-7)) ** 2

            def objective(z):
                return direction * z[index]

            def gradient(z):
                return unit

            def slack(z):
                return 1. - squared_errors(evaluate(z)[0]) / cap

            def slack_jac(z):
                r, J = evaluate(z)[:2]
                return -_error_jacobian(r, J) / cap

            conditions.append({"type": "ineq", "fun": slack,
                               "jac": slack_jac if autodiff else None})
        elif target == "q":
            z0 = np.r_[z0, squared_errors(r0).max() / scale]
            bounds.append((0., None))

            def objective(z):
                return z[-1]

            def gradient(z):
                return np.r_[np.zeros(nr), 1.]

            def epigraph(z):
                return z[-1] - squared_errors(evaluate(z)[0]) / scale

            def epigraph_derivative(z):
                r, J, _, _ = evaluate(z)
                return np.column_stack((-_error_jacobian(r, J) / scale, np.ones(2*n)))

            conditions.append({"type": "ineq", "fun": epigraph,
                               "jac": epigraph_derivative if autodiff else None})
        else:
            def objective(z):
                r = evaluate(z)[0]
                return (r @ r) / scale

            def gradient(z):
                r, J = evaluate(z)[:2]
                return (2. / scale) * (r @ J)

        if augmented:
            def eq_jac(z):
                E = evaluate(z)[3]
                return np.column_stack((E, np.zeros(2*n))) if target == "q" else E

            conditions.append({"type": "eq", "fun": lambda z: evaluate(z)[2],
                               "jac": eq_jac if autodiff else None})
        if ctx.constraints:
            # Physical user functions operate on decoded scalars. Differencing
            # just the constraint avoids repeated lens solves.
            units, margins = solver_margins(ctx.slack, x, ctx.bounds, free)

            def constraint_jac(z):
                rows = np.zeros((len(units), len(z)))
                rows[:, :nf] = (box_jacobian(ctx.slack, unpack(z), ctx.bounds, free)
                                / units[:, None])
                return rows

            conditions.append({"type": "ineq", "jac": constraint_jac,
                               "fun": lambda z: ctx.slack(unpack(z)) / units - margins})
        if center is not None:
            conditions.append({"type": "ineq", "fun": lambda z: central(z)[0],
                               "jac": (lambda z: central(z)[1]) if autodiff else None})
        if arc is not None:
            normal = np.r_[tangent, np.zeros(len(z0) - nf)]
            conditions.append({"type": "eq", "fun": lambda z: normal @ z - offset,
                               "jac": lambda z: normal})
        fit = minimize(objective, z0, method="SLSQP", jac=gradient if autodiff else None,
                       bounds=bounds, constraints=conditions,
                       options={"ftol": 1e-11, "maxiter": maxiter})
    evaluate(fit.x)
    message = str(fit.message) + (f" ({failed} unresolved trials)" if failed else "")
    if not limit:
        return result(best_x, best_score, fit.success and np.isfinite(best_score), message)
    i = free[index]
    dim = ctx.problem.dims[i]
    score = dim.to_value(best_x[i]) if np.isfinite(best_score) else np.inf
    out = result(best_x, score, fit.success and np.isfinite(score), message)
    if repair_steps and direction * fit.x[index] < best_score:
        # In a thin feasible region SLSQP can stop just outside a constraint.
        # Preserve the current bound, pin the more ambitious terminal value
        # and solve for the other parameters. Count the extra work separately.
        terminal = unpack(fit.x)
        if not np.isfinite(terminal).all():
            return out
        if tracked is not None:
            try:
                pos, mu, _ = tracked(terminal, jac=False)
            except ValueError:
                return out
            center = (*pos, mu)
        correction = refine_local(ctx, terminal, target="q", method=method,
                                  fixed={**fixed, i: terminal[i]}, maxiter=repair_steps,
                                  center=center, autodiff=autodiff)
        out.evaluations += correction.evaluations
        out.seconds += correction.seconds
        if correction.score <= q_max and ctx.allowed(correction.x):
            out.x = correction.x
            out.score = dim.to_value(out.x[i])
            out.message += "; feasible correction at the terminal coordinate"
    return out


def polish(cfg, x, *, backend="cpu", constraints=(), verify_options=None,
           verify=True, **kwargs):
    """Refine a seed and optionally run a full census on the proposed result.

    target='loss' lowers the Loss configured in the .dat, within any limits that
    its block sets on the parameters. score is the local proposal score. For
    target='lower' or 'upper', provide
    axis='name' and q_max. Then score is the proposed physical coordinate
    under the local q constraints. Inspect verification.valid and verification.q
    before using a limit. A local endpoint cannot establish global exclusion.
    """
    ctx = SearchContext(build_problem(cfg), backend, constraints, verify_options,
                        use_loss=kwargs.get("target", "loss") == "loss")
    fit = refine_local(ctx, x, **kwargs)
    if verify:
        fit.verification = ctx.verify(fit.x)
    return fit
