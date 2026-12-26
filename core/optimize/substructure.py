"""Perturber response maps and beam proposals on the original search box.

Maps are local, approximate diagnostics, never an image census. For each
perturber, scan its allowed position rectangle, add log-spaced rings around
observed images, and refine promising cells. Preserve original parameter
labels, including any slots shared across deflectors.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ..format import schema
from ..format.values import Bounds, Fixed, SharedBounds
from .cmaes import CMAESConfig, run_cmaes
from .fine_tuning import component_role, select_diverse
from .objective import INVALID_LOSS
from .research import UNSOLVED, SearchContext, _aliases, build_problem, seed_vector


@dataclass
class ResponseMap:
    component: str
    labels: tuple
    anchor: np.ndarray
    positions: np.ndarray
    scores: np.ndarray
    candidates: np.ndarray
    grid_size: int
    grid_count: int
    baseline: float
    position_scores: np.ndarray
    flux_scores: np.ndarray
    determinants: np.ndarray

    def save(self, path):
        """Store physical x,y, projected scores and complete search vectors."""
        np.savez_compressed(path, component=self.component, labels=self.labels,
                            anchor=self.anchor, positions=self.positions, scores=self.scores,
                            candidates=self.candidates, grid_size=self.grid_size,
                            grid_count=self.grid_count, baseline=self.baseline,
                            position_scores=self.position_scores, flux_scores=self.flux_scores,
                            determinants=self.determinants)

    def plot(self, path=None):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        points = ax.scatter(*self.positions.T, c=self.baseline - self.scores,
                            cmap="coolwarm", s=14)
        fig.colorbar(points, ax=ax, label="Decrease in back-projection score")
        ax.set(xlabel="x (arcsec)", ylabel="y (arcsec)", title=self.component,
               aspect="equal")
        if path is not None:
            fig.savefig(path, bbox_inches="tight")
        return fig


def _groups(problem):
    """Component -> free slot dictionary. Fixed slots are never reopened."""
    dims = {d.target: i for i, d in enumerate(problem.dims)}
    groups = {}
    for comp in problem.cfg.components:
        if component_role(comp) != "substructure":
            continue
        slots = {}
        for j, (v, param) in enumerate(zip(comp.params, schema.model(comp.type).params)):
            if isinstance(v, Bounds):
                key = ("var", v.name) if isinstance(v, SharedBounds) else (
                    "comp_param", comp.index, j)
                slots[param.name] = dims[key]
        if slots:
            groups[comp.name] = slots
    return groups


def _positions(ctx, anchor, component, slots, size):
    c = next(c for c in ctx.problem.cfg.components if c.name == component)
    names = [p.name for p in schema.model(c.type).params]
    if not {"x", "y"} <= set(names):
        raise ValueError(f"{component} has no physical position")
    axes, factors = [], []
    for name in ("x", "y"):
        j = names.index(name)
        v = c.params[j]
        if name in slots:
            i = slots[name]
            f = c.unit_scales[j] if isinstance(v, SharedBounds) and c.unit_scales else 1.
            axis = np.linspace(*ctx.bounds[i], size) * f
        else:
            f, axis = 1., np.array([v.value])
        factors.append(f)
        axes.append(axis)
    if slots.get("x") == slots.get("y") and "x" in slots:
        raise ValueError("a position scan needs independent x and y coordinates")
    coords = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    count = len(coords)
    low = np.array([v.min() for v in axes])
    high = np.array([v.max() for v in axes])
    step = (high - low) / (size - 1)
    if np.all(step > 0):
        angles = np.arange(16) * (np.pi / 8.)
        unit = np.column_stack((np.cos(angles), np.sin(angles)))
        radii = step.min() * np.geomspace(1.e-4, 2., 10)
        rings = (radii[:, None, None] * unit).reshape(-1, 2)
        obs = ctx.obs.positions - ctx.obs.center_offset
        near = (obs[:, None] + rings).reshape(-1, 2)
        keep = ((near >= low) & (near <= high)).all(1)
        coords = np.vstack((coords, near[keep]))
    return coords, count, low, high, step, np.asarray(factors)


def _response(ctx, anchor, component, slots, size, rng, samples):
    if ctx.local is None:
        raise ValueError("response maps require a supported differentiable point-source model")
    if size < 2 or samples < 1:
        raise ValueError("grid_size >= 2 and samples >= 1 are required")
    xy, count, low, high, step, factors = _positions(ctx, anchor, component, slots, size)
    labels = tuple(d.label for d in ctx.problem.dims)
    # The same parameter trials at every location make neighbouring cells
    # comparable. The first trial always includes the input lens parameters.
    trials = np.tile(anchor, (samples, 1))
    for key, i in slots.items():
        if key not in ("x", "y") and samples > 1:
            l, h = ctx.bounds[i]
            u = (rng.permutation(samples - 1) + .5) / (samples - 1)
            trials[1:, i] = l + u * (h - l)

    def evaluate(points):
        X = np.tile(trials, (len(points), 1))
        for a, key in enumerate(("x", "y")):
            if key in slots:
                i = slots[key]
                X[:, i] = np.clip(np.repeat(points[:, a] / factors[a], samples), *ctx.bounds[i])
        score, X = ctx.local.evaluate_fast(X, inverse=True, fit_source=True)
        ctx.stats["response_proposals"] += len(X)
        score = ctx.penalize(X, score)
        ids = score.reshape(len(points), samples).argmin(1) + samples * np.arange(len(points))
        return score[ids], X[ids]

    with ctx.local.fixed_field(anchor, slots.values()):
        base, reference = ctx.local.evaluate_fast(anchor[None])
        base = ctx.penalize(reference, base)
        scores, candidates = evaluate(xy)
        if np.any(step):
            # Include large gradients as well as low-score cells.
            grid = scores[:count].reshape(size if "y" in slots else 1, -1)
            gradients = sum((np.abs(np.gradient(grid, axis=i)) for i in range(2)
                             if grid.shape[i] > 1), np.zeros_like(grid))
            promising = np.unique(np.r_[scores.argsort()[:16],
                                          np.argsort(-gradients.ravel())[:8]])
            offset = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)
                               if i or j]) * step * .33
            fine = (xy[promising, None] + offset).reshape(-1, 2)
            fine = np.unique(np.clip(fine, low, high), axis=0)
            fs, fc = evaluate(fine)
            xy, scores = np.vstack((xy, fine)), np.r_[scores, fs]
            candidates = np.vstack((candidates, fc))
        detail = ctx.local.fast_components(candidates)
    return ResponseMap(component, labels, anchor.copy(), xy, scores, candidates,
                       size, count, float(base[0]), *detail)


def scan_substructure(cfg, x, component, *, backend="cpu", grid_size=32,
                      samples=4, seed=42, constraints=()):
    """Explore one substructure. Coordinates of x follow seed_vector()."""
    ctx = SearchContext(build_problem(cfg), backend=backend, constraints=constraints)
    slots = _groups(ctx.problem).get(component)
    if not slots:
        raise ValueError(f"no free substructure called {component!r}; check the Ns role")
    return _response(ctx, seed_vector(ctx.problem, x), component, slots, grid_size,
                     np.random.default_rng(seed), samples)


def _select(ctx, X, scores, keep):
    ids = select_diverse(X, scores.tolist(), ctx.bounds, keep, .015)
    return X[ids]


def _share_weights(ctx, *evaluators):
    """Carry the Loss weights of the full model over to a macro proposer.

    The block itself may name components that the simpler model does not have.
    """
    if getattr(ctx, "loss", None) is not None:
        for e in evaluators:
            e.set_weights(ctx.loss.pos_weights, ctx.loss.mag_weights)


def _common_center(problem):
    """Simpler proposal model and a map back to the original search dimensions.

    Use intersecting *physical* x,y ranges for a concentric proposal only.
    Never tie or reopen a fixed slot in the user's optimization problem.
    """
    cfg = deepcopy(problem.cfg)
    cfg.components = [c for c in cfg.components if component_role(c) == "lens"]
    cfg.algorithm.pop("Loss", None)
    aliases = _aliases(problem)
    targets = {}
    for coord in ("x", "y"):
        slots = []
        for comp in cfg.components:
            spec = schema.model(comp.type)
            for j, (v, param) in enumerate(zip(comp.params, spec.params)):
                if not isinstance(v, Bounds):
                    continue
                if comp.type == "sers" and param.name in ("e", "pa", "re", "n"):
                    if not isinstance(v, SharedBounds):
                        comp.params[j] = Fixed((v.lo + v.hi) * .5)
                if param.name == coord:
                    i, factor = aliases[comp.name + "." + coord]
                    slots.append((comp, j, i, factor))
        if len({i for _, _, i, _ in slots}) < 2:
            continue
        lo = max(problem.dims[i].lo * f for _, _, i, f in slots)
        hi = min(problem.dims[i].hi * f for _, _, i, f in slots)
        if hi <= lo:
            continue
        key = "__macro_center_" + coord
        while key in aliases:
            key += "_"
        for comp, j, i, f in slots:
            comp.params[j] = SharedBounds(lo, hi, key)
            if comp.unit_scales:
                comp.unit_scales[j] = 1.
            targets[i] = (key, f)
    macro = build_problem(cfg)
    by_label = {d.label: i for i, d in enumerate(macro.dims)}
    mapping = []
    for i, d in enumerate(problem.dims):
        label, factor = targets.get(i, (d.label, 1.))
        if label in by_label:
            mapping.append((i, by_label[label], factor))
    return macro, mapping


def _field_starts(ctx, candidates, keep):
    """Discard obvious extra-image branches before any costly zoom grids."""
    scores = ctx.scores(candidates, "loss")
    selected = []
    for i in np.argsort(scores, kind="stable")[:24]:
        if scores[i] >= UNSOLVED:
            break
        x = candidates[i]
        if ctx.allowed(x) and ctx.verifier.coarse(x, require_all=True):
            selected.append(x)
            if len(selected) >= keep:
                break
    return selected


def macro_starts(ctx, count, seed):
    """Generate a cold start from a low-dimensional macro fit and release it.

    A direct fit of dozens of free parameters can match the local observations
    while producing a bright fifth image. First find a simple macro with the
    right image count, then add a Sobol sample of perturbers and allow every
    parameter to move. Only the normal full verifier can admit a result.
    """
    from scipy.stats import qmc
    problem = ctx.problem
    macro, mapping = _common_center(problem)
    if not macro.cfg.components or not macro.ndim or not count:
        return []
    reduced = SearchContext(macro, backend=ctx.backend, use_local=True)
    if reduced.local is None:
        return []
    _share_weights(ctx, reduced.local, reduced.single)
    origins = _field_starts(reduced, reduced.multistart(count, seed), 5)
    ctx.stats["macro_starts"] += count
    if not origins:
        return []
    X = np.tile(ctx.bounds.mean(axis=1), (len(origins), 1))
    for i, j, factor in mapping:
        X[:, i] = np.asarray(origins)[:, j] / factor
    groups = _groups(problem)
    if not groups:
        return [ctx.project(x) for x in X]
    # Keep a spread of positions, including the neighborhood of the images.
    # Put more mass trials near the high end of a many-decade log prior.
    design = qmc.Sobol(problem.ndim, seed=int(seed))
    U = design.random_base2((int(count) - 1).bit_length())[:count]
    trials = X[np.arange(count) % len(X)]
    macro_indices = {i for i, _, _ in mapping}
    for slots in groups.values():
        for name, i in slots.items():
            if i in macro_indices:
                continue
            u = U[:, i]
            if name in ("x", "y"):
                u = .2 + .6 * u
            elif name == "mass" and problem.dims[i].log:
                u = .72 + .27 * u
            elif name == "c":
                u = .45 + .55 * u
            lo, hi = ctx.bounds[i]
            trials[:, i] = lo + (hi - lo) * u
    _, trials = ctx.local.evaluate_fast(trials)
    trials = ctx.local.align_batch(trials, steps=12)
    trials = ctx.local.polish_batch(trials, steps=12)
    return _field_starts(ctx, trials, 2)


def _macros(ctx, options, rng):
    """Obtain diverse macro anchors independently of inherited joint solutions."""
    cfg = deepcopy(ctx.problem.cfg)
    cfg.components = [c for c in cfg.components if component_role(c) == "lens"]
    if not cfg.components:
        raise ValueError("a substructure search requires a macro component (Nl)")
    # This is just a proposer. A user loss may refer to a removed component.
    cfg.algorithm.pop("Loss", None)
    macro = build_problem(cfg)
    base = ctx.bounds.mean(1)
    groups = _groups(ctx.problem)
    for slots in groups.values():
        for name, i in slots.items():
            if name == "mass":
                base[i] = ctx.bounds[i, 0]
    if macro.ndim == 0:
        return [base]
    indices = {d.label: i for i, d in enumerate(ctx.problem.dims)}
    idx = [indices[d.label] for d in macro.dims]
    from .local import LocalEvaluator
    e = LocalEvaluator(macro, device=ctx.local.device)
    _share_weights(ctx, e)
    best = []

    def score(XT):
        scores, X = e.evaluate_fast(XT.T)
        for i in np.argsort(scores)[:2]:
            if np.isfinite(scores[i]):
                best.append((scores[i], X[i].copy()))
        if len(best) > options.chains * 100:
            best.sort(key=lambda pair: pair[0])
            del best[options.chains * 50:]
        return np.minimum(scores, INVALID_LOSS)

    params = CMAESConfig(maxevals=options.macro_budget, popsize=options.macro_popsize,
                         seed=int(rng.integers(2**31)),
                         workers=1, vectorized=True)
    fit = run_cmaes(score, macro.bounds, params, record_population=False)
    ctx.stats["macro_evals"] += fit.n_evals
    if options.alignment_starts:
        from scipy.stats import qmc
        n = options.alignment_starts
        design = qmc.Sobol(macro.ndim, seed=int(rng.integers(2**31)))
        X = design.random_base2((n - 1).bit_length())[:n]
        X = qmc.scale(X, *np.asarray(macro.bounds).T)
        _, X = e.evaluate_fast(X)
        X = e.align_batch(X, steps=32)
        f, X = e.evaluate_fast(X)
        best.extend((s, row) for s, row in zip(f, X) if np.isfinite(s))
        ctx.stats["macro_alignment"] += n
    if not best:
        return [base]
    X = np.stack([v for _, v in best])
    picked = select_diverse(X, [s for s, _ in best], macro.bounds, options.chains, .06)
    if not picked:
        return [base]
    Y = e.polish_batch(X[picked], steps=options.short_steps)
    anchors = np.tile(base, (len(Y), 1))
    anchors[:, idx] = Y
    return list(anchors)


def generate_combinations(ctx, inherited, options, rng):
    groups = _groups(ctx.problem)
    if not groups:
        raise ValueError("no optimizable substructures; use explicit Ns labels or hybrid")
    anchors = list(inherited[:options.chains])
    if not anchors and options.macro_budget == 0:
        raise ValueError("macro_budget=0 requires inherited model(s)")
    if len(anchors) < options.chains and options.macro_budget > 0:
        anchors += _macros(ctx, options, rng)[:options.chains - len(anchors)]
    maps, finalists = [], []
    for anchor in anchors:
        beam = np.array([anchor])
        for name, slots in groups.items():
            response = _response(ctx, anchor, name, slots, options.grid_size, rng, 4)
            maps.append(response)
            candidates = _select(ctx, response.candidates, response.scores, options.beam)
            ids = list(slots.values())
            X = np.repeat(beam, len(candidates) + 1, axis=0)
            X.reshape(len(beam), -1, X.shape[1])[:, 1:, ids] = candidates[:, ids]
            f, X = ctx.local.evaluate_fast(X)
            beam = _select(ctx, X, ctx.penalize(X, f), options.beam)
            if not len(beam):
                break
            # At each layer retain untouched parents alongside valid, jointly
            # adjusted proposals. No dimension outside the original box opens.
            X = np.vstack((beam, ctx.local.polish_batch(beam, steps=options.short_steps)))
            beam = _select(ctx, X, ctx.scores(X, "loss"), options.beam)
        finalists.extend(beam)
    if not finalists:
        return [], maps
    X = np.asarray(finalists)
    return list(_select(ctx, X, ctx.scores(X, "loss"), options.beam)), maps


def recombine(ctx, leaders, options, rng):
    """Replace one group, a whole macro environment, or the full substructure."""
    groups = _groups(ctx.problem)
    sub = sorted({i for group in groups.values() for i in group.values()})
    macro = [i for i in range(ctx.problem.ndim) if i not in sub]
    proposals = []
    for j, x in enumerate(leaders):
        donor = leaders[(j + 1) % len(leaders)]
        for name, slots in groups.items():
            response = _response(ctx, x, name, slots, options.grid_size, rng, 4)
            proposals.extend(response.candidates[np.argsort(response.scores)[:2]])
            if len(leaders) > 1:
                y = x.copy()
                y[list(slots.values())] = donor[list(slots.values())]
                proposals.append(y)
        for ids in (sub, macro):
            if ids:
                y = x.copy()
                y[ids] = (donor[ids] if len(leaders) > 1 else
                          rng.uniform(*ctx.bounds[ids].T))
                proposals.append(y)
    return np.array(proposals)
