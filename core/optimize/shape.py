"""Verified joint models and feasibility scans in one or two physical coordinates.

The fast score orders proposals only. Each reported q, including that of each
profile endpoint, belongs to a complete independently re-solved lens. Ranges
summarise the sampled support and do not imply connectedness or exclusion.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path

import numpy as np

from .checkpoint import Checkpointer, config_fingerprint
from .research import (ParameterRange, SearchContext, TrackedImage, active_bounds,
                       build_problem, constraint_signature, search_metadata, seed_vector)


def _json(value):
    if isinstance(value, dict):
        return {k: _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass
class ShapeResult:
    """A finite search. Witness IDs index models, including full verification."""
    status: str
    q_max: float
    best: dict | None
    intervals: dict
    branches: list
    points: list
    models: list
    intersection: dict | None
    metadata: dict
    auto_plan: object = None

    def to_dict(self):
        return _json(asdict(self))

    def save(self, path):
        """Save a portable report. A .npz suffix writes a compressed numeric archive."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        if path.suffix.lower() == ".npz":
            from .shape_io import write_archive
            with tmp.open("wb") as f:
                write_archive(self, f)
        else:
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, ensure_ascii=False, allow_nan=False)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        """Read a saved .npz or legacy .json without importing a lens engine."""
        from .shape_io import load_shape
        return load_shape(path)

    @property
    def labels(self):
        """Names in column order, including a single entry for each shared axis."""
        return tuple(self.metadata["labels"])

    def indices(self, *, domain="base", q_max=None, parity=None, where=None):
        """IDs of unique verified models passing joint physical-value filters.

        'where' maps labels to inclusive (lower, upper) bounds. Use None
        for an open end. IDs index .models and can be passed to export_witness.
        """
        from .shape_io import select_indices
        return select_indices(self, domain, q_max, parity, where)

    def samples(self, labels=None, *, space="physical", **filters):
        """N x D matrix, one joint solution per row. Use space='search' for seeds."""
        from .shape_io import sample_matrix
        return sample_matrix(self, self.indices(**filters), labels, space)

    def best_for(self, metric="q", **filters):
        """Return the full feasible model minimizing q or Loss in a selected region."""
        if metric not in {"q", "loss"}:
            raise ValueError("metric must be 'q' or 'loss'")
        def score(row):
            return row["q"] if metric == "q" else row["verification"]["loss"]

        candidates = (self.models[j] for j in self.indices(**filters))
        return min((row for row in candidates if score(row) is not None and np.isfinite(score(row))),
                   key=score, default=None)

    def corner(self, path=None, *, labels=None, **filters):
        """Project the same complete models into each panel. Use .html for linked views."""
        from .shape_corner import plot_corner
        return plot_corner(self, path, labels=labels, **filters)

    def plot(self, path=None):
        """Plot verified nodes only. A blank part of the plane is untested."""
        from .shape_plot import plot_profiles
        return plot_profiles(self, path)

    def export_witness(self, cfg, index, path):
        """Export one verified point as a pinned .dat using its original config.

        Python constraints and verification settings stay in the JSON report.
        The .dat reproduces the model for independent image finding.
        """
        from copy import deepcopy
        from types import SimpleNamespace
        from ..report import write_glade_output

        model = self.models[index]
        if not model["valid"] or not model["q"] <= self.q_max:
            raise ValueError("cannot export a witness that did not pass verification and q_max")
        problem = build_problem(deepcopy(cfg))
        if config_fingerprint(problem, "", None, "SHAPE") != self.metadata["config"]:
            raise ValueError("witness configuration mismatch")
        audit = model["verification"]
        for name in ("center_image_ignore", "ignore_center_mag", "ignore_global_mag"):
            if name in audit["thresholds"]:
                problem.cfg.algorithm[name] = audit["thresholds"][name]
        problem.cfg.grid.update(audit["grid"])
        result = SimpleNamespace(problem=problem, x=model["x"], algorithm="SHAPE",
                                 backend=self.metadata["backend"], loss=audit["loss"])
        path = Path(path)
        note = f"Shape witness {index}, q={model['q']!r}, profile {self.metadata['fingerprint']}"
        return write_glade_output(result, str(path.parent), path.name, note)


def _coordinates(dim, values):
    values = np.atleast_1d(np.asarray(values, float))
    if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or (dim.log and np.any(values <= 0))):
        raise ValueError(f"invalid physical grid for {dim.label}")
    grid = np.log10(values) if dim.log else values
    if np.any(grid < dim.lo - 1e-12) or np.any(grid > dim.hi + 1e-12):
        raise ValueError(f"profile outside configured bounds for {dim.label}")
    return np.unique(np.clip(grid, dim.lo, dim.hi))


def _profiles(problem, profiles, steps):
    labels = [d.label for d in problem.dims]
    if profiles is None:
        profiles = labels
    if isinstance(profiles, str):
        profiles = [profiles]
    out = {}
    for key in profiles:
        names = (key,) if isinstance(key, str) else tuple(key)
        if len(names) not in (1, 2) or len(set(names)) != len(names):
            raise ValueError(f"expected one or two different profile labels: {names!r}")
        if any(n not in labels for n in names):
            raise ValueError(f"unknown or fixed profile label in {names!r}")
        axes = tuple(labels.index(n) for n in names)
        values = profiles[key] if isinstance(profiles, Mapping) else None
        if len(axes) == 1:
            values = (values,)
        if values is None:
            values = (None, None)
        if len(values) != len(axes):
            raise ValueError("provide one physical grid per profile axis")
        out[axes] = []
        for i, v in zip(axes, values):
            dim = problem.dims[i]
            grid = (np.linspace(dim.lo, dim.hi, steps + 1) if v is None
                    else _coordinates(dim, v))
            out[axes].append(grid)
    return out


def _predict(ctx, x, pins, width):
    """Predict a compensating displacement in units of prior-box widths."""
    y = x.copy()
    locked = list(pins)
    free = [i for i in range(len(x)) if i not in pins]
    y[locked] = list(pins.values())
    if free and locked and ctx.local is not None:
        try:
            J = ctx.jacobian(x)
            if np.isfinite(J).all():
                rhs = J[:, locked] @ (x[locked] - y[locked])
                step = np.linalg.lstsq(J[:, free] * width[free], rhs, rcond=1e-8)[0]
                y[free] += np.clip(step, -.25, .25) * width[free]
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            pass  # keep the previous feasible model in the free coordinates
    return np.clip(y, *ctx.bounds.T)


def _geometry(ctx, x, width):
    """Local linear constraints. The nullity says nothing about global support."""
    try:
        J = ctx.jacobian(x) * width
        if np.isfinite(J).all():
            _, s, vt = np.linalg.svd(J, full_matrices=True)
            rank = int(np.sum(s > s[0] * max(J.shape) * np.finfo(float).eps))
            return dict(rank=rank, nullity=len(x) - rank, singular_values=s.tolist(),
                        weak_direction=vt[-1].tolist())
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        pass
    return None


def _arclength(ctx, anchor, pins, width, steps, maxiter):
    """Try a free pseudo-arclength correction before restoring a difficult pin.

    The hyperplane normal follows the secant in box coordinates. Intermediate
    points are proposals only and never enter a profile at the wrong pin.
    """
    lo, hi = _search_box(ctx)
    x = anchor.copy()
    delta = (_predict(ctx, x, pins, width) - x) / width
    for _ in range(steps):
        length = np.linalg.norm(delta)
        if length < 1.e-10:
            break
        direction = delta / length
        step = min(.02, length * .5)
        origin = (x - ctx.bounds[:, 0]) / width
        offset = float(direction @ origin + step)
        start = np.clip(x + width * (step * direction), lo, hi)
        next_x = ctx.refine(start, target="q", maxiter=maxiter,
                            arc=(direction, offset))
        secant = (next_x - x) / width
        if abs(float(direction @ secant) - step) > 1e-7:
            break
        x, delta = next_x, secant
    return np.clip(_predict(ctx, x, pins, width), lo, hi)


def _distinct(records, width, k):
    """Preserve parity families before dropping nearby redundant restarts."""
    ordered = sorted(records, key=lambda r: r["q"])
    by_parity = {}
    for r in ordered:
        by_parity.setdefault(r["parity"], r)
    keep = list(by_parity.values())
    for r in ordered:
        if len(keep) >= k:
            break
        if all(np.max(np.abs(np.subtract(r["x"], s["x"])) / width) > .1 for s in keep):
            keep.append(r)
    return keep


def _search_box(ctx):
    """Draw in the intersection of explicit axis ranges and the original box."""
    lo, hi = ctx.bounds.T.copy()
    for condition in ctx.constraints:
        if not isinstance(condition, ParameterRange):
            continue
        for i, d in enumerate(ctx.problem.dims):
            if d.label == condition.name:
                left, right = condition.lower, condition.upper
                if d.log:
                    left = math.log10(left) if left > 0 else -np.inf
                    right = math.log10(right) if right > 0 else -np.inf
                lo[i], hi[i] = max(lo[i], left), min(hi[i], right)
    return lo, hi


def _screen(ctx, rng, lo, hi, n, k, population=None, fit_source=False):
    if not n:
        return []
    # Stratify each axis independently. New draws are independent of any
    # archived model even when a continuation has already found a solution.
    U = np.stack([rng.permutation(n) for _ in lo], axis=1)
    X = lo + (hi - lo) * ((U + rng.random(U.shape)) / n)
    if population:
        m = n // 2
        parents = np.array([population[i % len(population)]["x"] for i in range(m)])
        if m:
            X[:m] = np.clip(parents + rng.normal(size=parents.shape) * .04 * (hi-lo),
                            lo, hi)
    if fit_source and hasattr(ctx.local, "evaluate_fast"):
        _, proposed = ctx.local.evaluate_fast(X, fit_source=True)
        # A source axis can itself be pinned or have an extra physical cut.
        proposed = np.clip(proposed, lo, hi)
        for i, row in enumerate(proposed):
            if np.isfinite(row).all() and ctx.allowed(row):
                X[i] = row
    score = ctx.scores(X, target="q")
    order = np.argsort(score, kind="stable")
    return list(X[order[:k]])


def _discover(ctx, rng, lo, hi, budget, k):
    """Independent BIPOP search restricted to a domain, with no inherited seeds."""
    from .cmaes import run_cmaes, CMAESConfig
    from .fine_tuning import select_diverse
    free = np.flatnonzero(hi > lo)
    if not free.size:
        return [lo.copy()]
    candidates = []

    def objective(XT):
        X = np.tile(lo, (XT.shape[1], 1))
        X[:, free] = XT.T
        if ctx.local is not None:
            f, Y = ctx.local.evaluate_fast(X)
            adjusted = np.clip(Y, lo, hi)
            if not np.array_equal(Y, adjusted):
                f, _ = ctx.local.evaluate_fast(adjusted, fit_source=False)
            X = adjusted
            scores = ctx.penalize(X, f)
        else:
            scores = ctx.scores(X, target="q")
        i = int(np.argmin(scores))
        candidates.append((float(scores[i]), X[i].copy()))
        if len(candidates) >= 128 * k:
            keep = select_diverse([c[1] for c in candidates], [c[0] for c in candidates],
                                  ctx.bounds, k * 8, .015)
            candidates[:] = [candidates[j] for j in keep]
        return scores

    params = CMAESConfig(seed=int(rng.integers(2**31)), maxevals=budget,
                         popsize=min(80, budget), workers=1, vectorized=True)
    run_cmaes(objective, list(zip(lo[free], hi[free])), params, record_population=False)
    ids = select_diverse([c[1] for c in candidates], [c[0] for c in candidates],
                         ctx.bounds, 3*k, .03)
    X = np.asarray([candidates[i][1] for i in ids]).reshape(-1, len(lo))
    if ctx.local is not None:
        X = np.vstack([X, np.clip(ctx.local.polish_batch(X, steps=5), lo, hi),
                       ctx.multistart(min(budget, 128), rng.integers(2**31), bounds=(lo, hi))])
    if not len(X):
        return []
    scores = ctx.scores(X, target="q")
    return list(X[select_diverse(X, scores.tolist(), ctx.bounds, k, .03)])


class _Search:
    """One shared cache of completed tasks. Node RNGs are independent of order."""

    def __init__(self, problem, options, checkpoint, fingerprint):
        self.problem, self.opt = problem, options
        self.width = np.diff(problem.bounds, axis=1).ravel()
        self.nodes = {}
        self.models = []
        self.count = 0
        self.incomplete = False
        self.ck = checkpoint
        if checkpoint:
            checkpoint.algorithm = "SHAPE"
            checkpoint.fingerprint = fingerprint
            checkpoint.resolve_every(problem.cfg.algorithm, 32)
            loaded = checkpoint.load()
            if loaded:
                self.nodes = loaded["state"]["nodes"]
                self.models = loaded["state"]["models"]
                self.count = sum(bool(key[1]) for key in self.nodes)

    def save(self, complete=False, force=False):
        if not self.ck or (not force and not self.ck.due(len(self.nodes))):
            return
        best = min((m for m in self.models if m["valid"]),
                   key=lambda m: m["q"], default=None)
        self.ck.save(algorithm="SHAPE", iteration=len(self.nodes),
                     n_evals=len(self.models), best_x=best["x"] if best else [],
                     best_f=best["q"] if best else np.inf,
                     complete=complete, state={"nodes": self.nodes, "models": self.models})

    def _measure(self, ctx, x, source):
        v = ctx.verify(x, grid_check=ctx.verify_options.get("grid_check", True))
        valid = bool(v.valid and np.isfinite(v.q))
        fine = v.cross_check.get("fine", {}).get("q")
        crosses = (valid and fine is not None and
                   ((v.q <= self.opt["q_max"]) != (fine <= self.opt["q_max"])))
        valid = valid and not crosses
        return dict(x=x.tolist(), fitted=self.problem.decode(x), valid=valid,
                    active_bounds=active_bounds(self.problem, x),
                    q=float(v.q) if valid else None, parity=v.parity, source=source,
                    status="unstable" if crosses else v.status, verification=v.to_dict())

    def node(self, ctx, domain, axes, coords, anchors=()):
        key = (domain, axes, coords)
        if key in self.nodes:
            return self.nodes[key]
        opts = self.opt
        names = [self.problem.dims[i].label for i in axes]
        at = [self.problem.dims[i].to_value(v) for i, v in zip(axes, coords)]
        node = dict(domain=domain, axes=names, at=at, status="unexplored", q=None,
                    witness=None, models=[], families=[])
        if axes and opts["max_nodes"] is not None and self.count >= opts["max_nodes"]:
            self.incomplete = True
            return node
        if axes:
            self.count += 1
        rng = np.random.default_rng(int.from_bytes(hashlib.blake2b(
            repr((opts["seed"], key)).encode(), digest_size=8).digest(), "big"))
        pins = dict(zip(axes, coords))
        lo, hi = _search_box(ctx)
        tried = {}
        quick = opts["mode"] in ("feasibility", "corner")

        def check(x, source):
            x = np.clip(np.asarray(x, float), lo, hi)
            if not np.isfinite(x).all():
                return False
            if x.tobytes() not in tried:
                tried[x.tobytes()] = self._measure(ctx, x, source)
            rec = tried[x.tobytes()]
            return rec["valid"] and rec["q"] <= opts["q_max"]

        def correct(x, source, anchor=None, center=None):
            # center is the central image of the model anchor.
            x = np.clip(x, lo, hi)
            if not np.isfinite(x).all():
                return False
            if source != "seed" and ctx.constraints:
                x = np.clip(ctx.project(x, pins), lo, hi)
            if len(pins) == len(x):
                return check(x, source)
            if source == "seed" and check(x, source) and quick:
                return True
            try:
                method = "auto"
                if hasattr(ctx.local, "evaluate_local"):
                    try:
                        ctx.local.evaluate_local(x)
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                        # With unresolved roots start from the observed image
                        # positions and enforce all lens equations explicitly.
                        method = "augmented"
                track = {}
                if center is not None:
                    try:
                        pos, mu, _ = TrackedImage(ctx, anchor, center)(x, jac=False)
                        track = dict(center=(*pos, mu))
                    except ValueError:
                        pass
                y = np.clip(ctx.refine(x, target="q", fixed=pins,
                                       maxiter=opts["maxiter"], method=method, **track), lo, hi)
                success = check(y, source + ":" + method)
                saved = tried.get(y.tobytes())
                if saved and saved["status"] == "extra_images" and ctx.local is not None:
                    audit = saved["verification"]
                    center = audit["center_image"]
                    if center is not None and center in audit["extra_images"]:
                        z = ctx.refine(y, target="q", fixed=pins,
                                       maxiter=opts["maxiter"], center=center)
                        success = check(z, source + ":center")
                if (not success and source != "cold" and hasattr(ctx.local, "point_branch")
                        and ctx.problem.ndim > 3 * ctx.obs.n):
                    # q descent can switch topology and reach an exquisite fit
                    # to four images of a nine-image model. Also try the sum
                    # of squares, tracking the central root of the anchor.
                    check(x, source)
                    anchor = tried[x.tobytes()]["verification"]
                    center = anchor.get("center_image")
                    if center is not None and anchor.get("valid"):
                        z = ctx.refine(x, target="loss", fixed=pins,
                                       maxiter=opts["maxiter"], center=center)
                        success = check(z, source + ":loss_center")
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                success = False
            if not success:
                success = check(x, source)
            if not success and ctx.local is not None and source != "cold":
                # A singular or switching image can defeat the local Jacobian.
                # Try a bounded derivative-free correction before giving up.
                y = ctx.refine(x, target="q", fixed=pins, method="powell",
                               maxiter=min(opts["maxiter"], 10))
                success = check(y, source + ":powell")
            return success

        if np.all(lo <= hi) and all(lo[i] <= value <= hi[i] for i, value in pins.items()):
            for i, value in pins.items():
                lo[i] = hi[i] = value
            done = False
            if opts["mode"] == "corner":
                # Keep all supplied branches, even when the first seed passes.
                for x in anchors:
                    done = check(np.asarray(x), "seed") or done
            for x in (() if done else anchors):
                y = _predict(ctx, np.asarray(x), pins, self.width)
                center = None
                if axes and hasattr(ctx.local, "point_branch"):
                    # A warm start carries information about its central
                    # image. Track it across a pin before trying a new branch.
                    center = next((m["verification"]["center_image"] for m in reversed(self.models)
                                   if m["valid"] and np.array_equal(m["x"], x)), None)
                hit = correct(y, "predict" if axes else "seed", np.asarray(x), center)
                if not hit and opts["arc_steps"] and len(axes) == 1 and ctx.local is not None:
                    via = _arclength(ctx, np.asarray(x), pins, self.width,
                                     opts["arc_steps"], opts["maxiter"])
                    if not np.array_equal(via, y):
                        hit = correct(via, "arclength")
                if hit and quick:
                    done = True
                    break
            budget = opts["global_budget"]
            if axes:
                budget = (0 if any(m["valid"] and m["q"] <= opts["q_max"]
                                   for m in tried.values()) else opts["retry_budget"])
            if not done and budget:
                for x in _discover(ctx, rng, lo, hi, budget, opts["top_k"]):
                    if correct(x, "bipop") and quick:
                        done = True
                        break
            if not done:
                cold = _screen(ctx, rng, lo, hi, opts["discovery"],
                               1 if axes else opts["top_k"], fit_source=not axes)
                if not axes and not anchors and not cold:
                    cold = [(lo + hi) / 2]
                for x in cold:
                    if correct(x, "cold") and quick:
                        done = True
                        break
            if not axes and not done:
                self._explore(ctx, rng, lo, hi, tried, check, correct, node)

        valid = [m for m in tried.values() if m["valid"]]
        retained = _distinct(valid, self.width, opts["top_k"])
        if not retained and tried:
            retained = [next((m for m in tried.values()
                              if m["status"] in ("unstable", "unverified")),
                             next(iter(tried.values())))]
        node["attempts"] = len(tried)
        for m in retained:
            if not axes and m["valid"]:
                m["geometry"] = _geometry(ctx, np.array(m["x"]), self.width)
            node["models"].append(len(self.models))
            self.models.append(m)
        # Keep every distinct feasible trial, including accepted walk steps.
        # Only the small representative set above seeds continuation, so adding
        # samples for later projections cannot change the optimizer trajectory.
        chosen = {id(m) for m in retained}
        for m in valid:
            if id(m) not in chosen and m["q"] <= opts["q_max"]:
                node.setdefault("samples", []).append(len(self.models))
                self.models.append(m)
        if valid:
            node["q"] = retained[0]["q"]
            node["witness"] = node["models"][0]
            node["families"] = list(dict.fromkeys(m["parity"] for m in retained
                                                  if m["q"] <= opts["q_max"]))
        node["status"] = ("verified" if node["families"] else
                          "unstable" if any(m["status"] in ("unstable", "unverified")
                                            for m in tried.values()) else "not_found")
        self.nodes[key] = node
        self.save()
        return node

    def _explore(self, ctx, rng, lo, hi, tried, check, correct, node):
        """Thresholded proposals and a symmetric walk with frozen local axes."""
        opts = self.opt
        cutoff = np.inf
        for _ in range(opts["particle_rounds"]):
            pool = [m for m in tried.values() if m["valid"]]
            if pool:
                cutoff = max(opts["q_max"], min(cutoff, np.median([m["q"] for m in pool])))
                node.setdefault("thresholds", []).append(float(cutoff))
            elite = _distinct([m for m in pool if m["q"] <= cutoff],
                              self.width, opts["top_k"])
            for x in _screen(ctx, rng, lo, hi, opts["discovery"], opts["top_k"], elite):
                if correct(x, "particle") and opts["mode"] == "feasibility":
                    return
        if opts["walk_steps"]:
            valid = [m for m in tried.values() if m["valid"] and m["q"] <= opts["q_max"]]
            for start in _distinct(valid, self.width, opts["top_k"]):
                x = np.array(start["x"])
                basis = np.eye(len(x))
                step = np.full(len(x), .01)
                # Fix the proposal covariance for the whole walk. Shrink the
                # stiff directions while allowing real motion along thin sheets.
                if ctx.local is not None:
                    try:
                        _, singular, basis = np.linalg.svd(ctx.jacobian(x) * self.width,
                                                          full_matrices=True)
                        step[:len(singular)] = np.minimum(.01, .25 / np.maximum(1., singular))
                    except (ValueError, np.linalg.LinAlgError):
                        pass
                chain = []
                for _ in range(opts["walk_steps"]):
                    y = x + self.width * ((step * rng.normal(size=len(x))) @ basis)
                    if np.all(y >= lo) and np.all(y <= hi) and check(y, "flat_walk"):
                        x = y
                    chain.append(x.tolist())
                node.setdefault("walks", []).append(chain)

    def trace(self, ctx, domain, axes, grids, initial):
        """Scan towards both sides, restarting independently even after a gap."""
        table = {}
        dims = list(axes)
        width = self.width[dims]
        roots = [self.models[j] for j in initial["models"]]
        if not roots:
            roots = [dict(x=ctx.bounds.mean(axis=1), parity=None)]

        def distance(point, m):
            return np.linalg.norm((np.asarray(m["x"])[dims] - point) / width)

        def at(key):
            if key in table:
                return table[key]
            # Carry one warm start per parity and complement with independent
            # restarts. A failed point never invalidates the remaining grid.
            prior = [self.models[j] for n in table.values() for j in n["models"]
                     if self.models[j]["valid"]]
            sources = sorted(roots + prior, key=lambda m: distance(key, m))
            nearby = {}
            for m in sources:
                nearby.setdefault(m["parity"], m["x"])
            starts = list(nearby.values())
            for m in roots:
                if len(starts) >= self.opt["top_k"]:
                    break
                if not any(np.array_equal(m["x"], x) for x in starts):
                    starts.append(m["x"])
            table[key] = self.node(ctx, domain, axes, key, starts)
            return table[key]

        def needs_refine(rows):
            if any(n["status"] == "unexplored" for n in rows):
                return False
            states = {(n["status"], tuple(sorted(n["families"]))) for n in rows}
            if len(states) > 1:
                return True
            q = [n["q"] for n in rows if n["q"] is not None]
            # For two-dimensional grids also probe near misses or a steep
            # gradient. Only the cells selected here consume additional solves.
            return (len(axes) == 2 and q and
                    (min(q) <= 1.15*self.opt["q_max"] and
                     (max(q) > self.opt["q_max"] or np.ptp(q) > .5*self.opt["q_max"])))

        coarse = [tuple(map(float, key)) for key in product(*grids)]
        for key in sorted(coarse, key=lambda k: min(distance(k, m) for m in roots)):
            at(key)
        if len(axes) == 1:
            for _ in range(self.opt["bisect"]):
                keys = sorted(table)
                for a, b in zip(keys, keys[1:]):
                    if needs_refine([table[a], table[b]]):
                        at(((a[0] + b[0]) / 2,))
        else:
            cells = list(product(*(zip(g, g[1:]) for g in grids)))
            for _ in range(self.opt["refine_2d"]):
                finer = []
                for (a, b), (c, d) in cells:
                    corners = list(product((a, b), (c, d)))
                    if not needs_refine([at(k) for k in corners]):
                        continue
                    x, y = float((a+b)/2), float((c+d)/2)
                    for k in ((x, y), (a, y), (b, y), (x, c), (x, d)):
                        at(k)
                    finer.extend(product(((a, x), (x, b)), ((c, y), (y, d))))
                cells = finer
        return [table[k] for k in sorted(table)]

    def ranges(self, axis, rows):
        """Split on every failed, unstable or unvisited pin, including holes."""
        result = []
        dim = self.problem.dims[axis]
        endpoints = (dim.to_value(dim.lo), dim.to_value(dim.hi))
        for parity in sorted({p for row in rows for p in row["families"]}):
            current = None
            for row in rows:
                if parity not in row["families"]:
                    current = None
                    continue
                witness = next(j for j in row["models"] if self.models[j]["parity"] == parity)
                x = row["at"][0]
                if current is None:
                    current = dict(parity=parity, lower=x, lower_witness=witness,
                                   lower_status="input_boundary" if x == endpoints[0] else "verified")
                    result.append(current)
                current.update(upper=x, upper_witness=witness,
                               upper_status="input_boundary" if x == endpoints[1] else "verified")
        return sorted(result, key=lambda v: v["lower"])

    def _joint(self, ctx, name, points):
        """Check a bounded number of joint trials, reusing completed batches on resume."""
        from .shape_sampling import joint_proposals
        budget = self.opt.get("joint_samples", 0)
        lo, hi = _search_box(ctx)
        for offset in range(0, budget, 32):
            # A completed batch can be replayed without making fresh proposals.
            batch = min(32, budget - offset)
            prefix = (name, (), ("joint", offset))
            if prefix in self.nodes and "batch" in self.nodes[prefix]:
                points.extend(self.nodes[(name, (), ("joint", i))]
                              for i in range(offset, offset + self.nodes[prefix]["batch"]))
                continue
            pool = [self.models[j] for n in points for j in n["models"] + n.get("samples", [])
                    if self.models[j]["valid"] and self.models[j]["q"] <= self.opt["q_max"]]
            if not pool:
                return
            rng = np.random.default_rng([self.opt["seed"], offset, int(name == "intersection")])
            # Pick representatives from across the accumulated history.
            if len(pool) > 24:
                pool = [pool[j] for j in rng.choice(len(pool), 24, replace=False)]
            trials = joint_proposals(ctx, pool, lo, hi, self.opt["q_max"], batch, rng)
            for i, x in enumerate(trials, offset):
                key = (name, (), ("joint", i))
                if key not in self.nodes:
                    m = self._measure(ctx, x, "joint")
                    hit = m["valid"] and m["q"] <= self.opt["q_max"]
                    j = len(self.models) if hit else None
                    if hit:
                        self.models.append(m)
                    self.nodes[key] = dict(domain=name, axes=[], at=[], kind="joint",
                                           attempts=1, status="verified" if hit else "not_found",
                                           q=m["q"], witness=j, models=[j] if hit else [],
                                           families=[m["parity"]] if hit else [])
                    self.save()
                points.append(self.nodes[key])
            if len(trials):
                self.nodes[prefix]["batch"] = len(trials)

    def domain(self, ctx, name, profiles, seeds, automatic):
        initial = self.node(ctx, name, (), (), seeds)
        interval, points = {}, [initial]
        for axes, grids in profiles.items():
            if len(axes) == 1 and axes in automatic:
                # Include verified off-grid seeds so even a thin island has a
                # bracket. Explicit user grids retain precisely the stated pins.
                extra = [self.models[j]["x"][axes[0]] for j in initial["models"]
                         if self.models[j]["valid"] and self.models[j]["q"] <= self.opt["q_max"]]
                grids = [np.unique(np.r_[grids[0], extra])]
            rows = self.trace(ctx, name, axes, grids, initial)
            if len(axes) == 1:
                interval[self.problem.dims[axes[0]].label] = self.ranges(axes[0], rows)
            points.extend(rows)
        if self.opt.get("joint_samples"):
            self._joint(ctx, name, points)
        best = min((self.models[n["witness"]] for n in points if n["witness"] is not None),
                   key=lambda m: m["q"], default=None)
        branches = {}
        for n in points:
            for j in n["models"] + n.get("samples", []):
                m = self.models[j]
                if m["valid"] and m["q"] <= self.opt["q_max"]:
                    branches.setdefault(m["parity"], []).append(j)
        status = ("verified" if branches else
                  "unstable" if any(n["status"] == "unstable" for n in points)
                  else "not_found")
        return dict(status=status, best=best, intervals=interval,
                    branches=[dict(parity=p, witnesses=ids) for p, ids in branches.items()]), points


def scan_shape(cfg, *, backend="cpu", q_max=3., profiles=None, seeds=(),
               constraints=(), physical_constraints=(), verify_options=None,
               mode="profile", discovery=64, top_k=4, steps=8, bisect=4,
               refine_2d=1, maxiter=50, max_nodes=None, seed=42,
               particle_rounds=0, walk_steps=0, global_budget=0, arc_steps=0, retry_budget=0,
               checkpoint=None, output=None, macro_starts=0, joint_samples=None):
    """Find complete models with q <= q_max and profile selected parameters.

    Pass profile names, e.g. ["anfw1.c", ("nfw1.mass", "nfw1.c")], or
    physical grids, e.g. {"anfw1.c": [40, 50, 80]}. Set bisect=0 or
    refine_2d=0 for a strictly fixed grid. Automatic grids divide the search
    box (log10 for masses) into steps equal segments. Seeds are search vectors,
    physical-value mappings or OptResults. discovery=0 disables stratified
    restarts. global_budget adds an independent BIPOP search in each domain.
    retry_budget gives each missed profile pin its own restricted BIPOP run.

    constraints apply throughout. Additional physical_constraints are searched
    jointly *first*, with a separate result in .intersection. In feasibility
    mode the first verified hit suffices and profiles default to none. Profile
    mode continues searching for lower q within budget and scans all axes by
    default. An unsuccessful search is never an exclusion proof.

    max_nodes caps profile nodes across both domains and may grow on resume.
    mode="corner" searches directly for a cloud of joint models. joint_samples
    caps additional full checks per domain (default 64 in corner mode, else 0).
    Only verified hits enter the sample matrix. Each new point retains every
    parameter, without requiring a separate optimizer run for each panel.
    output writes a compressed .npz or JSON. A checkpoint is a trusted local
    Checkpointer or filename.
    """
    if mode not in ("profile", "feasibility", "corner"):
        raise ValueError("mode must be profile, feasibility or corner")
    if joint_samples is None:
        joint_samples = 64 if mode == "corner" else 0
    if not isinstance(joint_samples, (int, np.integer)) or joint_samples < 0:
        raise ValueError("joint_samples must be a nonnegative integer")
    if mode == "corner" and profiles:
        raise ValueError("corner mode projects joint models. Use profile mode for fixed axes.")
    if not np.isfinite(q_max) or q_max <= 0:
        raise ValueError("q_max must be positive and finite")
    if (min(steps, maxiter, top_k) < 1 or
            min(discovery, bisect, refine_2d, particle_rounds, walk_steps, arc_steps, macro_starts) < 0 or
            (max_nodes is not None and max_nodes < 0)):
        raise ValueError("invalid shape search budget")
    for budget in (global_budget, retry_budget):
        if budget and budget < 4:
            raise ValueError("global_budget and retry_budget must be zero or at least four candidates")
    problem = build_problem(cfg)
    if not problem.ndim or any(d.hi <= d.lo for d in problem.dims):
        raise ValueError("shape requires non-empty, positive-width search dimensions")
    opts = dict(mode=mode, q_max=q_max, discovery=discovery, top_k=top_k,
                maxiter=maxiter, seed=seed, bisect=bisect, refine_2d=refine_2d,
                particle_rounds=particle_rounds, walk_steps=walk_steps, global_budget=global_budget,
                arc_steps=arc_steps, retry_budget=retry_budget)
    if joint_samples:
        opts["joint_samples"] = int(joint_samples)
    if mode in ("feasibility", "corner") and profiles is None:
        profiles = []
    grids = _profiles(problem, profiles, steps)
    automatic = set(grids) if not isinstance(profiles, Mapping) else set()
    starts = [seed_vector(problem, v) for v in seeds]
    constraints, physical = tuple(constraints), tuple(physical_constraints)
    ctx = SearchContext(problem, backend, constraints, verify_options)
    if macro_starts and not starts and ctx.local is not None:
        from .substructure import macro_starts as propose_starts
        starts = propose_starts(ctx, macro_starts, seed)
        opts["macro_starts"] = macro_starts
    details = dict(version=2, options=opts, automatic=sorted(automatic),
                   config=config_fingerprint(problem, "", None, "SHAPE"),
                   backend=backend if isinstance(backend, str) else getattr(backend, "name", "custom"),
                   grid=[(axes, [g.tolist() for g in grid]) for axes, grid in grids.items()],
                   seeds=[x.tolist() for x in starts], verification=ctx.verify_options,
                   constraints=constraint_signature(constraints),
                   physical_constraints=constraint_signature(physical))
    fp = config_fingerprint(problem, backend, getattr(ctx, "loss_cfg", None), "SHAPE")
    fingerprint = hashlib.sha256((fp + repr(details)).encode()).hexdigest()
    if isinstance(checkpoint, (str, os.PathLike)):
        checkpoint = Checkpointer(path=os.fspath(checkpoint))
    job = _Search(problem, dict(opts, max_nodes=max_nodes), checkpoint, fingerprint)
    intersection, points = None, []
    if physical:
        joint = SearchContext(problem, backend, constraints + physical, verify_options)
        intersection, points = job.domain(joint, "intersection", grids, starts, automatic)
        # The restricted solution is always a legitimate warm start for the
        # encompassing domain. Reverify it there, keeping its origin explicit.
        if intersection["best"] is not None:
            starts = starts + [np.array(intersection["best"]["x"])]
    base, rows = job.domain(ctx, "base", grids, starts, automatic)
    job.save(complete=not job.incomplete, force=True)
    details.update(fingerprint=fingerprint, complete=not job.incomplete, input=search_metadata(problem),
                   profile_nodes=job.count, labels=[d.label for d in problem.dims],
                   bounds=problem.bounds, log10=[d.log for d in problem.dims])
    if joint_samples:
        details["joint_checks"] = sum(n.get("kind") == "joint" for n in points+rows)
    result = ShapeResult(**base, q_max=q_max, intersection=intersection,
                         points=points+rows, models=job.models, metadata=details)
    if output is not None:
        result.save(output)
    return result
