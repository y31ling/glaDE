"""Joint feasibility proposals for corner maps. These draws carry no posterior weights."""
from __future__ import annotations

import numpy as np

from .loss import UNUSED_ERR


def _rays(ctx, models):
    """Use the same image ordering and signed branch as the recorded model."""
    groups, centers = [], []
    for m in models:
        v = m["verification"]
        rows = v.get("per_image", ())
        if len(rows) != ctx.obs.n or any(not r.get("roots") for r in rows):
            return None
        groups.append([r["roots"][0] for r in rows])
        c = v.get("center_image")
        if (c is not None and v["thresholds"].get("center_image_ignore") and
                abs(c[2]) <= v["thresholds"]["ignore_center_mag"]):
            centers.append(c)
    rays = np.asarray(groups, dtype=float)
    if len(centers) == len(groups):
        rays = np.concatenate((rays, np.asarray(centers)[:, None, :]), axis=1)
    return rays


def _ray_trials(ctx, models, ids, rng, lo, hi, rays):
    """Vary the lenses, then correct their fields at slightly perturbed image rays."""
    X = np.array([m["x"] for m in models])[ids]
    n, d = X.shape
    span = hi - lo
    # Reflect at box edges rather than piling up identical trials on a face.
    u = np.divide(X - lo, span, out=np.zeros_like(X), where=span > 0)
    step = np.exp(rng.uniform(np.log(.001), np.log(.055), (n, 1)))
    jitter = step * rng.normal(size=(n, d))
    for j, dim in enumerate(ctx.problem.dims):
        if dim.label.endswith((".x", ".y", "_x", "_y")):
            jitter[:, j] *= .45
        if dim.log:
            jitter[:, j] *= .3
    X = lo + span * (1. - np.abs((u + jitter) % 2. - 1.))
    r = rays[ids].copy()
    obs = ctx.obs
    pos = np.where(obs.pos_sigma_mas < UNUSED_ERR, obs.pos_sigma_mas, 0.)
    mag = np.where(obs.mag_errors < UNUSED_ERR, obs.mag_errors, 0.)
    r[:, :obs.n, :2] += rng.normal(size=(n, obs.n, 2)) * .00012 * pos[None, :, None]
    delta = rng.normal(size=(n, obs.n)) * .12 * mag
    cap = .4 * np.abs(r[:, :obs.n, 2])
    r[:, :obs.n, 2] += np.clip(delta, -cap, cap)
    if r.shape[1] > obs.n:
        r[:, -1, 2] *= rng.uniform(.98, 1., n)
    widths = .025 * span * rng.uniform(.6, 1.4, X.shape)
    return np.clip(ctx.local.match_rays_batch(X, r, widths), lo, hi)


def _tangent_trials(ctx, models, ids, rng, lo, hi):
    """Shrink steps across tightly measured directions, keep freedom along the rest."""
    d = len(lo)
    out = np.empty((len(ids), d))
    span = hi - lo
    for j in np.unique(ids):
        x = np.asarray(models[j]["x"])
        step = np.full(d, .04)
        basis = np.eye(d)
        if ctx.local is not None:
            try:
                _, s, basis = np.linalg.svd(ctx.jacobian(x) * span, full_matrices=True)
                step[:len(s)] = np.minimum(.04, .65 / np.maximum(s, 1.))
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                pass
        ix = np.flatnonzero(ids == j)
        delta = (step * rng.normal(size=(len(ix), d))) @ basis
        out[ix] = np.clip(x + delta * span * rng.uniform(.1, 1.4, (len(ix), 1)), lo, hi)
    return out


def joint_proposals(ctx, models, lo, hi, q_max, budget, rng):
    """Return at most budget rows for independent verification in the original problem."""
    if not models or budget < 1:
        return []
    size = min(1024, max(64, 8 * budget))
    ids = rng.integers(0, len(models), size=size)
    local = ctx.local
    rays = None
    if hasattr(local, "match_rays_batch") and ctx.problem.ndim > 3 * ctx.obs.n:
        rays = _rays(ctx, models)
    if rays is None:
        candidates = _tangent_trials(ctx, models, ids, rng, lo, hi)
    else:
        candidates = _ray_trials(ctx, models, ids, rng, lo, hi, rays)
    if ctx.constraints:
        candidates = np.asarray([ctx.project(row) for row in candidates])
    if local is not None:
        scores = ctx.scores(candidates, "q")
        candidates = candidates[np.isfinite(scores) & (scores <= q_max * 1.02)]
    if not len(candidates):
        return []
    # Alternate widely separated trials and random draws. Sample density
    # reflects this exploration rule and should not be interpreted as a prior.
    span = np.where(hi > lo, hi - lo, 1.)
    coords = (candidates - lo) / span
    dist = np.full(len(coords), np.inf)
    for m in models:
        dist = np.minimum(dist, np.mean((coords - (np.asarray(m["x"])-lo) / span)**2, axis=1))
    chosen = []
    for j in range(min(budget, len(coords))):
        available = np.flatnonzero(dist > 1.e-24)
        if not len(available):
            break
        k = rng.choice(available) if j % 2 else np.argmax(dist)
        chosen.append(candidates[k])
        dist = np.minimum(dist, np.mean((coords - coords[k])**2, axis=1))
    return chosen
