"""Checks of individual glafic roots, and optional CUDA zoom grids.

The reference field and its standalone check always use glafic. For small
boxes, the GPU is only a seed finder. Its quadrature can shift a root by
several microarcseconds. Never mix such positions directly into a CPU census.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np

from .backends import _import_glafic, _pad7

_RESIDUAL = 1e-8        # arcsec, source plane
_STEP = 1e-7            # arcsec, linearized image error
_PROBES = 1e-7 * 1.5 ** np.arange(24)      # arcsec, up to 1 mas
_BEND = 1e-5            # arcsec, step for the derivative of the Jacobian


def _polish_root(calcimage, scene, seed, radius):
    """Newton correction on the CPU field, in the original signed branch."""
    x0, y0, mu0 = seed[:3]
    x, y = x0, y0
    for _ in range(12):
        ax, ay, _, k, g1, g2, det, _ = calcimage(scene.source_z, float(x), float(y),
                                                 alponly=0, verb=0)
        if not math.isfinite(det) or det * mu0 <= 0 or abs(det) < 1e-10:
            raise FloatingPointError("singular or inconsistent zoom root")
        f, g = scene.source_x - x + ax, scene.source_y - y + ay
        dx = ((1 - k + g1) * f + g2 * g) / det
        dy = ((1 - k - g1) * g + g2 * f) / det
        if not math.isfinite(dx) or not math.isfinite(dy):
            raise FloatingPointError("nonfinite zoom correction")
        if max(abs(dx), abs(dy), abs(f), abs(g)) <= 1e-10:
            return x, y, 1. / (det + 1e-10)
        x, y = x + dx, y + dy
        if math.hypot(x - x0, y - y0) > radius:
            break
    raise FloatingPointError("zoom correction left its local neighbourhood")


def _gpu_roots(scene, box):
    import torch
    from rhongomyniad.cosmology import Cosmology
    from rhongomyniad.lens_models import LensContext
    from rhongomyniad.image_finder import GridSpec
    from rhongomyniad.image_finder_adaptive import findimg_adaptive

    z = scene.components[0].z
    if any(c.z != z for c in scene.components):
        raise ValueError("GPU zoom requires a single lens plane")
    cosmo = Cosmology(omega=scene.omega, lam=scene.lam, weos=scene.weos, hubble=scene.hubble)
    ctx = LensContext.build(cosmo, zl=z, zs=scene.source_z)
    lenses = [(c.glafic_type, (c.z, *_pad7(c.params))) for c in scene.components]
    grid = GridSpec(box.cx-box.half, box.cy-box.half, box.cx+box.half, box.cy+box.half,
                    box.pix_poi, 5)
    with torch.no_grad():
        return findimg_adaptive(ctx, lenses, scene.source_x, scene.source_y,
                                grid, device=torch.device("cuda"), dtype=torch.float64)


@contextmanager
def _field(scene):
    m = _import_glafic()
    m.init(scene.omega, scene.lam, scene.weos, scene.hubble, "glade_zoom",
           scene.xmin, scene.ymin, scene.xmax, scene.ymax,
           scene.pix_ext, scene.pix_poi, scene.maxlev, verb=0)
    try:
        m.startup_setnum(len(scene.components), 0, 1)
        for i, c in enumerate(scene.components, 1):
            m.set_lens(i, c.glafic_type, c.z, *_pad7(c.params))
        m.set_point(1, scene.source_z, scene.source_x, scene.source_y)
        m.model_init(verb=0)
        yield m.calcimage
    finally:
        m.quit()


def _equation(calcimage, scene, p):
    """Residual of the lens equation (arcsec), its image-plane Jacobian and det."""
    ax, ay, _, k, g1, g2, det, rot = calcimage(scene.source_z, float(p[0]), float(p[1]),
                                               alponly=0, verb=0)
    f = np.array([scene.source_x - p[0] + ax, scene.source_y - p[1] + ay])
    return f, np.array([[1 - k - g1, -g2 - rot], [rot - g2, 1 - k + g1]]), det


def _errors(f, a, det):
    """Source-plane residual and the image shift that would remove it."""
    if not (math.isfinite(det) and np.isfinite(f).all() and np.isfinite(a).all()):
        return math.inf, math.inf
    try:
        step = float(np.linalg.norm(np.linalg.solve(a, f)))
    except np.linalg.LinAlgError:       # exactly on a critical curve
        step = math.inf
    return float(np.linalg.norm(f)), step


def _descend(calcimage, scene, p):
    """Newton steps on the squared residual, as long as they lower it.

    Beside a caustic the smallest residual is not zero. The change of the
    Jacobian then decides the curvature, and root finding alone would stall.
    """
    f, a, det = _equation(calcimage, scene, p)
    cost, reach = float(f @ f), 1e-3
    for _ in range(200):
        if not (math.isfinite(cost) and np.isfinite(a).all()) or cost < 1e-30:
            break
        change = [(_equation(calcimage, scene, p + e)[1] - _equation(calcimage, scene, p - e)[1])
                  / (2. * _BEND) for e in _BEND * np.eye(2)]
        curvature = a.T @ a - np.stack([f @ da for da in change], axis=1)
        if not np.isfinite(curvature).all():
            break
        w, v = np.linalg.eigh(.5 * (curvature + curvature.T))
        w = np.maximum(np.abs(w), max(1e-14 * np.abs(w).max(), 1e-300))
        d = v @ (v.T @ (a.T @ f) / w)
        size = float(np.linalg.norm(d))
        if size < 1e-14 or reach < 1e-14:
            break
        d *= min(1., reach / size)
        ff, aa, dd = _equation(calcimage, scene, p + d)
        if float(ff @ ff) < cost:
            p, f, a, det, cost = p + d, ff, aa, dd, float(ff @ ff)
            reach = min(2. * reach, 1e-2)
        else:
            reach = .25 * min(reach, size)
    return p, f, a, det


def _partner(calcimage, scene, p, a, det):
    """The image as far behind a close critical curve as p lies in front of it."""
    across = np.linalg.svd(a)[2][1]
    ahead, behind = (_equation(calcimage, scene, p + h * across)[2] for h in (_BEND, -_BEND))
    slope = (ahead - behind) / (2. * _BEND)
    if not math.isfinite(slope) or abs(det) >= .05 * abs(slope):
        return []
    q, f, b, other = _descend(calcimage, scene, p - 2. * det / slope * across)
    residual, step = _errors(f, b, other)
    if residual > 1e-10 or step > _STEP or other * det >= 0. or np.linalg.norm(q - p) <= _STEP:
        return []
    return [(float(q[0]), float(q[1]), 1. / (other + 1e-10))]


def _follow(calcimage, scene, start, depth=3):
    """Lower the residual of a failed root as far as it goes.

    There are two regular outcomes. Either the residual vanishes: an image, or
    both images of a close pair. Or it stops at a positive minimum where
    det = 0: the source lies outside the fold caustic by just that distance,
    and its two images do not exist.
    Returns (kind, images, residual), kind "image", "caustic" or None.
    """
    p, f, a, det = _descend(calcimage, scene, np.array(start[:2], dtype=float))
    residual, step = _errors(f, a, det)
    if residual <= 1e-10 and step <= _STEP:
        image = float(p[0]), float(p[1]), 1. / (det + 1e-10)
        return "image", [image, *_partner(calcimage, scene, p, a, det)], residual
    if not depth or not (math.isfinite(residual) and np.isfinite(a).all()):
        return None, [], residual
    # Newton steps also die out on a critical curve between two images. Only
    # a move along the degenerate direction can tell these cases apart.
    _, stretch, axes = np.linalg.svd(a)
    images, closed = [], residual > 1e-10
    for side in (axes[1], -axes[1]):
        moves = [p + t * side for t in _PROBES]
        trials = [float(np.linalg.norm(_equation(calcimage, scene, q)[0])) for q in moves]
        if not np.isfinite(trials).all():
            closed = False
        elif min(trials) < .9 * residual:
            closed = False
            images += _follow(calcimage, scene, moves[int(np.argmin(trials))], depth - 1)[1]
    if images:
        return "image", images, residual
    flat = (stretch[1] <= 1e-3 * stretch[0]
            and np.linalg.norm(a.T @ f) <= 1e-3 * stretch[0] * residual)
    return ("caustic" if closed and flat else None), [], residual


def check_roots(scene, roots):
    """Check the equation and the linearized image error for each glafic root.

    A finder can exhaust its Newton budget and return a position inside the
    starting cell. Near a caustic, a small residual can still shift that
    image substantially. Every such root is followed until it either becomes
    an exact image, which then counts like any other, or reaches a point where
    no image exists. Keep all of these triples for diagnosis.

    Returns the exact images and a record: `rejected` (the original triples),
    `unresolved` (how many stayed undecided) and `caustic_arcsec`, the smallest
    distance of the source to a caustic seen this way (None without one).
    """
    rejected, accepted = [], []
    max_error = max_step = 0.
    distance, unresolved = None, 0
    with _field(scene) as calcimage:
        for root in roots:
            residual, step = _errors(*_equation(calcimage, scene, root[:2]))
            if residual <= _RESIDUAL and step <= _STEP:
                accepted.append(root)
                max_error, max_step = max(max_error, residual), max(max_step, step)
            else:
                rejected.append(dict(image=root, residual_arcsec=residual, step_arcsec=step))
        for row in rejected:
            kind, images, least = _follow(calcimage, scene, row["image"])
            new = []
            for image in images:
                if not any(r[2] * image[2] > 0 and math.dist(r[:2], image[:2]) <= _STEP
                           for r in accepted):
                    accepted.append(image)
                    new.append(image)
            row.update(outcome="repeat" if images and not new else kind or "unresolved",
                       least_residual_arcsec=least, exact=new)
            if kind == "caustic":
                distance = least if distance is None else min(distance, least)
            unresolved += kind is None
    return accepted, dict(rejected=rejected, unresolved=unresolved, caustic_arcsec=distance,
                          max_residual_arcsec=max_error, max_step_arcsec=max_step)


def gpu_zoom(scene, box):
    """Find FP64 candidates, retaining only CPU solutions of the lens equation."""
    rows = _gpu_roots(scene, box)
    if not rows:
        return []
    with _field(scene) as calcimage:
        roots = [_polish_root(calcimage, scene, s, box.pix_poi * .5) for s in rows]
        for i, root in enumerate(roots):
            if any(math.dist(root[:2], r[:2]) <= 1e-7 for r in roots[:i]):
                raise FloatingPointError("zoom roots coalesced during CPU correction")
        return roots
