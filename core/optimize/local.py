"""FP64 proposals for single-plane point lenses, using Rhongomyniad kernels.

There is one local root per observed position. Neither the back-projection
score nor these roots establish how many images a model produces. Always
re-solve and audit a proposal before reporting it as a fit.

Tensor axes are (candidate, observed image, coordinate). The only derivatives
needed are pointwise derivatives of the two lens equations and of signed mu.
Autodiff runs at the final positions, never through the Newton iterations.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from ..format.validate import is_extend_mode
from ..format.values import Fixed, SharedBounds
from .batched import _is_oom, can_batch_gpu, resolve_chunk
from .loss import LossConfig, UNUSED_ERR
from .problem import OptProblem
from .scene import build_obs


class LocalError(ValueError):
    """A proposal did not define a usable local image branch."""


@dataclass(frozen=True)
class LocalPrediction:
    residuals: np.ndarray
    positions: np.ndarray  # model frame, arcsec
    mu: np.ndarray         # signed, even though the residual uses |mu|


@dataclass(frozen=True)
class Branch:
    """The local images of one model and their motion in search coordinates."""
    theta: np.ndarray      # (images, 2), model frame, arcsec
    mu: np.ndarray         # (images,), signed
    dtheta: np.ndarray     # (images, 2, parameters)
    dmu: np.ndarray        # (images, parameters)


_SUPPORTED = {"pow", "sie", "pert", "sers", "anfw", "nfw", "point", "king"}


def local_support(cfg):
    """Check model and observable support without constructing a tensor."""
    if is_extend_mode(cfg):
        return False, "local fits require a point source"
    unsupported = {c.type for c in cfg.components} - _SUPPORTED
    if unsupported:
        return False, f"no local derivatives for {sorted(unsupported)}"
    ok, reason = can_batch_gpu(cfg)
    if not ok:
        return False, reason
    loss = LossConfig.from_cfg(cfg)
    if loss.mag_type != "abs" or not loss.abs_mag:
        return False, "local proposals require absolute magnifications"
    return True, ""


def _inverse2(a):
    """Batched 2x2 inverses. Each invalid matrix affects only its own row."""
    import torch
    u, v, w, z = a.flatten(-2).unbind(-1)
    det = u * z - v * w
    adj = torch.stack((z, -v, -w, u), dim=-1).reshape_as(a)
    return adj / det[..., None, None], det


def _mv(a, x):
    return (a @ x.unsqueeze(-1)).squeeze(-1)


class LocalEvaluator:
    """Fast score, local roots and derivatives in OptProblem search coordinates.

    Residuals are standardized and never weighted. The batched proposals
    (evaluate_fast, align_batch, polish_batch) minimize their weighted sum of
    squares, chi2_pos + chi2_mag unless set_weights was called. Image selection
    and micro-image flux sums belong to the full verifier. Constructing this
    object is the first import of torch.
    """

    def __init__(self, problem: OptProblem, device="cpu"):
        cfg = problem.cfg
        if problem.extend_mode:
            raise NotImplementedError("local fits require a point source")
        ok, reason = local_support(cfg)
        if not ok:
            raise NotImplementedError(reason)

        import torch
        try:
            from rhongomyniad import constants, cosmology, image_finder, lens_models
        except ModuleNotFoundError as exc:
            if exc.name != "rhongomyniad":
                raise
            # A direct import from core also works without env.sh.
            from Rhongomyniad.rhongomyniad import (constants, cosmology,
                                                   image_finder, lens_models)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise NotImplementedError("local CUDA evaluation requires a CUDA device")
        self._sum = image_finder.sum_lensmodel
        self._ceil = constants.DEF_IMAG_CEIL
        self.problem = problem
        self.obs = obs = build_obs(cfg)
        self._d = problem.ndim
        if self._d == 0:
            raise NotImplementedError("local optimization needs at least one free parameter")
        self._n = obs.n
        scene = problem.baseline_scene()
        self._ctx = lens_models.LensContext.build(
            cosmology.Cosmology(omega=scene.omega, lam=scene.lam, weos=scene.weos,
                                hubble=scene.hubble),
            zl=float(cfg.redshifts.get("lens_z", 0.216)), zs=scene.source_z)
        self._bounds = np.asarray(problem.bounds, dtype=float)
        self._lo, self._hi = self._tensor(self._bounds).T
        self._low, self._high, self._turning = self._lo, self._hi, None
        self._grid_lo = self._tensor([scene.xmin, scene.ymin])
        self._grid_hi = self._tensor([scene.xmax, scene.ymax])
        # build_obs already flips both the data and the offset when requested.
        theta = obs.positions - obs.center_offset
        self._theta = self._tensor(theta)
        dist = np.linalg.norm(theta[:, None] - theta[None, :], axis=-1)
        np.fill_diagonal(dist, np.inf)
        self._radius = self._tensor(dist.min(axis=1) / 2)
        self._mag = self._tensor(np.abs(obs.magnifications))
        self._wp = self._tensor(np.where(obs.pos_sigma_mas >= UNUSED_ERR, 0.,
                                         1000. / obs.pos_sigma_mas))
        # An unconstrained observed position still obeys the lens equation.
        self._weq = torch.where(self._wp > 0, self._wp, 1000.)
        self._wm = self._tensor(np.where(obs.mag_errors >= UNUSED_ERR, 0.,
                                         1. / obs.mag_errors))
        self._cp, self._cm, self._cw = self._wp, self._wm, None
        self._eye = torch.eye(2, dtype=torch.float64, device=self.device)
        self._chunk, origin = resolve_chunk(cfg)
        if origin == "auto":
            # No image-plane grid here, just N rays per candidate.
            self._chunk = 512

        # Fixed slots remain floats (notably zs_fid). Others are mapped once
        # so a shared log-mass is decoded and scaled in every referring slot.
        dims = {dim.target: i for i, dim in enumerate(problem.dims)}
        self._source = self._tensor([scene.source_x, scene.source_y])
        self._free = {axis: dims[("source", name)]
                      for axis, name in enumerate(("source_x", "source_y"))
                      if ("source", name) in dims}
        self._lenses = []
        self._fixed_cache = None
        for comp, lens in zip(cfg.components, scene.components):
            slots = [float(lens.z)]
            for j, p in enumerate(comp.params):
                if isinstance(p, Fixed):
                    slots.append(float(p.value))
                    continue
                if isinstance(p, SharedBounds):
                    idx = dims[("var", p.name)]
                    scale = comp.unit_scales[j] if comp.unit_scales is not None else 1.
                else:
                    idx = dims[("comp_param", comp.index, j)]
                    scale = 1.
                slots.append((idx, scale))
            self._lenses.append((lens.glafic_type, slots + [0.] * (8 - len(slots))))

    def _tensor(self, arr):
        import torch
        return torch.as_tensor(arr, dtype=torch.float64, device=self.device)

    def set_weights(self, position, magnification):
        """Weight every squared residual in the batched proposals.

        A Loss without a position term still needs images at all, so the lens
        equations keep a small weight in the back-projection scores.
        """
        import torch
        p, m = (np.asarray(v, dtype=float) for v in (position, magnification))
        if p.shape != (self._n,) or m.shape != (self._n,) or not (
                np.isfinite(p).all() and np.isfinite(m).all() and min(p.min(), m.min()) >= 0):
            raise ValueError("expected one nonnegative weight per image")
        floor = 1e-4 * max(p.max(), m.max())
        self._cp = self._wp * self._tensor(np.sqrt(np.maximum(p, floor)))
        self._cm = self._wm * self._tensor(np.sqrt(m))
        w = self._tensor(np.sqrt(np.r_[np.repeat(p, 2), m]))
        self._cw = None if bool(torch.all(w == 1.)) else w

    def set_periodic(self, mask):
        """Let the batched steps turn these angles through the ends of their box."""
        import torch
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self._d,):
            raise ValueError("expected one flag per search coordinate")
        self._low, self._high, self._turning = self._lo, self._hi, None
        if np.any(mask):
            self._turning = torch.as_tensor(mask, device=self.device)
            self._low = torch.where(self._turning, -torch.inf, self._lo)
            self._high = torch.where(self._turning, torch.inf, self._hi)

    def _boxed(self, x):
        """Bring angles that left the box back by whole turns."""
        import torch
        if self._turning is None:
            return x
        out = self._turning & ((x < self._lo) | (x > self._hi))
        return torch.where(out, self._lo + torch.remainder(x - self._lo, self._hi - self._lo), x)

    def _ray(self, x, theta, specs):
        def value(slot):
            if isinstance(slot, float):
                return slot
            i, scale = slot
            v = x[..., i]
            if self.problem.dims[i].log:
                v = 10. ** v
            return v if scale == 1. else v * scale

        lenses = [(name, tuple(map(value, slots))) for name, slots in specs]
        return self._sum(self._ctx, lenses, theta[..., 0], theta[..., 1],
                         need_kg=True, need_phi=False)[:5]

    @contextmanager
    def fixed_field(self, anchor, varying_indices):
        """Cache fixed lens contributions for a scan at the observed positions.

        A component sharing any varying dimension stays live. Cache only
        additive fields, since det(A) depends on the sum of all components.
        Root solving and derivatives never read this cache.
        """
        import torch
        anchor = np.array(anchor, dtype=float, copy=True)
        base = self._single(anchor)
        varying = set(varying_indices)
        if not varying.issubset(range(self._d)):
            raise ValueError("invalid varying dimension")
        fixed, live, locked = [], [], set()
        for spec in self._lenses:
            indices = {s[0] for s in spec[1] if isinstance(s, tuple)}
            if varying.intersection(indices):
                live.append(spec)
            else:
                fixed.append(spec)
                locked.update(indices)
        previous = self._fixed_cache
        with torch.no_grad():
            fields = self._ray(base[:, None], self._theta[None], fixed)
        self._fixed_cache = (live, fields, sorted(locked), anchor)
        try:
            yield self
        finally:
            self._fixed_cache = previous

    def _fields(self, x, theta, *, fast=False):
        """Return F = theta - alpha - beta, the lens Jacobian and det(A)."""
        import torch
        if fast and self._fixed_cache is not None:
            live, fixed, _, _ = self._fixed_cache
            fields = self._ray(x, theta, live)
            ax, ay, k, g1, g2 = (a + b for a, b in zip(fields, fixed))
        else:
            ax, ay, k, g1, g2 = self._ray(x, theta, self._lenses)
        det = (1 - k).square() - (g1.square() + g2.square())
        source = self._source.expand(*x.shape[:-1], 2).clone()
        for axis, idx in self._free.items():
            source[..., axis] = x[..., idx]
        f = theta - torch.stack((ax, ay), -1) - source
        a = torch.stack((1 - k - g1, -g2, -g2, 1 - k + g1), -1).unflatten(-1, (2, 2))
        return f, a, det

    def _fit_source(self, x, f, w):
        """Box-constrained weighted 2D least squares for the free source axes.

        Work in offsets from the candidate. If the unconstrained optimum is
        outside the box, the optimum lies on one of the four edges. Each edge
        reduces to the same conditional 1D fit used for a frozen coordinate.
        """
        import torch
        h = w.sum(1)
        b = _mv(w, f).sum(1)
        lo = torch.zeros_like(b)
        hi = torch.zeros_like(b)
        for axis, i in self._free.items():
            lo[:, axis], hi[:, axis] = self._lo[i] - x[:, i], self._hi[i] - x[:, i]
        choices = [torch.zeros_like(b)]
        if len(self._free) == 2:
            choices.append(_mv(_inverse2(h)[0], b).clamp(lo, hi))
        for j in self._free:
            other = 1 - j
            for edge in ([lo, hi] if other in self._free else [lo]):
                p = edge.clone()
                value = (b[:, j] - h[:, j, other] * p[:, other]) / h[:, j, j]
                p[:, j] = value.clamp(lo[:, j], hi[:, j])
                choices.append(p)
        choices = torch.stack(choices, 1)
        q = (choices * (choices @ h - 2 * b[:, None])).sum(-1)
        best = torch.where(q.isfinite(), q, torch.inf).argmin(1)
        delta = choices.gather(1, best[:, None, None].expand(-1, 1, 2)).squeeze(1)
        y = x.clone()
        for axis, i in self._free.items():
            y[:, i] = (x[:, i] + delta[:, axis]).clamp(self._lo[i], self._hi[i])
        return y, f - delta[:, None]

    def _fast(self, x, inverse, fit_source, detail=False):
        import torch
        theta = self._theta.expand(len(x), -1, -1)
        f, a, det = self._fields(x[:, None], theta, fast=True)
        # Propagate the image error covariance into the source plane. A
        # relative singular-value floor of ~1e-3 limits caustic leverage.
        cov = a @ a.mT
        floor = 1.e-6 * cov.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1.)
        w = _inverse2(cov + floor[..., None, None] * self._eye)[0]
        w = w * self._cp.square()[:, None, None]
        if fit_source and self._free:
            x, f = self._fit_source(x, f, w)
        pos = (f * _mv(w, f)).sum(-1)
        mag = ((det + self._ceil).reciprocal().abs() - self._mag) * self._cm
        if inverse:
            # sigma(1/|mu|) = sigma_mu / |mu|². Factor to avoid dividing by 0.
            inv = (det.abs() * self._mag - 1) * self._mag * self._cm
            mag = torch.where(self._mag > 0, inv, mag)
        if detail:
            return pos, mag.square(), det
        score = pos.sum(-1) + mag.square().sum(-1)
        return torch.where(score.isfinite(), score, torch.inf), x

    def _residuals(self, theta, mu):
        import torch
        rp = (theta - self._theta) * self._wp[:, None]
        return torch.cat((rp.flatten(1), (mu.abs() - self._mag) * self._wm), 1)

    def _newton(self, x, initial, radius):
        """Track one or more seeds, validating the equations at final roots."""
        import torch
        theta = initial
        for it in range(12):
            f, a, _ = self._fields(x[:, None], theta)
            step = _mv(_inverse2(a)[0], f)
            theta = theta - step
            if it in (3, 7) and bool((step.abs() < 1e-11).all()):
                break
        f, a, det = self._fields(x[:, None], theta)
        mu = (det + self._ceil).reciprocal()
        # A small source residual alone is insufficient near a critical curve.
        safe = ((theta >= self._grid_lo) & (theta <= self._grid_hi)).all(-1)
        safe &= (theta - initial).norm(dim=-1) < radius
        safe &= det.abs() > 1e-8 * a.square().sum((-1, -2)).clamp_min(1.)
        safe &= (f.abs().amax(-1) <= 1e-8)
        safe &= _mv(_inverse2(a)[0], f).abs().amax(-1) <= 1e-8
        return theta, mu, (safe & torch.isfinite(mu)).all(-1)

    def _roots(self, x, previous=None):
        # Half the nearest-neighbour separation gives disjoint local windows.
        seeds = self._theta.expand(len(x), -1, -1)
        theta, mu, good = self._newton(x, seeds if previous is None else previous, self._radius)
        if previous is not None:
            good &= ((theta - seeds).norm(dim=-1) < self._radius).all(1)
        r = self._residuals(theta, mu)
        return r, theta, mu, good & r.isfinite().all(-1)

    def _partials(self, x, theta, *, inverse=False):
        """Three reverse sweeps for all images and candidates simultaneously.

        Each ray has its own independent copy of the search coordinates in z.
        Thus differentiating a sum of one scalar per ray yields all per-ray
        partials, without the dense cross-image or cross-candidate Jacobian.
        """
        import torch
        with torch.enable_grad():
            z = torch.cat((x[:, None].expand(-1, theta.shape[1], -1), theta), -1)
            z = z.detach().requires_grad_(True)
            f, _, det = self._fields(z[..., :-2], z[..., -2:])
            mu = det if inverse else (det + self._ceil).reciprocal()

            def grad(v, keep=True):
                if not v.requires_grad:
                    return torch.zeros_like(z)
                return torch.autograd.grad(v.sum(), z, retain_graph=keep)[0]

            df = torch.stack((grad(f[..., 0]), grad(f[..., 1])), -2)
            dm = grad(mu, keep=False)
        return f.detach(), mu.detach(), df, dm

    def _branch_derivatives(self, x, theta):
        """Solve F_theta dtheta/dx = -F_x and include image motion in dmu."""
        _, mu, df, dm = self._partials(x, theta)
        a = df[..., -2:]
        inv, det = _inverse2(a)
        dtheta = -inv @ df[..., :-2]
        dm = dm[..., :-2] + (dm[..., None, -2:] @ dtheta).squeeze(-2)
        safe = det.abs() > 1e-8 * a.square().sum((-1, -2)).clamp_min(1.)
        safe &= dtheta.isfinite().all((-1, -2)) & dm.isfinite().all(-1)
        return mu, dtheta, dm, safe.all(-1)

    def _implicit(self, x, theta):
        import torch
        mu, dtheta, dm, safe = self._branch_derivatives(x, theta)
        dp = dtheta * self._wp[:, None, None]
        dm = dm * (mu.sign() * self._wm)[..., None]
        j = torch.cat((dp.flatten(1, 2), dm), 1)
        return j, safe & j.isfinite().all((-1, -2))

    def _single(self, x):
        x = np.asarray(x, dtype=float)
        if x.shape != (self._d,) or not np.isfinite(x).all():
            raise LocalError(f"expected {self._d} finite search coordinates")
        return self._tensor(x[None, :])

    def point_branch(self, x, theta0, *, jac=True):
        """Continue a single image from model arcsec, e.g. an extra central root.

        The 50 mas continuation window does not depend on observed positions.
        Return the signed magnification and its derivative in search coordinates.
        """
        x = self._single(x)
        seed = self._tensor(theta0)
        if seed.shape != (2,):
            raise LocalError("theta0 must be one model-frame (x, y) position")
        theta, mu, good = self._newton(x, seed[None, None], .05)
        if not good.item():
            raise LocalError("unresolved, singular or nonlocal single image")
        gradient = None
        if jac:
            _, _, dm, safe = self._branch_derivatives(x, theta)
            if not safe.item():
                raise LocalError("singular or nonfinite single-image derivative")
            gradient = dm[0, 0].cpu().numpy()
        return theta[0, 0].cpu().numpy(), mu.item(), gradient

    def fold(self, x, near, *, jac=True):
        """How far the source is from the caustic of one pair of images.

        near is a position (x, y) close to the critical curve, or the two images
        of the pair. Solve for the critical point whose caustic point is closest
        to the source. Return its position, the distance in arcsec and, with
        jac, the derivative of the distance in search coordinates. The distance
        is positive where the two images do not exist.
        """
        x, theta, reach, steps = self._single(x), np.asarray(near, dtype=float), .05, 15
        if theta.ndim == 2:
            # The images have opposite parities, so the critical curve runs between them.
            reach, steps = max(reach, float(np.linalg.norm(theta[1] - theta[0]))), 60
            line = theta[0] + np.linspace(0., 1., 65)[:, None] * (theta[1] - theta[0])
            det = self._fields(x[:, None], self._tensor(line)[None])[2][0].cpu().numpy()
            flips = np.flatnonzero(det[1:] * det[:-1] <= 0.)
            if not len(flips):
                raise LocalError("no critical curve between these images")
            theta = line[flips[np.argmin(np.abs(flips - 31.5))]]
        start, h = theta, 1e-5      # arcsec, for slopes in the image plane
        cross = self._tensor([[0., 0.], [h, 0.], [-h, 0.], [0., h], [0., -h]])
        for _ in range(steps):
            f, a, det = (t[0].cpu().numpy() for t in self._fields(
                x[:, None], (self._tensor(theta) + cross)[None]))
            if not all(np.isfinite(v).all() for v in (f, a, det)):
                break
            values, vectors = np.linalg.eigh(a)
            k = int(np.argmax(np.abs(values[0])))
            along, across = vectors[..., k], vectors[0, :, 1 - k]   # the caustic, its normal
            along = along * np.where(along @ along[0] < 0., -1., 1.)[:, None]
            slide = np.einsum("ij,ij->i", along, f)     # zero at the closest point of the caustic
            slopes = np.array([(v[1::2] - v[2::2]) / (2. * h) for v in (det, slide)])
            opening = slopes[0] @ across * np.sign(values[0, k])
            if abs(opening) <= 1e-3 * np.linalg.norm(slopes[0]):
                break                                           # a cusp
            straight = values[0, k] * along[0]                  # the slope for a straight caustic
            ahead = np.array([-slopes[0][1], slopes[0][0]])     # along the critical curve
            if (slopes[1] @ ahead) / (straight @ ahead) < .1:
                slopes[1] = straight                            # not to the farthest point
            step = np.linalg.solve(slopes, [det[0], slide[0]])
            size = np.linalg.norm(step)
            if size < 1e-10:
                side, change = np.sign(opening) * across, None
                if jac:
                    df = self._partials(x, self._tensor(theta)[None, None])[2]
                    change = side @ df[0, 0, :, :-2].cpu().numpy()
                return theta, float(side @ f[0]), change
            theta = theta - step * min(1., .3 * reach / size)
            if np.linalg.norm(theta - start) > reach:
                break
        raise LocalError("no regular fold near this position")

    def evaluate_local(self, x) -> LocalPrediction:
        r, theta, mu, good = self._roots(self._single(x))
        if not good.item():
            raise LocalError("unresolved, singular or nonlocal image")
        return LocalPrediction(*(t[0].cpu().numpy() for t in (r, theta, mu)))

    def branch(self, x) -> Branch:
        """Unweighted positions, signed mu and their implicit derivatives."""
        x = self._single(x)
        _, theta, mu, good = self._roots(x)
        if not good.item():
            raise LocalError("unresolved, singular or nonlocal image")
        _, dtheta, dmu, safe = self._branch_derivatives(x, theta)
        if not safe.item():
            raise LocalError("singular or nonfinite implicit derivative")
        return Branch(*(t[0].cpu().numpy() for t in (theta, mu, dtheta, dmu)))

    def residual_jacobian(self, x, *, return_mu=False):
        x = self._single(x)
        r, theta, mu, good = self._roots(x)
        if not good.item():
            raise LocalError("unresolved, singular or nonlocal image")
        j, safe = self._implicit(x, theta)
        if not safe.item():
            raise LocalError("singular or nonfinite implicit derivative")
        parts = (r, j, mu) if return_mu else (r, j)
        return tuple(t[0].cpu().numpy() for t in parts)

    def augmented(self, x, positions, *, jac=True):
        """Independent positions, with columns [search x, theta.ravel()].

        The equality residual is F / sigma_pos in arcsec. Positions need not
        yet satisfy the equations, so this also serves as a cold start.
        """
        import torch
        x = self._single(x)
        theta = self._tensor(positions)
        if theta.shape != (self._n, 2):
            raise LocalError("positions must be (n_images, 2) in model arcsec")
        theta = theta[None]
        jr = je = None
        if jac:
            f, mu, df, dm = self._partials(x, theta)
            dm = dm * (mu.sign() * self._wm)[..., None]
            # Only the 2x2 block of the corresponding image is nonzero.
            eye = torch.eye(self._n, device=self.device, dtype=torch.float64)
            de = df[0] * self._weq[:, None, None]
            blocks = (de[..., None, -2:] * eye[:, None, :, None]).flatten(2)
            je = torch.cat((de[..., :-2], blocks), -1).flatten(0, 1)
            jp = torch.diag(self._wp.repeat_interleave(2))
            jp = torch.cat((jp.new_zeros((2 * self._n, self._d)), jp), 1)
            jm = (dm[0, :, None, -2:] * eye[:, :, None]).flatten(1)
            jr = torch.cat((jp, torch.cat((dm[0, :, :-2], jm), 1)), 0)
        else:
            f, _, det = self._fields(x[:, None], theta)
            mu = (det + self._ceil).reciprocal()
        r = self._residuals(theta, mu)[0]
        eq = (f[0] * self._weq[:, None]).flatten()
        result = tuple(t.cpu().numpy() if t is not None else None for t in (r, eq, jr, je))
        if any(not np.isfinite(t).all() for t in result if t is not None):
            raise LocalError("nonfinite augmented model")
        return result

    def _step(self, x, r, j, ok, damping):
        """Solve in the smaller of the residual and parameter spaces."""
        import torch
        j = torch.where(ok[:, None, None], j, 0.)
        rhs = torch.where(ok[:, None], -r, 0.)
        span = self._hi - self._lo
        scale = span / (j * span).norm(dim=1).clamp_min(1.)
        b = j * scale[:, None]
        dual = b.shape[2] > b.shape[1]
        m = b if dual else b.mT
        normal = m @ m.mT
        normal.diagonal(dim1=-2, dim2=-1).add_(damping[:, 0])
        v = rhs if dual else _mv(m, rhs)
        delta, info = torch.linalg.solve_ex(normal, v.unsqueeze(-1))
        delta = delta.squeeze(-1)
        if dual:
            delta = _mv(b.mT, delta)
        trial = (x + delta * scale).clamp(self._low, self._high)
        ok = ok & (info == 0) & trial.isfinite().all(1)
        return torch.where(ok[:, None], trial, x), ok

    def _align(self, x, steps, rows):
        """Smooth back-projection warmup for candidates without local roots.

        Model rays are evaluated at the measured positions. Two alternating
        signs are tried for quads alongside unsigned trials. These signs apply
        only here, never as an observation, rejection rule or final label.
        """
        import torch
        theta = self._theta.expand(len(x), -1, -1)
        damping = x.new_full((len(x), 1, 1), 1e-2)
        signs = x.new_zeros((len(x), self._n))
        if self._n == 4:
            a, b = (self._theta - self._theta.mean(0)).T
            rank = torch.atan2(b, a).argsort().argsort()
            order = 1 - 2 * (rank % 2)
            # Index the original batch, so an OOM retry, a different chunk
            # size or an invalid row cannot change a trial's parity proposal.
            phase = torch.as_tensor(rows % 3, device=x.device)
            signs = ((phase == 1).to(x.dtype) - (phase == 2).to(x.dtype))[:, None] * order
        weight = self._mag * self._cm

        def residual(f, det):
            flux = (torch.where(signs == 0, det.abs(), signs * det) * self._mag - 1.) * weight
            return torch.cat(((f * self._cp[:, None]).flatten(1), flux), 1)

        for _ in range(steps):
            f, det, df, dd = self._partials(x, theta, inverse=True)
            r = residual(f, det)
            direction = torch.where(signs == 0, det.sign(), signs)
            flux = dd[..., :-2] * (self._mag * weight * direction)[..., None]
            j = torch.cat(((df[..., :-2] * self._cp[:, None, None]).flatten(1, 2),
                           flux), 1)
            ok = torch.isfinite(j).all((-1, -2)) & torch.isfinite(r).all(1)
            trial, ok = self._step(x, r, j, ok, damping)
            tf, _, td = self._fields(trial[:, None], theta)
            rr = residual(tf, td)
            accept = ok & (rr.square().sum(1) < r.square().sum(1))
            x = torch.where(accept[:, None], trial, x)
            damping = (damping * torch.where(accept[:, None, None], .3, 10.)).clamp(1e-9, 1e9)
        return (self._boxed(x),)

    def _gn(self, x, steps):
        """Batched damped Gauss-Newton with per-seed acceptance and damping."""
        import torch

        def weigh(v):
            if self._cw is None:
                return v
            return v * (self._cw if v.dim() == 2 else self._cw[:, None])

        r, theta, mu, valid = self._roots(x)
        r = weigh(r)
        damping = x.new_full((len(x), 1, 1), 1e-3)
        for _ in range(steps):
            j, safe = self._implicit(x, theta)
            ok = valid & safe
            trial, ok = self._step(x, r, weigh(j), ok, damping)
            rr, tt, mm, solved = self._roots(trial, theta)
            rr = weigh(rr)
            # Besides parity and ownership, reject jumps inconsistent with
            # local continuation, e.g. to another nearby micro-image.
            pred = _mv(j[:, :2*self._n], trial - x).reshape_as(tt)
            actual = (tt - theta) * self._wp[:, None]
            follows = (actual - pred).norm(dim=-1) <= 1. + pred.norm(dim=-1)
            accept = (ok & solved & (mu.sign() == mm.sign()).all(1) & follows.all(1)
                      & (rr.square().sum(1) < r.square().sum(1)))
            x = torch.where(accept[:, None], trial, x)
            r = torch.where(accept[:, None], rr, r)
            theta = torch.where(accept[:, None, None], tt, theta)
            mu = torch.where(accept[:, None], mm, mu)
            damping = (damping * torch.where(accept[:, None, None], 0.3, 10.)).clamp(1e-9, 1e9)
        return (self._boxed(x),)

    def _map(self, X, fn, defaults, *, indexed=False):
        """Bound device memory and retry the same slice after an OOM."""
        import torch
        x = np.asarray(X, dtype=float)
        if x.ndim != 2 or x.shape[1] != self._d:
            raise ValueError(f"expected an array with shape (batch, {self._d})")
        outputs = defaults(x)
        lo, hi = self._bounds.T
        rows = np.flatnonzero(((x >= lo) & (x <= hi)).all(axis=1))
        start = 0
        while start < len(rows):
            idx = rows[start:start+self._chunk]
            try:
                with torch.no_grad():
                    part = self._tensor(x[idx])
                    values = fn(part, idx) if indexed else fn(part)
                    for dest, t in zip(outputs, values):
                        dest[idx] = t.cpu().numpy()
                start += len(idx)
                continue
            except RuntimeError as exc:
                if len(idx) == 1 or not _is_oom(exc):
                    raise
                self._chunk = max(1, len(idx) // 2)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return outputs

    def evaluate_fast(self, X, *, inverse=True, fit_source=True):
        """Back-projection chi-square proxy and optionally source-adjusted X."""
        if self._fixed_cache is not None:
            _, _, locked, anchor = self._fixed_cache
            if locked and np.any(np.asarray(X)[:, locked] != anchor[locked]):
                raise LocalError("cached lens parameters differ from the scan anchor")
        return self._map(X, lambda x: self._fast(x, inverse, fit_source),
                         lambda x: (np.full(len(x), np.inf), x.copy()))

    def evaluate_batch(self, X, *, images=False, start=None, extra=None):
        """Return residuals (B, 3N) and a validity mask (B,).

        images=True inserts the model positions (B, N, 2) and signed mu (B, N)
        before the mask. start continues the roots of a known model. extra is
        one more root, e.g. a central image: append its mu (B,), NaN if lost.
        """
        import torch
        n = self._n

        def evaluate(x):
            seeds = None
            if start is not None:
                seeds = self._tensor(start).expand(len(x), -1, -1)
            r, theta, mu, valid = self._roots(x, seeds)
            out = (r, theta, mu, valid) if images else (r, valid)
            if extra is not None:
                _, m, good = self._newton(x, self._tensor(extra).expand(len(x), 1, 2), .05)
                out += (torch.where(good, m[:, 0], torch.nan),)
            return out

        def empty(x):
            b = len(x)
            out = [np.full((b, 3 * n), np.nan)]
            if images:
                out += [np.full((b, n, 2), np.nan), np.full((b, n), np.nan)]
            out.append(np.zeros(b, dtype=bool))
            if extra is not None:
                out.append(np.full(b, np.nan))
            return tuple(out)

        return self._map(X, evaluate, empty)

    def match_rays_batch(self, X, rays, widths, steps=10):
        """Correct nearby proposals at fixed image rays, in bounded batches.

        rays is (candidates, images, 3) in model arcsec and signed mu. A
        tracked central image can be included. The correction matches the
        two lens equations and inverse magnification at each ray. These are
        proposals only, still subject to an independent full-field solve.
        """
        import torch
        rays = np.asarray(rays, float)
        widths = np.asarray(widths, float)
        if (rays.ndim != 3 or rays.shape[0] != len(X) or rays.shape[2] != 3
                or widths.shape != (len(X), self._d) or not np.isfinite(widths).all()
                or np.any(widths < 0) or not np.isfinite(rays).all()
                or np.any(rays[:, :, 2] == 0) or steps < 1):
            raise ValueError("expected finite image rays, nonzero signed mu and nonnegative widths")

        def correct(z, indices):
            batch = self._tensor(rays[indices])
            theta, target = batch[:, :, :2], batch[:, :, 2].reciprocal()
            w = self._tensor(widths[indices])
            eye = torch.eye(3 * rays.shape[1], dtype=z.dtype, device=z.device)
            for it in range(steps):
                f, det, df, dd = self._partials(z, theta, inverse=True)
                r = torch.cat((f.flatten(1), det - target), dim=1)
                g = torch.cat((df[..., :-2].flatten(1, 2), dd[..., :-2]), dim=1)
                g = g * w[:, None, :]
                scale = g.norm(dim=2).clamp_min(1.e-12)
                g = g / scale[:, :, None]
                b = (-r / scale)[:, :, None]
                # Minimum displacement in scaled coordinates. Remove an
                # outward direction at a bound before solving the next step.
                for _ in range(4):
                    damping = 1.e-7 if it > 5 else 1.e-5
                    sol, info = torch.linalg.solve_ex(g @ g.mT + eye * damping, b)
                    u = (g.mT @ sol).squeeze(-1)
                    dz = u * w
                    blocked = (((z <= self._low + 1.e-10) & (dz < 0)) |
                               ((z >= self._high - 1.e-10) & (dz > 0)))
                    g = torch.where(blocked[:, None], 0., g)
                dz = dz / u.abs().amax(1, keepdim=True).clamp_min(1.)
                ok = (info == 0) & dz.isfinite().all(1)
                z = torch.where(ok[:, None], (z + dz).clamp(self._low, self._high), z)
            return (self._boxed(z),)

        return self._map(X, correct, lambda x: (x.copy(),), indexed=True)[0]

    def fast_components(self, X):
        """Per-image fast position and inverse-flux scores, and signed det(A)."""
        if self._fixed_cache is not None:
            _, _, locked, anchor = self._fixed_cache
            if locked and np.any(np.asarray(X)[:, locked] != anchor[locked]):
                raise LocalError("cached lens parameters differ from the scan anchor")
        return self._map(X, lambda x: self._fast(x, True, False, detail=True),
                         lambda x: tuple(np.full((len(x), self._n), np.nan) for _ in range(3)))

    def polish_batch(self, X, *, steps=5):
        """Refine each row independently. Unusable seeds stay unchanged."""
        if not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        return self._map(X, lambda x: self._gn(x, steps), lambda x: (x.copy(),))[0]

    def align_batch(self, X, *, steps=32):
        """Source-plane warm starts. No solving or certification is implied."""
        if not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        return self._map(X, lambda x, rows: self._align(x, steps, rows),
                         lambda x: (x.copy(),), indexed=True)[0]
