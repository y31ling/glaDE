"""Independent, full-field checks for point-source search and shape witnesses.

The search score is deliberately not an input.  A valid model has the required
image count after the configured cuts *and* a completed audit.  It can still
be a poor fit.  Callers apply their own q limit and physical constraints.

Image triples are (x, y, signed magnification) in model-frame arcsec.  Positions
in per_image are in the observation frame, after applying the centre offset.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
import tempfile
from typing import Callable, Optional, Union

import numpy as np

from .. import micro_audit as micro
from .backends import Backend, make_backend
from .loss import LossConfig, flux_norm, ml_loss, scene_lens_center
from .matching import assign_images, select_images
from .objective import INVALID_LOSS
from .problem import OptProblem
from .scene import Scene, build_obs


Image = tuple[float, float, float]
_ROOT_TOL = 1e-7  # arcsec, only for repeated finds of the SAME parity


def _json(value):
    if isinstance(value, dict):
        return {key: _json(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(v) for v in value]
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass
class Verification:
    """The nominal fit, plus separate diagnostics at the same parameters.

    On an invalid result, any finite scores describe the best matched subset
    for diagnosis only. Always check valid before ranking a candidate.
    """

    status: str = "unverified"
    loss: float = INVALID_LOSS
    q: float = math.inf
    chi2: float = math.inf
    parity: str = ""
    blended_loss: Optional[float] = None
    blended_q: Optional[float] = None
    blended_chi2: Optional[float] = None
    glafic_loss: Optional[float] = None
    images: list[Image] = field(default_factory=list)
    field_images: list[Image] = field(default_factory=list)
    center_image: Optional[Image] = None
    extra_images: list[Image] = field(default_factory=list)
    per_image: list[dict] = field(default_factory=list)
    thresholds: dict = field(default_factory=dict)
    grid: dict = field(default_factory=dict)
    cross_check: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    # Distance (source plane, arcsec) to a caustic so close that glafic lists
    # images which do not exist. None for an ordinary model.
    caustic_arcsec: Optional[float] = None
    # Images left after the configured cuts, and the number observed.
    visible_images: Optional[int] = None
    expected_images: Optional[int] = None

    @property
    def valid(self) -> bool:
        return self.status == "valid"

    @property
    def ill_conditioned(self) -> bool:
        """The images are exact, but a tiny change of the model adds a pair.

        This is a label, not a verdict: such a model can be valid.
        """
        return self.caustic_arcsec is not None

    def describe(self) -> str:
        """The verdict in a few words, for logs and figure titles."""
        if self.valid:
            return "valid, ill-conditioned" if self.ill_conditioned else "valid"
        return {
            "missing_images": f"only {self.visible_images} of {self.expected_images} images",
            "extra_images": f"{len(self.extra_images)} extra image"
                            + ("s" if len(self.extra_images) != 1 else ""),
            "invalid_loss": "rejected by the Loss",
            "physical_invalid": "outside the parameter limits",
            "unstable": "the checks disagree about the images",
            "unverified": "the image check did not finish",
        }.get(self.status, self.status)

    @classmethod
    def invalid(cls, status: str, reason: str) -> "Verification":
        return cls(status=status, warnings=[reason])

    def to_dict(self) -> dict:
        return _json(dict(asdict(self), valid=self.valid, ill_conditioned=self.ill_conditioned))


def _same(a: Image, b: Image) -> bool:
    return (a[2] * b[2] > 0 and math.hypot(a[0] - b[0], a[1] - b[1]) <= _ROOT_TOL)


def _merge(dest: list[Image], rows) -> None:
    """Keep the original full-precision field root when a zoom repeats it."""
    if rows is None:
        return
    for row in rows:
        root = tuple(float(v) for v in row[:3])
        if len(root) != 3 or not all(map(math.isfinite, root)) or root[2] == 0:
            raise FloatingPointError("non-finite or degenerate image")
        if not any(_same(root, old) for old in dest):
            dest.append(root)


def _near_caustic(distance: float) -> str:
    return (f"ill-conditioned: the source lies {distance * 1e6:.3g} micro-arcsec outside a "
            "caustic; images that glafic lists there do not exist and were removed")


def _grid(scene: Scene) -> dict:
    return {k: getattr(scene, k) for k in
            ("xmin", "ymin", "xmax", "ymax", "pix_poi", "maxlev")}


class CandidateVerifier:
    """Re-solve a candidate with glafic independently of the search device.

    A Backend object supplies its own reference solver, including zoomed scenes.
    For a built-in backend, full checks use the CPU binding and by default also
    the standalone glafic executable.  The executable's rounded result is kept
    separately.  Neither search-time auto_check gates nor missing-image
    penalties can make an invalid candidate pass.

    inclusive=True implements the report's rule (ignore at or below the cut,
    identify the central image once before filtering the other images).
    Set inclusive=False to reproduce the legacy strict '<' cuts.  A zero global
    cut remains disabled.  grid_check=True repeats the census one level deeper.
    gpu_zoom=True uses FP64 CUDA for the zoom grids and corrects the discovered
    roots using glafic. The reference field and executable remain on the CPU.
    """

    def __init__(self, problem: OptProblem, backend: Union[str, Backend] = "cpu", *,
                 ignore_center_mag: Optional[float] = None,
                 ignore_global_mag: Optional[float] = None,
                 inclusive: bool = True, coarse_maxlev: int = 3,
                 maxlev: Optional[int] = None, grid_check: bool = False,
                 independent: Optional[bool] = None,
                 zoom_solver: Optional[Callable] = None, gpu_zoom: bool = False):
        if problem.extend_mode:
            raise ValueError("CandidateVerifier requires a point-source problem")
        self.problem = problem
        self.obs = build_obs(problem.cfg)
        cfg = LossConfig.from_cfg(problem.cfg)
        if ignore_center_mag is not None:
            cfg.ignore_center_mag = float(ignore_center_mag)
            cfg.center_image_ignore = True
        if ignore_global_mag is not None:
            cfg.ignore_global_mag = float(ignore_global_mag)
        cuts = (cfg.ignore_center_mag, cfg.ignore_global_mag)
        if any(not math.isfinite(v) or v < 0 for v in cuts):
            raise ValueError("image thresholds must be finite and non-negative")
        self.thresholds = dict(center_image_ignore=cfg.center_image_ignore,
                               ignore_center_mag=cuts[0], ignore_global_mag=cuts[1],
                               inclusive=inclusive)
        if inclusive:
            # Adapt the strict comparisons in select_images without changing
            # the real thresholds (or their interpretation) in any old run.
            cfg.ignore_center_mag = math.nextafter(cuts[0], math.inf)
            if cuts[1] > 0:
                cfg.ignore_global_mag = math.nextafter(cuts[1], math.inf)
        self.loss_cfg = cfg
        self.coarse_maxlev = int(coarse_maxlev)
        self.maxlev = None if maxlev is None else int(maxlev)
        if self.coarse_maxlev < 1 or (self.maxlev is not None and self.maxlev < 1):
            raise ValueError("grid levels must be positive")
        self.grid_check = grid_check
        if isinstance(backend, str) and backend.lower() not in ("cpu", "glafic", "gpu"):
            backend = make_backend(backend)
        builtin = isinstance(backend, str)
        self._engine_builtin = builtin
        if gpu_zoom and (not builtin or zoom_solver is not None):
            raise ValueError("gpu_zoom requires the built-in verifier without a custom zoom_solver")
        self.independent = builtin if independent is None else independent
        self._engine = None if builtin else backend
        self._zoom_solver = zoom_solver
        self.gpu_zoom = gpu_zoom

    def _solve(self, scene):
        if self._engine is None:
            self._engine = make_backend("cpu")
        return self._engine.compute_images(scene)

    def coarse(self, x, *, require_all=False) -> bool:
        """Only reject clearly over-imaged fields. True is not certification."""
        try:
            level = max(4, self.coarse_maxlev) if require_all else self.coarse_maxlev
            scene = replace(self.problem.make_scene(x), maxlev=level)
            roots = []
            _merge(roots, self._solve(scene))
            # Never prune a near-threshold candidate using only a coarse grid.
            cfg = replace(self.loss_cfg,
                          ignore_center_mag=self.loss_cfg.ignore_center_mag * 1.01,
                          ignore_global_mag=self.loss_cfg.ignore_global_mag * 1.01)

            def keep(images):
                if require_all:
                    return len(self._select(scene, images)) == self.obs.n
                return select_images(images, self.obs.n, allow_partial=True, cfg=cfg,
                                     lens_center=scene_lens_center(scene)) is not None

            if keep(roots) or not self._engine_builtin:
                return keep(roots)
            # Beside a caustic glafic can list images that do not exist.
            from .zoom import check_roots
            images, checks = check_roots(scene, roots)
            return bool(checks["rejected"]) and (
                (checks["unresolved"] > 0 and not require_all) or keep(images))
        except Exception:
            return not require_all

    def visible(self, x, roots=None) -> tuple:
        """The images that count, and the central image.

        roots are the images of a full check. Without them the coarse grid is
        searched, which can miss a very close pair.
        """
        scene = self.problem.make_scene(x)
        try:
            if roots is None:
                scene, found = replace(scene, maxlev=self.coarse_maxlev), []
                _merge(found, self._solve(scene))
                roots = self._exact(scene, found)
            return (self._select(scene, roots), self._central(scene, roots)) if roots else ([], None)
        except Exception:
            return [], None

    def _zoom(self, scene, box):
        if self._zoom_solver is not None:
            found = self._zoom_solver(scene, box)
            if found is None:
                raise RuntimeError("micro-image solver did not complete")
        else:
            found = self._solve(replace(scene, xmin=box.cx - box.half, xmax=box.cx + box.half,
                                        ymin=box.cy - box.half, ymax=box.cy + box.half,
                                        pix_ext=box.pix_ext, pix_poi=box.pix_poi, maxlev=5))
        roots = []
        _merge(roots, found)
        return [r for r in roots if max(abs(r[0] - box.cx), abs(r[1] - box.cy))
                <= box.half + _ROOT_TOL]

    def _select(self, scene, roots, cfg=None):
        """Return the full kept list even if there are too many images."""
        cfg = self.loss_cfg if cfg is None else cfg
        if cfg.center_image_ignore:
            if self.thresholds["inclusive"] and roots:
                # The true centre may itself be below the global cut. Never
                # promote a *second* faint image to replace that centre.
                cx, cy = scene_lens_center(scene)
                center = min(roots, key=lambda r: math.hypot(r[0] - cx, r[1] - cy))
                return [r for r in roots if abs(r[2]) >= (
                    cfg.ignore_center_mag if r == center else cfg.ignore_global_mag)]
            # In this mode selection is independent of n_obs until the final
            # count check. Keep all excess roots for matching and diagnostics.
            return select_images(roots, len(roots), allow_partial=True, cfg=cfg,
                                 lens_center=scene_lens_center(scene))
        kept = select_images(roots, self.obs.n, allow_partial=True, cfg=cfg)
        if kept is None:
            return [r for r in roots if abs(r[2]) >= cfg.ignore_global_mag]
        return kept

    def _central(self, scene, roots):
        """The image closest to the lens centre, if a cut applies to it."""
        if not self.loss_cfg.center_image_ignore:
            return None
        cx, cy = scene_lens_center(scene)
        return min(roots, key=lambda r: math.hypot(r[0] - cx, r[1] - cy))

    def _sensitivity(self, scene, roots):
        """Reapply cuts independently to the same roots. No re-optimization."""
        out = {}
        for key in ("ignore_center_mag", "ignore_global_mag"):
            cut = self.thresholds[key]
            if cut <= 0 or (key == "ignore_center_mag" and not self.thresholds["center_image_ignore"]):
                continue
            rows = []
            for factor in (.99, 1.01):
                level = cut * factor
                actual = math.nextafter(level, math.inf) if self.thresholds["inclusive"] else level
                cfg = replace(self.loss_cfg, **{key: actual})
                count = len(self._select(scene, roots, cfg))
                rows.append(dict(cut=level, visible=count, count_ok=count == self.obs.n))
            out[key] = rows
        return out

    def _match(self, roots):
        rows = np.asarray(roots, dtype=float)
        pos, mag, _, _ = assign_images(self.obs.positions, rows[:, :2],
                                      rows[:, 2], self.obs.center_offset)
        return [tuple(row) for row in np.column_stack((pos - self.obs.center_offset, mag))]

    def _exact(self, scene, roots, record=None):
        """The true solutions among these roots. record collects the others."""
        if not self._engine_builtin or not roots:
            return list(roots)
        from .zoom import check_roots
        images, check = check_roots(scene, roots)
        if record is not None:
            record["rejected"] = record.get("rejected", []) + check["rejected"]
            record["unresolved"] = record.get("unresolved", 0) + check["unresolved"]
            near = [d for d in (record.get("caustic_arcsec"), check["caustic_arcsec"])
                    if d is not None]
            record["caustic_arcsec"] = min(near, default=None)
            for key in ("max_residual_arcsec", "max_step_arcsec"):
                record[key] = max(record.get(key, 0.), check[key])
        return images

    def _audit(self, scene, result, perts, matched, zoom):
        """Search both near the images and at compact objects away from them."""
        for primary in matched:
            x, y = primary[:2]
            trig = micro.triggered(perts, x, y)
            for j, box in enumerate(micro.zoom_boxes(x, y, trig)):
                found = zoom(box)
                if (j == 0 and not any(_same(primary, r) for r in found)
                        and not any(_same(primary, r) for r in self._exact(scene, found))):
                    raise FloatingPointError("zoom did not recover a matched image")
                _merge(result.images, found)
        for p in perts:
            # A secondary may be invisible to both the field grid and the
            # matched-image windows. Use a bounded grid around the perturber.
            half = min(60., max(10., 10 * p.theta_scale)) / 1000.
            box = micro.ZoomBox(p.x, p.y, half, half / 12.)
            _merge(result.images, zoom(box))

    def _score(self, scene, pos, mu):
        obs, cfg = self.obs, self.loss_cfg
        delta = np.linalg.norm(pos - obs.positions, axis=1) * 1000.
        loss = ml_loss(delta, mu, obs.magnifications, obs.mag_errors, obs.pos_sigma_mas,
                       cfg, pred_pos=pos, obs=obs, obs_idx=np.arange(obs.n), scene=scene)
        norm = (flux_norm(mu, obs.magnifications, obs.mag_errors)
                if cfg.mag_type == "ratio" else 1.)
        rp = delta / obs.pos_sigma_mas
        rm = (np.abs(mu) * norm - np.abs(obs.magnifications)) / obs.mag_errors
        q = max(np.max(rp), np.max(np.abs(rm)))
        chi2 = np.dot(rp, rp) + np.dot(rm, rm)
        if not np.isfinite([q, chi2]).all():
            raise FloatingPointError("invalid standardized image residuals")
        return float(loss), float(q), float(chi2), rp, rm

    def _describe(self, scene, result, matched, compact):
        rows = np.asarray(matched, dtype=float)
        pos, mu = rows[:, :2] + self.obs.center_offset, rows[:, 2]
        result.parity = "".join("+" if m > 0 else "-" for m in mu)
        if len(mu) == 4 and result.parity.count("+") != 2:
            result.warnings.append("unusual quad parity; check all faint and unmatched roots")
        result.loss, result.q, result.chi2, rp, rm = self._score(scene, pos, mu)
        groups = [[m] for m in matched]
        half = micro.COARSE_HALF_MAS / 1000.
        for root in result.images if compact else ():
            if any(_same(root, m) for m in matched):
                continue
            dr = rows[:, :2] - root[:2]
            i = int(np.argmin(np.sum(dr * dr, axis=1)))
            if np.max(np.abs(dr[i])) <= half:
                groups[i].append(root)
        centroid, blended = pos.copy(), mu.copy()
        for i, roots in enumerate(groups):
            cluster = np.asarray(roots)
            weights = np.abs(cluster[:, 2])
            if len(roots) > 1:
                centroid[i] = (np.average(cluster[:, :2], axis=0, weights=weights)
                               + self.obs.center_offset)
                blended[i] = weights.sum()
                if abs(blended[i] - abs(mu[i])) > micro.FAKE_REL_TOL * max(1., abs(mu[i])):
                    result.warnings.append(f"image {i + 1}: single-root flux differs from blend")
            result.per_image.append(dict(
                position=pos[i].tolist(), mu_single=float(mu[i]), pos_sigma=float(rp[i]),
                mag_sigma=float(rm[i]), roots=roots, n_micro=len(roots),
                sum_abs_mu=float(weights.sum()), centroid=centroid[i].tolist(),
                delta_mas=((pos[i] - self.obs.positions[i]) * 1000.).tolist()))
        # Pass the centroid to the user's pred_pos_x, delta_x etc. as well
        # as to the radial residual. The nominal signed roots remain intact.
        result.blended_loss, result.blended_q, result.blended_chi2, _, _ = (
            self._score(scene, centroid, blended))

    def _census(self, scene, zoom_cache=None):
        res = Verification(grid=_grid(scene), thresholds=dict(self.thresholds),
                           expected_images=self.obs.n)

        def zoom(box):
            # Only the outer grid changes during a sensitivity check. Reuse
            # identical built-in zoom boxes for this model, never across x.
            if zoom_cache is not None and box in zoom_cache:
                return zoom_cache[box]
            if self.gpu_zoom:
                from .zoom import gpu_zoom
                stats = res.cross_check.setdefault("gpu_zoom", dict(boxes=0, cpu_fallback=0))
                stats["boxes"] += 1
                try:
                    rows = gpu_zoom(scene, box)
                    found = []
                    _merge(found, [r for r in rows if max(abs(r[0] - box.cx),
                                                           abs(r[1] - box.cy)) <= box.half + _ROOT_TOL])
                except FloatingPointError:
                    # A branch switch or a bad correction needs a new census.
                    stats["cpu_fallback"] += 1
                    found = self._zoom(scene, box)
            else:
                found = self._zoom(scene, box)
            if zoom_cache is not None:
                zoom_cache[box] = found
            return found

        try:
            _merge(res.field_images, self._solve(scene))
            check = {}
            res.images = self._exact(scene, res.field_images, check)
            perts = micro.find_compact_perturbers(scene)
            kept = self._select(scene, res.images)
            if perts:
                # If the global solver missed a whole observed image, try
                # to recover it before giving up or matching a distant root.
                if len(kept) < self.obs.n:
                    for x, y in self.obs.positions - self.obs.center_offset:
                        _merge(res.images, zoom(micro.zoom_boxes(x, y, None)[0]))
                    kept = self._select(scene, res.images)
                self._audit(scene, res, perts, self._match(kept) if kept else [], zoom)
                res.images = self._exact(scene, res.images, check)
            unresolved = bool(check.get("unresolved"))
            if check:
                res.cross_check["root_check"] = check
                res.caustic_arcsec = check["caustic_arcsec"]
            if unresolved:
                res.warnings.append("unresolved glafic roots excluded from flux and image count")
            if res.ill_conditioned:
                res.warnings.append(_near_caustic(res.caustic_arcsec))
            kept = self._select(scene, res.images)
            res.visible_images = len(kept)
            if res.images:
                res.cross_check["cut_sensitivity"] = self._sensitivity(scene, res.images)
            if res.images:
                res.center_image = self._central(scene, res.images)
            if len(kept) < self.obs.n:
                res.status = "unstable" if unresolved else "missing_images"
                return res
            matched = self._match(kept)
            self._describe(scene, res, matched, bool(perts))
            if res.center_image and any(_same(res.center_image, m) for m in matched):
                res.center_image = None
            res.extra_images = [r for r in kept if not any(_same(r, m) for m in matched)]
            for r in res.images:
                if any(_same(r, m) for m in matched):
                    continue
                key = "ignore_center_mag" if r == res.center_image else "ignore_global_mag"
                cut = self.thresholds[key]
                if cut > 0 and abs(abs(r[2]) - cut) <= 0.01 * cut:
                    res.warnings.append(f"|mu|={abs(r[2]):.9g} within 1% of {key}={cut:g}")
            if unresolved:
                res.status = "unstable"
            elif len(kept) > self.obs.n:
                res.status = "extra_images"
            elif not math.isfinite(res.loss) or res.loss >= INVALID_LOSS:
                res.status = "invalid_loss"
            else:
                res.status = "valid"
        except FloatingPointError as exc:
            res.status = "unstable"
            res.warnings.append(str(exc))
        except Exception as exc:
            res.status = "unverified"
            res.warnings.append(f"{type(exc).__name__}: {exc}")
        return res

    def _original_grid(self, scene, result):
        """Preserve evidence of hidden splits on a coarser input grid."""
        initial = {"grid": _grid(scene)}
        result.cross_check["input_grid"] = initial
        try:
            roots = []
            _merge(roots, self._solve(scene))
            initial["images"] = roots
            kept = self._select(scene, roots)
            if len(kept) >= self.obs.n:
                rows = np.asarray(self._match(kept))
                pos, mu = rows[:, :2] + self.obs.center_offset, rows[:, 2]
                loss, q, chi2, _, _ = self._score(scene, pos, mu)
                initial.update(mu_single=mu.tolist(), loss=loss, q=q, chi2=chi2,
                               count_ok=len(kept) == self.obs.n)
        except Exception as exc:
            initial["error"] = str(exc)

    def _judge(self, ref, result, roots):
        """The executable's roots, as far as the reference field confirms them.

        Next to a caustic the executable, too, lists images that do not exist, or
        stops short of an image where the library did. Every other difference
        between the two stays in the list.
        """
        from .zoom import check_roots

        def listed(image, rows):
            # The executable prints positions to 0.0001 arcsec.
            return any(r[2] * image[2] > 0 and math.dist(r[:2], image[:2]) <= 1e-4
                       and abs(r[2] - image[2]) <= 1e-3 * abs(image[2]) + 1e-4 for r in rows)

        odd = [r for r in roots if not listed(r, result.images)]
        if not odd:
            return roots
        roots = [r for r in roots if r not in odd]
        inexact = [image for row in result.cross_check.get("root_check", {}).get("rejected", ())
                   for image in row["exact"]]
        for r in odd:
            _, check = check_roots(ref, [r])
            row = check["rejected"][0] if check["rejected"] else {"outcome": "image", "exact": [r]}
            if row["outcome"] == "caustic":
                if not result.ill_conditioned:
                    result.warnings.append(_near_caustic(check["caustic_arcsec"]))
                result.caustic_arcsec = min(check["caustic_arcsec"],
                                            result.caustic_arcsec or math.inf)
            elif row["exact"] and all(listed(m, roots) or listed(m, inexact) for m in row["exact"]):
                roots += [m for m in row["exact"] if not listed(m, roots)]
            else:
                roots.append(r)
        return roots

    def _independent(self, ref, result):
        from ..verify import _read_glafic_point, verify_with_glafic
        with tempfile.TemporaryDirectory(prefix="glade_verify_") as tmp:
            check = verify_with_glafic(ref, self.obs, tmp, loss_cfg=self.loss_cfg,
                                       opt_loss=result.loss, auto_check=False)
            roots = _read_glafic_point(f"{tmp}/glafic_verify_point.dat")
        result.cross_check["glafic"] = check
        if not check.get("ok") or not roots:
            result.status = "unverified"
            result.warnings.append("glafic cross-check incomplete")
            return
        if self._engine_builtin:
            roots = self._judge(ref, result, roots)
        kept = self._select(ref, roots)
        agree = len(kept) == self.obs.n
        if agree:
            # The glafic executable prints coordinates to 0.0001 arcsec.
            # Compare the roots directly, not two possibly discontinuous losses.
            other = np.asarray(self._match(kept))
            result.glafic_loss = self._score(
                ref, other[:, :2] + self.obs.center_offset, other[:, 2])[0]
            pos = np.asarray([m["position"] for m in result.per_image])
            mu = [m["mu_single"] for m in result.per_image]
            agree = (np.allclose(other[:, :2] + self.obs.center_offset, pos,
                                 atol=5.1e-5, rtol=0)
                     and np.allclose(other[:, 2], mu, atol=5.1e-5, rtol=1e-4))
        if not agree:
            result.status = "unstable"
            result.warnings.append("standalone glafic roots disagree with the reference field")

    def verify(self, x) -> Verification:
        values = np.asarray(x, dtype=float)
        if values.shape != (self.problem.ndim,):
            raise ValueError(f"expected {self.problem.ndim} search coordinates")
        if not np.all(np.isfinite(values)) or any(
                v < d.lo or v > d.hi for v, d in zip(values, self.problem.dims)):
            return Verification.invalid("physical_invalid", "outside parameter bounds")
        scene = self.problem.make_scene(values)
        ref = replace(scene, xmin=min(-1., scene.xmin), ymin=min(-1., scene.ymin),
                      xmax=max(1., scene.xmax), ymax=max(1., scene.ymax),
                      maxlev=self.maxlev or max(6, scene.maxlev))
        cache = {} if self._zoom_solver is None and self._engine_builtin else None
        result = self._census(ref, cache)
        if not result.valid:
            if (result.status == "extra_images" and _grid(scene) != result.grid
                    and any(r["n_micro"] > 1 for r in result.per_image)):
                self._original_grid(scene, result)
            return result
        if self.grid_check:
            fine = self._census(replace(ref, maxlev=ref.maxlev + 1), cache)
            result.cross_check["fine"] = dict(grid=fine.grid, status=fine.status,
                                               q=fine.q, loss=fine.loss, parity=fine.parity)
            if not fine.valid:
                result.cross_check["fine"].update(images=fine.images, warnings=fine.warnings,
                                                  checks=fine.cross_check)
            if (not fine.valid or fine.parity != result.parity
                    or abs(fine.q - result.q) > 0.01
                    or abs(fine.blended_q - result.blended_q) > 0.01
                    or any(abs(a["mag_sigma"] - b["mag_sigma"]) > 0.01 or
                           math.dist(a["delta_mas"], b["delta_mas"]) > 0.01 * sigma
                           for a, b, sigma in zip(fine.per_image, result.per_image,
                                                 self.obs.pos_sigma_mas))):
                result.status = "unverified" if fine.status == "unverified" else "unstable"
                result.warnings.extend(["grid sensitivity check failed", *fine.warnings])
                return result
            if fine.ill_conditioned:
                # Both grids agree on the images. Only the finer one met the fold.
                if not result.ill_conditioned:
                    result.warnings.append(_near_caustic(fine.caustic_arcsec))
                result.caustic_arcsec = min(fine.caustic_arcsec,
                                            result.caustic_arcsec or math.inf)
        if self.independent:
            try:
                self._independent(ref, result)
            except Exception as exc:
                result.status = "unverified"
                result.warnings.append(f"glafic cross-check failed: {exc}")
        return result
