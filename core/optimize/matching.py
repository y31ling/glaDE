"""Image selection and optimal observed<->predicted matching.

Shared by every model; extracted from the per-model ``compute_model`` bodies.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def select_images(images, n_obs: int, allow_partial: bool = False, cfg=None,
                  lens_center=None, protect=None):
    """Pick the predicted images that should match the observations.

    ``cfg`` is the run's :class:`~core.optimize.loss.LossConfig` (duck-typed:
    only ``center_image_ignore`` / ``ignore_center_mag`` / ``ignore_global_mag``
    / ``lens_center_xy`` are read). ``cfg=None`` keeps the pre-V0.7.3 rule
    bit-identically, as does ``center_image_ignore=False``:

    * legacy rule — if exactly ``n_obs + 1`` images are found, drop the
      lowest-magnification one regardless of brightness or position.

    With ``cfg.center_image_ignore`` (the V0.7.3 .dat default) the drop is
    conditional instead: the image nearest the macro-lens centre — the classic
    central-image location — is dropped only when its ``|mu| <
    cfg.ignore_center_mag``; a brighter central image is treated as a real
    extra image, so an over-imaged candidate now fails the count check below.
    ``lens_center`` (model frame) overrides ``cfg.lens_center_xy``: scoring
    paths that hold the concrete scene pass the candidate's actual lens
    position (:func:`~core.optimize.loss.scene_lens_center`); the config-level
    midpoint is only the scene-less fallback.

    Independently, ``cfg.ignore_global_mag > 0`` first drops EVERY image with
    ``|mu|`` below it (any count, any position) — EXCEPT images inside a
    ``protect`` circle: ``protect`` is a list of model-frame ``(x, y,
    r_arcsec)`` compact-perturber trigger zones (auto_check paths pass them),
    where a single faint root can hide a bright micro-image cluster whose
    Sigma|mu| the audit must still measure. Neither filter ever touches the
    audit's zoomed cluster roots themselves — those are summed downstream of
    this selection.

    Count check: ``n_obs`` images are returned as-is. With ``allow_partial``
    (used when ``missing_img_penalty`` is active) a result with *fewer* than
    ``n_obs`` images is returned so the caller can score it plus a per-missing-
    image penalty. Anything still over ``n_obs`` returns ``None`` (the
    candidate is rejected by the objective).
    """
    images = list(images)
    prot = [False] * len(images)   # kept ONLY by a protect circle
    if cfg is not None:
        g = float(getattr(cfg, "ignore_global_mag", 0.0) or 0.0)
        if g > 0.0:
            def _protected(im) -> bool:
                return bool(protect) and any(
                    (im[0] - px) ** 2 + (im[1] - py) ** 2 <= r * r
                    for (px, py, r) in protect)
            kept, prot = [], []
            for im in images:
                if abs(im[2]) >= g:
                    kept.append(im)
                    prot.append(False)
                elif _protected(im):
                    kept.append(im)
                    prot.append(True)
            images = kept
    if cfg is not None and getattr(cfg, "center_image_ignore", False):
        if images:
            cx, cy = (lens_center if lens_center is not None
                      else getattr(cfg, "lens_center_xy", (0.0, 0.0)))
            d2 = [(im[0] - cx) ** 2 + (im[1] - cy) ** 2 for im in images]
            ci = int(np.argmin(d2))
            if abs(images[ci][2]) < float(getattr(cfg, "ignore_center_mag", 0.1)):
                images = [im for i, im in enumerate(images) if i != ci]
                prot = [f for i, f in enumerate(prot) if i != ci]
    elif len(images) == n_obs + 1:
        abs_mags = [abs(im[2]) for im in images]
        drop = int(np.argmin(abs_mags))
        images = [im for i, im in enumerate(images) if i != drop]
        prot = [f for i, f in enumerate(prot) if i != drop]
    if len(images) > n_obs and any(prot):
        # A protect circle keeps a sub-cut root only so that an unresolved
        # micro-image cluster at a MATCHED image can still be audited. A
        # protected root that is not needed to reach n_obs is the perturber's
        # own unobservable secondary image (|mu| below the global cut): it
        # must not count as an extra image -- before 2026-11-03 every compact
        # perturber close to an image whose secondary root the finder resolved
        # was rejected as over-imaged. Faintest protected roots go first.
        order = sorted((i for i, f in enumerate(prot) if f),
                       key=lambda i: abs(images[i][2]))
        drop_set = set(order[:len(images) - n_obs])
        images = [im for i, im in enumerate(images) if i not in drop_set]
    if len(images) == n_obs:
        return images
    if allow_partial and len(images) < n_obs:
        return images
    return None


def assign_images(obs_positions: np.ndarray,
                  pred_positions: np.ndarray,
                  pred_mags: np.ndarray,
                  center_offset: tuple[float, float] = (0.0, 0.0)):
    """Hungarian-match predicted to observed images, supporting ``n_pred <= n_obs``.

    Returns ``(matched_pos, matched_mag, delta_pos_mas, obs_idx)`` where
    ``obs_idx`` are the (ascending) observed indices that got matched -- length
    ``n_pred``. For the square case (``n_pred == n_obs``) ``obs_idx`` is
    ``0..n_obs-1`` and the result is identical to :func:`match_images`.
    """
    pred = np.array(pred_positions, dtype=float).copy()
    pred[:, 0] += center_offset[0]
    pred[:, 1] += center_offset[1]

    distances = cdist(obs_positions, pred)              # (n_obs, n_pred)
    row_ind, col_ind = linear_sum_assignment(distances)  # len == min(n_obs, n_pred)
    order = np.argsort(row_ind)
    obs_idx = row_ind[order]
    pred_idx = col_ind[order]

    matched_pos = pred[pred_idx]
    matched_mag = np.asarray(pred_mags, dtype=float)[pred_idx]
    delta_pos_mas = np.sqrt(
        np.sum(((matched_pos - obs_positions[obs_idx]) * 1000.0) ** 2, axis=1))
    return matched_pos, matched_mag, delta_pos_mas, obs_idx


def match_images(obs_positions: np.ndarray,
                 pred_positions: np.ndarray,
                 pred_mags: np.ndarray,
                 center_offset: tuple[float, float] = (0.0, 0.0)):
    """Hungarian-match predicted to observed images.

    Returns ``(matched_pos, matched_mag, delta_pos_mas)`` where ``delta_pos_mas``
    is the per-image separation in milliarcsec. Assumes ``n_pred == n_obs`` (the
    caller has already run :func:`select_images`); for the partial case use
    :func:`assign_images`, which this wraps.
    """
    matched_pos, matched_mag, delta_pos_mas, _ = assign_images(
        obs_positions, pred_positions, pred_mags, center_offset)
    return matched_pos, matched_mag, delta_pos_mas
