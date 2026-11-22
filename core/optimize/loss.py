"""The shared chi2 / machine-learning loss.

Native (legacy) formula: ``Y = A * chi2_pos + B * chi2_mag + penalty + trend``
where the penalty adds ``LOSS_PENALTY_PL * delta`` for every image whose
positional residual exceeds its 1-sigma tolerance. Identical across all
models and rails (CPU and GPU) — every rail funnels into :func:`ml_loss`.

V0.8: a ``######`` ``Loss`` block in the .dat (or the active preset from the
cost-function registry) replaces the formula. :class:`LossConfig` then carries
the :class:`~core.format.values.CodeBlock` and :func:`ml_loss` evaluates it
through :mod:`core.optimize.costfn` with the same per-image inputs (plus the
matched positions / observed table for the per-image building blocks). When
no block is present — or the block IS the historical formula — the native
numpy path below runs, bit-identical to every earlier release.

``mag_type = 'ratio'`` (an observation key): ``obs_magnifications_list`` holds
flux ratios instead of magnifications. One normalisation shared by all matched
images is then solved in closed form per candidate (:func:`flux_norm`, glafic's
``chi2_usemag 0``) and every magnification comparison -- ``chi2_mag``, the
trend prior, the building blocks of a ``Loss`` block -- uses ``N * mu`` in
place of ``mu``. The default ``'abs'`` leaves every path untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..format import schema
from ..format.config import GladeConfig
from ..format.values import Bounds, CodeBlock, Fixed, SharedBounds


#: An observational error at or above this means "not a constraint" -- what a
#: glafic file writes as a sigma of 0 (core.translate.convert.UNUSED_SIGMA).
UNUSED_ERR = 1.0e29


def flux_norm(pred_mag, obs_mag, obs_mag_err) -> float:
    """The free flux normalisation of ``mag_type = 'ratio'``.

    Observed flux ratios ``f`` (any common scale) are compared with ``N * |mu|``
    where ``N`` minimises ``sum(((N * |mu| - |f|) / sigma) ** 2)`` over the rows
    given -- the candidate's MATCHED images -- with a usable error::

        N = sum(w |f| |mu|) / sum(w mu**2),    w = 1 / sigma**2

    Exactly glafic's ``chi2_usemag 0`` (and the block the glafic importer
    used to write). The chi2 it leaves is invariant under a common rescaling
    of the ratios and their errors, so only the ratios matter. ``0.0`` when
    nothing fixes the scale (no usable error, or every ``mu`` is 0).
    """
    mu = np.abs(np.asarray(pred_mag, dtype=float))
    flux = np.abs(np.asarray(obs_mag, dtype=float))
    err = np.asarray(obs_mag_err, dtype=float)
    use = err < UNUSED_ERR
    w = 1.0 / err[use] ** 2
    mu = mu[use]
    den = np.sum(w * mu * mu)
    return float(np.sum(w * flux[use] * mu) / den) if den > 0 else 0.0


def ratio_reference(obs_mag, tol: float = 1.0e-9) -> Optional[int]:
    """Index of the reference image of a flux-ratio list -- the first entry
    whose absolute value is 1 -- or ``None`` when no image is the unit.

    The free normalisation makes the fit independent of which image carries
    the 1, so this only labels the data (validation, run log, figure)."""
    f = np.abs(np.asarray(obs_mag, dtype=float))
    hit = np.flatnonzero(np.abs(f - 1.0) <= tol)
    return int(hit[0]) if hit.size else None


def _block_from_algorithm(a: dict, mode: str, cfg_origin: Optional[str]
                          ) -> tuple[Optional[CodeBlock], str]:
    """The ``Loss`` CodeBlock a config carries (None = native formula) and a
    human-readable origin for the log."""
    from .costfn import is_legacy_source
    blk = a.get("Loss")
    if isinstance(blk, CodeBlock):
        if is_legacy_source(blk.source, mode):
            return None, f"legacy formula ({blk.origin} block is the legacy formula)"
        return blk, blk.origin
    return None, (cfg_origin or "legacy")


def _model_names(cfg: GladeConfig) -> tuple:
    """The block's model-parameter variable names for *cfg* (see
    :func:`core.optimize.costfn.model_var_names`); ``()`` when the config has
    no components (bare test configs)."""
    if not getattr(cfg, "components", None):
        return ()
    from .costfn import model_var_names
    return model_var_names(cfg)


def _xy_indices(spec) -> "tuple[int, int] | None":
    ix = iy = None
    for j, p in enumerate(spec.params):
        if p.name == "x":
            ix = j
        elif p.name == "y":
            iy = j
    if ix is None or iy is None:
        return None
    return ix, iy


def derive_lens_center(cfg: GladeConfig) -> tuple[float, float]:
    """Engine-frame (x, y) of the macro lens, for the central-image rule.

    The first component whose effective role is ``'lens'`` (the ``Nl``/``Ns``
    index suffix when present, else the model's schema category — the same
    resolution as micro_audit's role gate), falling back to the first
    component when nothing is marked as a lens (mark the main halo ``Nl`` when
    a dual-use profile is listed after a perturber). An optimizable
    ``{lo, hi}`` position uses its midpoint; scoring paths that hold the
    concrete scene override this with :func:`scene_lens_center`, so the static
    value only serves scene-less consumers (e.g. the amoeba figure). A shared
    ``{lo, hi}`` variable is dimensionless — its slot's ``unit_scales`` factor
    converts the midpoint to engine units, exactly as scene injection does.
    """
    comps = getattr(cfg, "components", None) or []
    pick = None
    for comp in comps:
        spec = schema.model(comp.type)
        role = comp.category_override or (spec.category if spec else "lens")
        if role == "lens":
            pick = comp
            break
    if pick is None and comps:
        pick = comps[0]
    if pick is None:
        return (0.0, 0.0)
    spec = schema.model(pick.type)
    if spec is None:
        return (0.0, 0.0)
    pos = _xy_indices(spec)
    if pos is None or len(pick.params) <= max(pos):
        return (0.0, 0.0)

    def _num(j: int) -> float:
        v = pick.params[j]
        if isinstance(v, Fixed):
            return float(v.value)
        if isinstance(v, SharedBounds):    # dimensionless: scale like problem.py
            us = getattr(pick, "unit_scales", None)
            factor = float(us[j]) if us is not None and j < len(us) else 1.0
            return 0.5 * (v.lo + v.hi) * factor
        if isinstance(v, Bounds):          # literal bounds: already engine units
            return 0.5 * (v.lo + v.hi)
        if isinstance(v, (int, float)):
            return float(v)
        return 0.0

    return (_num(pos[0]), _num(pos[1]))


def scene_lens_center(scene) -> tuple[float, float]:
    """Engine-frame (x, y) of the macro lens in a CONCRETE scene.

    Same role resolution as :func:`derive_lens_center`, but reads the
    candidate's actual numeric parameters, so an optimizable lens position is
    followed per candidate. Preferred over the config-derived midpoint
    wherever a scene is in hand.
    """
    comps = getattr(scene, "components", None) or []
    pick = None
    for comp in comps:
        spec = schema.model(comp.glafic_type)
        role = getattr(comp, "category_override", None) or (
            spec.category if spec else "lens")
        if role == "lens":
            pick = comp
            break
    if pick is None and comps:
        pick = comps[0]
    if pick is None:
        return (0.0, 0.0)
    spec = schema.model(pick.glafic_type)
    if spec is None:
        return (0.0, 0.0)
    pos = _xy_indices(spec)
    if pos is None or len(pick.params) <= max(pos):
        return (0.0, 0.0)
    return (float(pick.params[pos[0]]), float(pick.params[pos[1]]))


@dataclass
class LossConfig:
    coef_a: float = 4.0       # LOSS_COEF_A : weight on positional chi2
    coef_b: float = 1.0       # LOSS_COEF_B : weight on magnification chi2
    penalty_pl: float = 10000.0  # LOSS_PENALTY_PL : per-image over-tolerance penalty
    # missing_img_penalty : per-missing-image penalty. When > 0 a candidate that
    # forms FEWER images than observed is scored on its available images plus
    # (n_obs - n_pred) * this, instead of being hard-rejected (see
    # objective.point_source_loss). 0.0 keeps the historical hard reject.
    missing_img_penalty: float = 0.0
    # abs_mag : compare magnifications by ABSOLUTE value (parity-insensitive:
    # obs 30 vs model -29 differs by 1, not 59). True is the default — near
    # critical curves the model parity flips easily and a signed comparison
    # punishes an otherwise good match. False restores the signed
    # (parity-sensitive) comparison. Identical whenever the matched signs
    # agree: ||a|-|b|| == |a-b| for same-sign a, b.
    abs_mag: bool = True
    # mag_type : what the observed "magnifications" are (the obs key
    # ``mag_type``). 'abs' = magnifications mu, compared with the model's mu
    # as they are. 'ratio' = flux ratios: every candidate gets one free
    # normalisation N (flux_norm) and N * mu is compared instead, on every
    # rail and inside Loss blocks. Kept OUT of repr: the DE-autosave and MCMC
    # checkpoint fingerprints hash repr(loss_cfg), which must not change for
    # a run written before this field existed (the key itself is hashed with
    # cfg.obs, so switching abs <-> ratio is still a different search).
    mag_type: str = field(default="abs", repr=False)
    # mag_trend_coef : one-sided magnification-trend prior for macro-only fits
    # (V0.7.2). Substructure near an image generically ADDS |mu|, so a model
    # that deliberately omits it should UNDER-predict: each matched image
    # contributes mag_trend_coef * max(0, |mu_pred| - |mu_obs|) — a linear
    # hinge, zero when the prediction leaves headroom for substructure. In the
    # user's signed convention this is "positive image: penalize pred > obs;
    # negative image: penalize pred < obs". 0.0 (the default) is bit-identical
    # to the pre-V0.7.2 loss. fine_tuning keeps the key in round 1 only —
    # rounds 2/3 carry the substructure and must fit magnifications head-on.
    mag_trend_coef: float = 0.0
    # center_image_ignore : the conditional central-image rule (V0.7.3). True
    # (the .dat default, supplied by from_cfg / format.defaults): the predicted
    # image nearest the macro-lens centre is dropped ONLY when its
    # |mu| < ignore_center_mag — a brighter central image counts as a real
    # extra image and the candidate is rejected on the count check, matching
    # the physics ("a 5th image this bright would have been seen").
    # False: the historical unconditional rule — at exactly n_obs + 1 images
    # the lowest-|mu| one is dropped regardless of brightness or position.
    # The DATACLASS default is False so a bare LossConfig() (tests, tools,
    # verify's no-config fallback) stays legacy: only configs built by
    # from_cfg — which also carry a real lens_center_xy — activate the rule.
    center_image_ignore: bool = False
    # ignore_center_mag : |mu| threshold for the central-image drop above.
    ignore_center_mag: float = 0.1
    # ignore_global_mag : drop EVERY predicted image with |mu| below this
    # before any count logic (0.0 = off). Applies to the main finder's image
    # list only — never to the micro-image audit's zoomed cluster roots, whose
    # Sigma|mu| must keep summing arbitrarily faint micro-roots.
    ignore_global_mag: float = 0.0
    # engine-frame macro-lens centre used by center_image_ignore; derived from
    # the config by derive_lens_center(), not a user key.
    lens_center_xy: tuple[float, float] = (0.0, 0.0)
    # V0.8 explicit cost function: the ``Loss`` block (None = the native
    # formula above). Part of repr -> part of the MCMC checkpoint fingerprint.
    loss_block: Optional[CodeBlock] = None
    # where the loss came from, for the run log: 'legacy' | 'legacy-keys' |
    # 'file' | 'preset:<name>' | ...
    loss_origin: str = "legacy"
    # V0.8 model-parameter variables: the names a block may use for the
    # candidate's own parameters (costfn.model_var_names(cfg)), paired with
    # the Scene each rail passes to ml_loss. Derived from the config, so kept
    # out of repr (the MCMC checkpoint fingerprint hashes repr(loss_cfg) and
    # must not change for a chain written before this field existed).
    model_names: tuple = field(default=(), repr=False, compare=False)
    # compiled-function cache (never pickled; rebuilt lazily per process)
    _fn: Any = field(default=None, init=False, repr=False, compare=False)
    _model_names_set: Any = field(default=None, init=False, repr=False, compare=False)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fn"] = None
        return state

    def loss_fn(self):
        """The compiled user loss, or None on the native path."""
        blk = self.loss_block
        if blk is None:
            return None
        fn = self._fn
        if fn is None or fn.source != blk.source or fn.name != blk.name:
            from .costfn import compile_block
            fn = compile_block(blk)
            self._fn = fn
        return fn

    def _model_set(self) -> frozenset:
        st = self._model_names_set
        if st is None:
            from .costfn import model_name_set
            st = self._model_names_set = model_name_set(self.model_names)
        return st

    def wants_model(self, fn=None) -> bool:
        """Whether the compiled block reads any model-parameter variable
        (so callers can skip building a Scene when nothing would use it)."""
        fn = self.loss_fn() if fn is None else fn
        return (fn is not None and bool(self.model_names)
                and bool(fn.needed & self._model_set()))

    def model_vars(self, scene) -> dict:
        """The candidate's model parameters for a block (see
        :func:`core.optimize.costfn.model_vars`); ``{}`` without a scene."""
        if scene is None or not self.model_names:
            return {}
        from .costfn import model_vars
        return model_vars(self.model_names, scene)

    @classmethod
    def from_cfg(cls, cfg: GladeConfig) -> "LossConfig":
        a = cfg.algorithm
        block, origin = _block_from_algorithm(a, "point",
                                              getattr(cfg, "loss_origin", None))
        return cls(
            coef_a=float(a.get("LOSS_COEF_A", 4.0)),
            coef_b=float(a.get("LOSS_COEF_B", 1.0)),
            penalty_pl=float(a.get("LOSS_PENALTY_PL", 10000.0)),
            missing_img_penalty=float(a.get("missing_img_penalty", 0.0)),
            abs_mag=bool(a.get("abs_mag", True)),
            # an invalid value is an ERROR in the validator; fall back here so
            # that building the config for the report never raises
            mag_type=schema.normalize_mag_type(
                (getattr(cfg, "obs", None) or {}).get("mag_type")) or "abs",
            mag_trend_coef=float(a.get("mag_trend_coef", 0.0)),
            center_image_ignore=bool(a.get("center_image_ignore", True)),
            ignore_center_mag=float(a.get("ignore_center_mag", 0.1)),
            ignore_global_mag=float(a.get("ignore_global_mag", 0.0)),
            lens_center_xy=derive_lens_center(cfg),
            loss_block=block,
            loss_origin=origin,
            model_names=_model_names(cfg),
        )


@dataclass
class ExtendLossConfig:
    """Per-component weights for the extended-source weighted loss.

    The loss is ``Σ w_k · chi2_k`` over glafic's c2calc components. With every
    weight at 1.0 the loss is exactly glafic's ``c2calc``; the legacy point-only
    behaviour corresponds to ``w_pos, w_flux`` non-zero and the rest zero.
    """

    w_pos: float = 1.0     # W_POS   : image-position chi2
    w_flux: float = 1.0    # W_FLUX  : flux / magnitude chi2
    w_td: float = 1.0      # W_TD    : time-delay chi2
    w_ext: float = 1.0     # W_EXT   : extended-source pixel chi2
    w_prior: float = 1.0   # W_PRIOR : all parameter priors (point + ext + lens + map)
    # missing_img_penalty : per-missing-image penalty for the extend path. When
    # > 0 and the SN point source forms FEWER images than observed, glafic's flat
    # chi2pen_nimg reject is replaced by the still-valid extended-pixel + prior
    # chi2 plus (n_obs - n_pred) * this (see extend.ExtendObjective.evaluate_one).
    missing_img_penalty: float = 0.0
    # V0.8 explicit cost function over the c2calc components (None = the
    # W_* weighted sum below)
    loss_block: Optional[CodeBlock] = None
    loss_origin: str = "legacy"
    model_names: tuple = field(default=(), repr=False, compare=False)
    _fn: Any = field(default=None, init=False, repr=False, compare=False)
    _model_names_set: Any = field(default=None, init=False, repr=False, compare=False)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fn"] = None
        return state

    def loss_fn(self):
        blk = self.loss_block
        if blk is None:
            return None
        fn = self._fn
        if fn is None or fn.source != blk.source or fn.name != blk.name:
            from .costfn import compile_block
            fn = compile_block(blk)
            self._fn = fn
        return fn

    def _model_set(self) -> frozenset:
        st = self._model_names_set
        if st is None:
            from .costfn import model_name_set
            st = self._model_names_set = model_name_set(self.model_names)
        return st

    def wants_model(self, fn=None) -> bool:
        """Whether the compiled block reads any model-parameter variable
        (so callers can skip building a Scene when nothing would use it)."""
        fn = self.loss_fn() if fn is None else fn
        return (fn is not None and bool(self.model_names)
                and bool(fn.needed & self._model_set()))

    def model_vars(self, scene) -> dict:
        """The candidate's model parameters for a block (see
        :func:`core.optimize.costfn.model_vars`); ``{}`` without a scene."""
        if scene is None or not self.model_names:
            return {}
        from .costfn import model_vars
        return model_vars(self.model_names, scene)

    @classmethod
    def from_cfg(cls, cfg: GladeConfig) -> "ExtendLossConfig":
        a = cfg.algorithm
        block, origin = _block_from_algorithm(a, "extend",
                                              getattr(cfg, "loss_origin", None))
        return cls(
            w_pos=float(a.get("W_POS", 1.0)),
            w_flux=float(a.get("W_FLUX", 1.0)),
            w_td=float(a.get("W_TD", 1.0)),
            w_ext=float(a.get("W_EXT", 1.0)),
            w_prior=float(a.get("W_PRIOR", 1.0)),
            missing_img_penalty=float(a.get("missing_img_penalty", 0.0)),
            loss_block=block,
            loss_origin=origin,
            model_names=_model_names(cfg),
        )

    def combine(self, comp, n_missing: int = 0, scene=None) -> float:
        """Weight a c2calc_each tuple [pos,flux,td,prior_pt,pixel,prior_ext,
        prior_lens,penalty] into a scalar loss. The penalty term (physical-range
        violation) is always added unweighted. With a ``Loss`` block the block
        is evaluated over the same components instead; *scene* (the
        candidate's) feeds its model-parameter variables."""
        fn = self.loss_fn() if self.loss_block is not None else None
        if fn is not None:
            from .costfn import extend_env
            model = self.model_vars(scene) if self.wants_model(fn) else None
            return fn.safe_call(extend_env(self, comp, n_missing, model=model))
        pos, flux, td, prior_pt, pixel, prior_ext, prior_lens, penalty = comp
        return (self.w_pos * pos + self.w_flux * flux + self.w_td * td
                + self.w_ext * pixel
                + self.w_prior * (prior_pt + prior_ext + prior_lens)
                + penalty)

    def combine_missing(self, comp, n_missing: int, scene=None) -> float:
        """The graded under-imaged branch (``missing_img_penalty > 0`` and the
        SN forms fewer images than observed): glafic's nimg-poisoned point
        components (pos, flux, td, prior_pt) and the range penalty are
        meaningless there and count as 0; the caller adds
        ``n_missing * missing_img_penalty``."""
        pos, flux, td, prior_pt, pixel, prior_ext, prior_lens, penalty = comp
        if self.loss_block is None:
            return self.w_ext * pixel + self.w_prior * (prior_ext + prior_lens)
        return self.combine((0.0, 0.0, 0.0, 0.0, pixel, prior_ext, prior_lens, 0.0),
                            n_missing, scene=scene)


def ml_loss(delta_pos_mas: np.ndarray,
            pred_mag: np.ndarray,
            obs_mag: np.ndarray,
            obs_mag_err: np.ndarray,
            obs_pos_sigma_mas: np.ndarray,
            cfg: LossConfig,
            pred_pos=None, obs=None, obs_idx=None, scene=None) -> float:
    """The point-source loss of one candidate's matched images.

    Row ``i`` of every array is observed image ``obs_idx[i]`` (ascending; the
    identity when ``obs_idx`` is None). ``pred_pos`` (matched predicted
    positions, obs frame), ``obs`` (the ObsData), ``obs_idx`` and ``scene``
    (the candidate's Scene, for its model-parameter variables) only feed the
    building blocks of a user ``Loss`` block; the native formula ignores
    them, so legacy callers can keep the 6-argument form.
    """
    fn = cfg.loss_fn() if getattr(cfg, "loss_block", None) is not None else None
    if fn is not None:
        from .costfn import point_env
        model = cfg.model_vars(scene) if cfg.wants_model(fn) else None
        env = point_env(cfg, delta_pos_mas, pred_mag, obs_mag, obs_mag_err,
                        obs_pos_sigma_mas, pred_pos=pred_pos, obs=obs,
                        obs_idx=obs_idx, per_image=fn.wants_per_image,
                        model=model)
        return fn.safe_call(env)

    delta = np.asarray(delta_pos_mas, dtype=float)
    sigma = np.asarray(obs_pos_sigma_mas, dtype=float)

    chi2_pos = float(np.sum((delta / sigma) ** 2))
    # the model magnifications as they are compared with the data: mu itself,
    # or N * mu when the data are flux ratios (still signed at this point)
    pred_cmp = np.asarray(pred_mag, dtype=float)
    obs_m = np.asarray(obs_mag, dtype=float)
    if getattr(cfg, "mag_type", "abs") == "ratio":
        pred_cmp = pred_cmp * flux_norm(pred_cmp, obs_m, obs_mag_err)
    pred = pred_cmp
    if cfg.abs_mag:
        # parity-insensitive: |mu| only (obs 30 vs model -29 -> 1, not 59)
        pred = np.abs(pred)
        obs_m = np.abs(obs_m)
    chi2_mag = float(np.sum(((pred - obs_m) / obs_mag_err) ** 2))
    over = delta > sigma
    penalty = float(np.sum(cfg.penalty_pl * delta[over])) if np.any(over) else 0.0

    # one-sided trend prior: |mu| headroom for substructure, always computed
    # from the RAW (signed) inputs so it is independent of abs_mag
    trend = 0.0
    if cfg.mag_trend_coef > 0.0:
        excess = (np.abs(pred_cmp)
                  - np.abs(np.asarray(obs_mag, dtype=float)))
        trend = cfg.mag_trend_coef * float(np.sum(np.maximum(0.0, excess)))

    return cfg.coef_a * chi2_pos + cfg.coef_b * chi2_mag + penalty + trend
