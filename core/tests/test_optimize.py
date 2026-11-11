"""Tests for the backend-agnostic DE-core.

Uses a small analytic FakeBackend so the optimizer / problem-building / matching /
loss pipeline is exercised end-to-end without the glafic or torch engines.

    python -m pytest core/tests/test_optimize.py
    python core/tests/test_optimize.py
"""
from __future__ import annotations

import math
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.format import lint_text  # noqa: E402
from core.format.values import Bounds  # noqa: E402
from core.optimize import OptProblem, build_obs, optimize  # noqa: E402
from core.optimize.objective import INVALID_LOSS  # noqa: E402


TEST_CFG = """
omega = 0.3
lambda_cosmo = 0.7
weos = -1.0
hubble = 0.7
xmin, ymin = -0.5, -0.5
xmax, ymax = 0.5, 0.5
pix_ext = 0.01
pix_poi = 0.2
maxlev = 5
source_z = 0.409
lens_z = 0.216
source_x = {-0.1, 0.1}
source_y = 0.024
obs_positions_mas_list = [[-266.0, 0.4], [118.8, -221.9], [238.3, 227.3], [-126.2, 319.7]]
obs_magnifications_list = [-35.6, 15.7, -7.5, 9.1]
obs_mag_errors_list = [2.1, 1.3, 1.0, 1.1]
obs_pos_sigma_mas_list = [0.41, 0.86, 2.23, 3.11]
center_offset_x = 0.0
center_offset_y = 0.0
obs_x_flip = False
'point1': (1, 'point', lens_z, {1e5, 1e7}, {-0.30, -0.20}, {-0.05, 0.05})
"""

TRUTH = {"source_x": 0.03, "point_x": -0.25, "point_y": 0.0, "log_mass": 6.0}


class FakeBackend:
    """Separable synthetic model: each optimizable dim controls one residual,
    so the global optimum sits exactly at TRUTH with loss 0."""

    name = "fake"

    def __init__(self, obs_positions, obs_mags):
        self.obs = np.asarray(obs_positions, dtype=float)
        self.mags = np.asarray(obs_mags, dtype=float)

    def compute_images(self, scene):
        comp = scene.components[0]
        mass, px, py = comp.params[0], comp.params[1], comp.params[2]
        d_src = scene.source_x - TRUTH["source_x"]
        d_px = px - TRUTH["point_x"]
        d_py = py - TRUTH["point_y"]
        d_m = math.log10(max(mass, 1e-30)) - TRUTH["log_mass"]

        rx = [d_src, d_px, 0.0, 0.0]
        ry = [0.0, 0.0, d_py, 0.0]
        images = []
        for i, (ox, oy) in enumerate(self.obs):
            images.append((ox + rx[i], oy + ry[i], self.mags[i] + d_m))
        return images


def _cfg():
    cfg, issues = lint_text(TEST_CFG, backend="cpu", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    return cfg


# --------------------------------------------------------------------------- #
# problem building
# --------------------------------------------------------------------------- #

def test_problem_dims_and_log_bounds():
    p = OptProblem(_cfg())
    labels = [d.label for d in p.dims]
    assert labels == ["source_x", "point1.mass", "point1.x", "point1.y"]
    # mass dim is log10
    mass_dim = p.dims[1]
    assert mass_dim.log is True
    assert math.isclose(mass_dim.lo, 5.0) and math.isclose(mass_dim.hi, 7.0)
    # linear dims keep raw bounds
    assert p.dims[0].log is False and p.dims[0].lo == -0.1 and p.dims[0].hi == 0.1


def test_abs_mag_loss_convention():
    """abs_mag=True (default) compares |mu|: obs 30 vs model -29 differs by 1,
    not 59; abs_mag=False restores the signed comparison. Same-sign pairs are
    identical either way."""
    from core.optimize.loss import LossConfig, ml_loss
    delta = np.array([0.0])
    sigma = np.array([1.0])
    err = np.array([1.0])
    obs_mag = np.array([30.0])
    pred_mag = np.array([-29.0])

    cfg_abs = LossConfig(coef_a=1.0, coef_b=1.0)
    assert cfg_abs.abs_mag is True                       # the default
    assert math.isclose(ml_loss(delta, pred_mag, obs_mag, err, sigma, cfg_abs),
                        1.0)                              # (|−29|−|30|)² = 1
    cfg_sgn = LossConfig(coef_a=1.0, coef_b=1.0, abs_mag=False)
    assert math.isclose(ml_loss(delta, pred_mag, obs_mag, err, sigma, cfg_sgn),
                        59.0 ** 2)                        # (−29−30)² = 3481
    # same-sign pair: identical under both conventions
    both = np.array([-35.6]), np.array([-33.6])
    a = ml_loss(delta, both[1], both[0], err, sigma, cfg_abs)
    b = ml_loss(delta, both[1], both[0], err, sigma, cfg_sgn)
    assert math.isclose(a, b) and math.isclose(a, 4.0)
    # .dat plumbing
    cfg, _ = lint_text(TEST_CFG + "abs_mag = False\n", backend="cpu",
                       with_defaults=True)
    assert LossConfig.from_cfg(cfg).abs_mag is False
    cfg2, _ = lint_text(TEST_CFG, backend="cpu", with_defaults=True)
    assert LossConfig.from_cfg(cfg2).abs_mag is True


def test_mag_trend_coef():
    """One-sided |mu| headroom prior (V0.7.2): positive image penalizes
    pred > obs, negative image penalizes pred < obs (signed) — both are
    coef * max(0, |pred| - |obs|) per matched image; independent of abs_mag;
    default 0 is bit-identical to the pre-V0.7.2 loss."""
    from core.format.diagnostics import ERROR
    from core.optimize.loss import LossConfig, ml_loss
    delta = np.array([0.0, 0.0])
    sigma = np.array([1.0, 1.0])
    err = np.array([1.0, 1.0])
    obs_mag = np.array([9.1, -35.6])       # one positive, one negative image
    base_cfg = LossConfig(coef_a=1.0, coef_b=1.0)
    trend_cfg = LossConfig(coef_a=1.0, coef_b=1.0, mag_trend_coef=2.0)

    # under-prediction on both parities: zero trend penalty
    under = np.array([8.0, -30.0])         # |8| < 9.1, |-30| < 35.6
    assert math.isclose(ml_loss(delta, under, obs_mag, err, sigma, trend_cfg),
                        ml_loss(delta, under, obs_mag, err, sigma, base_cfg))
    # over-prediction: 2.0 * ((12 - 9.1) + (40 - 35.6))
    over = np.array([12.0, -40.0])
    assert math.isclose(
        ml_loss(delta, over, obs_mag, err, sigma, trend_cfg)
        - ml_loss(delta, over, obs_mag, err, sigma, base_cfg),
        2.0 * ((12.0 - 9.1) + (40.0 - 35.6)))
    # the trend term is the same under the signed comparison
    sgn_cfg = LossConfig(coef_a=1.0, coef_b=1.0, abs_mag=False,
                         mag_trend_coef=2.0)
    sgn_base = LossConfig(coef_a=1.0, coef_b=1.0, abs_mag=False)
    assert math.isclose(
        ml_loss(delta, over, obs_mag, err, sigma, sgn_cfg)
        - ml_loss(delta, over, obs_mag, err, sigma, sgn_base),
        2.0 * ((12.0 - 9.1) + (40.0 - 35.6)))

    # .dat plumbing incl. the UPPER alias
    cfg, _ = lint_text(TEST_CFG + "mag_trend_coef = 0.5\n", backend="cpu",
                       with_defaults=True)
    assert LossConfig.from_cfg(cfg).mag_trend_coef == 0.5
    cfg2, _ = lint_text(TEST_CFG + "MAG_TREND_COEF = 0.25\n", backend="cpu",
                        with_defaults=True)
    assert LossConfig.from_cfg(cfg2).mag_trend_coef == 0.25
    assert LossConfig.from_cfg(cfg2).coef_a == 4.0   # default untouched
    # a negative coefficient would reward over-prediction: hard ERROR
    _, issues = lint_text(TEST_CFG + "mag_trend_coef = -1\n", backend="cpu",
                          with_defaults=True)
    assert any(i.severity == ERROR and i.code == "bad_mag_trend_coef"
               for i in issues), issues
    # reserved-name collision (pre-V0.7.2 .dat used the name as its own
    # constant referenced from a component): resolves, but WARNS that the
    # same assignment now configures the algorithm key
    coll = (TEST_CFG.replace(
        "'point1': (1, 'point', lens_z, {1e5, 1e7}, {-0.30, -0.20}, {-0.05, 0.05})",
        "mag_trend_coef = 118.0\n"
        "'point1': (1, 'point', lens_z, mag_trend_coef, {-0.30, -0.20}, "
        "{-0.05, 0.05})"))
    cfg3, issues3 = lint_text(coll, backend="cpu", with_defaults=True)
    assert any(i.code == "reserved_key_ref" for i in issues3), issues3
    assert cfg3.components[0].params[0].value == 118.0     # still resolves
    # ...and the {lo,hi} collision error carries the rename hint
    coll2 = (TEST_CFG.replace(
        "'point1': (1, 'point', lens_z, {1e5, 1e7}, {-0.30, -0.20}, {-0.05, 0.05})",
        "mag_trend_coef = {1e5, 1e7}\n"
        "'point1': (1, 'point', lens_z, mag_trend_coef, {-0.30, -0.20}, "
        "{-0.05, 0.05})"))
    _, issues4 = lint_text(coll2, backend="cpu", with_defaults=True)
    assert any(i.code == "unresolved_ref" and "rename" in i.message
               for i in issues4), issues4


def test_problem_shared_user_variable():
    """A {lo,hi} user variable referenced by several components is ONE search
    dimension; make_scene injects the same fitted value at every site."""
    txt = TEST_CFG.replace(
        "'point1': (1, 'point', lens_z, {1e5, 1e7}, {-0.30, -0.20}, {-0.05, 0.05})",
        "px = {-0.30, -0.20}\n"
        "'point1': (1, 'point', lens_z, {1e5, 1e7}, px, {-0.05, 0.05})\n"
        "'point2': (2, 'point', lens_z, {1e5, 1e7}, px, 0.04)")
    cfg, issues = lint_text(txt, backend="cpu", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    p = OptProblem(cfg)
    labels = [d.label for d in p.dims]
    assert labels == ["source_x", "point1.mass", "px", "point1.y", "point2.mass"]
    k = labels.index("px")
    assert p.dims[k].target == ("var", "px") and p.dims[k].log is False
    cand = [0.03, 6.0, -0.27, 0.0, 5.5]
    scene = p.make_scene(cand)
    assert math.isclose(scene.components[0].params[1], -0.27)
    assert math.isclose(scene.components[1].params[1], -0.27)   # shared
    assert math.isclose(scene.components[1].params[2], 0.04)    # locked
    # a mass-like shared variable searches in log10
    txt2 = txt.replace("px = {-0.30, -0.20}", "px = {1e5, 1e7}") \
              .replace("{1e5, 1e7}, px, {-0.05, 0.05})", "px, -0.25, {-0.05, 0.05})") \
              .replace("{1e5, 1e7}, px, 0.04)", "px, -0.22, 0.04)")
    cfg2, issues2 = lint_text(txt2, backend="cpu", with_defaults=True)
    assert not any(i.is_error for i in issues2), [str(i) for i in issues2]
    p2 = OptProblem(cfg2)
    d = {dd.label: dd for dd in p2.dims}["px"]
    assert d.log is True and math.isclose(d.lo, 5.0) and math.isclose(d.hi, 7.0)
    s2 = p2.make_scene([0.03, 6.0, 0.0])
    assert math.isclose(s2.components[0].params[0], 1e6)
    assert math.isclose(s2.components[1].params[0], 1e6)


def test_make_scene_injects_candidate():
    p = OptProblem(_cfg())
    # candidate order matches dims: [source_x, log_mass, point_x, point_y]
    cand = [0.03, 6.0, -0.25, 0.0]
    scene = p.make_scene(cand)
    assert math.isclose(scene.source_x, 0.03)
    assert math.isclose(scene.source_y, 0.024)   # locked
    comp = scene.components[0]
    assert comp.glafic_type == "point"
    assert math.isclose(comp.params[0], 1e6)      # 10 ** 6
    assert math.isclose(comp.params[1], -0.25)
    assert len(scene.components) == 1


def test_decode_unlogs_mass():
    p = OptProblem(_cfg())
    fitted = p.decode([0.03, 6.0, -0.25, 0.0])
    assert math.isclose(fitted["point1.mass"], 1e6)


# --------------------------------------------------------------------------- #
# objective + optimization
# --------------------------------------------------------------------------- #

def test_objective_zero_at_truth_big_when_invalid():
    from core.optimize.objective import Objective
    from core.optimize.loss import LossConfig
    cfg = _cfg()
    p = OptProblem(cfg)
    obs = build_obs(cfg)
    obj = Objective(p, obs, LossConfig.from_cfg(cfg),
                    FakeBackend(obs.positions, obs.magnifications))
    loss_truth = obj([0.03, 6.0, -0.25, 0.0])
    assert loss_truth < 1e-9
    loss_off = obj([-0.1, 7.0, -0.20, 0.05])
    assert loss_off > loss_truth


def test_optimize_converges_to_truth():
    cfg = _cfg()
    obs = build_obs(cfg)
    backend = FakeBackend(obs.positions, obs.magnifications)
    result = optimize(
        cfg, backend=backend,
        de_overrides={"maxiter": 300, "popsize": 20, "seed": 0,
                      "polish": True, "early_stopping": True,
                      "early_stop_patience": 25},
        record_population=False,
    )
    assert result.loss < 1e-3, f"loss={result.loss}"
    assert abs(result.fitted["source_x"] - 0.03) < 5e-3
    assert abs(result.fitted["point1.x"] - (-0.25)) < 5e-3
    assert abs(result.fitted["point1.y"] - 0.0) < 5e-3
    assert abs(math.log10(result.fitted["point1.mass"]) - 6.0) < 0.1
    # scene reflects the fit
    assert abs(result.scene.source_x - 0.03) < 5e-3


def test_missing_img_penalty_config_plumbing():
    from core.optimize.loss import LossConfig
    # default is present and disabled
    cfg = _cfg()
    assert cfg.get("missing_img_penalty") == 0.0
    assert LossConfig.from_cfg(cfg).missing_img_penalty == 0.0
    # set in the .dat -> classified to the algorithm section and read by LossConfig
    cfg2, issues = lint_text(TEST_CFG + "\nmissing_img_penalty = 250.0\n",
                             backend="cpu", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    assert cfg2.algorithm.get("missing_img_penalty") == 250.0
    assert LossConfig.from_cfg(cfg2).missing_img_penalty == 250.0
    # the UPPER-case alias resolves to the same canonical key
    cfg3, _ = lint_text(TEST_CFG + "\nMISSING_IMG_PENALTY = 7.0\n",
                        backend="cpu", with_defaults=True)
    assert LossConfig.from_cfg(cfg3).missing_img_penalty == 7.0


def test_point_source_loss_missing_penalty():
    from core.optimize.objective import INVALID_LOSS, point_source_loss
    from core.optimize.loss import LossConfig
    from core.optimize.scene import ObsData

    obs = ObsData(
        positions=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        magnifications=np.array([10.0, 10.0, 10.0, 10.0]),
        mag_errors=np.array([1.0, 1.0, 1.0, 1.0]),
        pos_sigma_mas=np.array([1.0, 1.0, 1.0, 1.0]),
        center_offset=(0.0, 0.0),
    )
    full = [(0.0, 0.0, 10.0), (1.0, 0.0, 10.0), (0.0, 1.0, 10.0), (1.0, 1.0, 10.0)]

    # center_image_ignore=False pins the pre-V0.7.3 selection rule this test
    # was written against (an obs image sits exactly on the default lens
    # centre, so the conditional rule would reject the +1 case instead).
    disabled = LossConfig(missing_img_penalty=0.0, center_image_ignore=False)
    enabled = LossConfig(missing_img_penalty=500.0, center_image_ignore=False)

    # exact image count -> ~0 loss whether or not the penalty is on
    assert point_source_loss(full, obs, disabled) < 1e-9
    assert point_source_loss(full, obs, enabled) < 1e-9

    # n_obs + 1 (a faint central image) still drops the lowest-|mag| one -> ~0
    plus1 = full + [(0.5, 0.5, 0.001)]
    assert point_source_loss(plus1, obs, enabled) < 1e-9
    # over-imaged by 2 is rejected even with the penalty (only "fewer" is graded)
    assert point_source_loss(full + [(0.5, 0.5, 0.001), (0.6, 0.6, 0.002)],
                             obs, enabled) >= INVALID_LOSS

    # fewer images: hard reject when disabled, graded when enabled
    three = full[:3]
    assert point_source_loss(three, obs, disabled) >= INVALID_LOSS
    loss3 = point_source_loss(three, obs, enabled)   # 1 missing, base ~0
    loss2 = point_source_loss(full[:2], obs, enabled)
    loss0 = point_source_loss([], obs, enabled)
    assert math.isclose(loss3, 500.0, rel_tol=1e-9)
    assert math.isclose(loss2, 1000.0, rel_tol=1e-9)
    assert math.isclose(loss0, 2000.0, rel_tol=1e-9)
    assert loss3 < loss2 < loss0                      # strictly graded by shortfall


def test_select_images_center_rule():
    from core.optimize.loss import LossConfig
    from core.optimize.matching import select_images

    quad = [(-0.27, 0.0, -35.6), (0.12, -0.22, 15.7),
            (0.24, 0.23, -7.5), (-0.13, 0.32, 9.1)]
    faint_central = (0.01, -0.005, 0.03)
    bright_central = (0.01, -0.005, 0.5)

    # NB: the bare-dataclass default is the LEGACY rule; the .dat default True
    # is applied by LossConfig.from_cfg (see the plumbing test below)
    lc = LossConfig(center_image_ignore=True)   # ignore_center_mag=0.1
    # faint central image (|mu| < 0.1) nearest the lens centre -> dropped
    sel = select_images(quad + [faint_central], 4, cfg=lc)
    assert sel is not None and len(sel) == 4
    assert faint_central not in sel
    # a brighter central image counts as a real 5th image -> rejected
    assert select_images(quad + [bright_central], 4, cfg=lc) is None
    # the threshold is a strict '<': |mu| exactly at 0.1 is kept -> rejected
    assert select_images(quad + [(0.01, -0.005, 0.1)], 4, cfg=lc) is None
    # raising ignore_center_mag forgives the brighter central image
    lc_loose = LossConfig(center_image_ignore=True, ignore_center_mag=0.6)
    sel = select_images(quad + [bright_central], 4, cfg=lc_loose)
    assert sel is not None and bright_central not in sel
    # the rule keys on distance to lens_center_xy, not on faintness: with the
    # centre placed on a bright quad image the faint extra is not the nearest
    # image, so it is kept and the candidate is over-imaged -> rejected
    lc_off = LossConfig(center_image_ignore=True, lens_center_xy=(-0.27, 0.0))
    assert select_images(quad + [faint_central], 4, cfg=lc_off) is None
    # a lens_center= override wins over cfg.lens_center_xy (scene-holding
    # callers pass the candidate's actual lens position)
    sel = select_images(quad + [faint_central], 4, cfg=lc_off,
                        lens_center=(0.0, 0.0))
    assert sel is not None and faint_central not in sel
    # the conditional drop also fires at exactly n_obs images (count logic
    # only runs afterwards): 4 predicted incl. a faint central -> 3 -> reject,
    # unless allow_partial lets the missing-image penalty grade it
    four_with_central = quad[:3] + [faint_central]
    assert select_images(four_with_central, 4, cfg=lc) is None
    sel = select_images(four_with_central, 4, allow_partial=True, cfg=lc)
    assert sel is not None and len(sel) == 3
    # center_image_ignore=False restores the unconditional faintest drop ...
    lc_legacy = LossConfig(center_image_ignore=False)
    sel = select_images(quad + [bright_central], 4, cfg=lc_legacy)
    assert sel is not None and bright_central not in sel
    # ... a bare LossConfig() IS that legacy config (from_cfg supplies the
    # .dat default True) ...
    assert LossConfig().center_image_ignore is False
    sel = select_images(quad + [bright_central], 4, cfg=LossConfig())
    assert sel is not None and bright_central not in sel
    # ... and cfg=None is the pre-V0.7.3 signature -> same legacy drop
    sel = select_images(quad + [bright_central], 4)
    assert sel is not None and bright_central not in sel


def test_select_images_global_mag_filter():
    from core.optimize.loss import LossConfig
    from core.optimize.matching import select_images

    quad = [(-0.27, 0.0, -35.6), (0.12, -0.22, 15.7),
            (0.24, 0.23, -7.5), (-0.13, 0.32, 9.1)]
    # two faint extras AWAY from the centre are removed by the global cut
    extras = [(0.4, 0.4, 0.02), (-0.4, -0.35, -0.04)]
    lc = LossConfig(center_image_ignore=True, ignore_global_mag=0.05)
    sel = select_images(quad + extras, 4, cfg=lc)
    assert sel is not None and len(sel) == 4
    # default 0.0 = off: the same list stays over-imaged by 2 -> rejected
    # (the centre rule may drop at most one image, and none is central here)
    assert select_images(quad + extras, 4,
                         cfg=LossConfig(center_image_ignore=True)) is None
    # the cut is strict '<': an image exactly at the threshold survives (and,
    # being bright and non-central, over-images the candidate)
    sel = select_images(quad + [(0.4, 0.4, 0.05)], 4, cfg=lc)
    assert sel is None
    # a protect zone exempts a below-cut image from the cut (the micro-image
    # guard's seed) only as far as it is NEEDED to reach n_obs (V0.8.3): next
    # to a complete quad it is the perturber's own unobservable secondary
    # image, and is dropped instead of over-imaging the candidate
    faint_seed = (0.4, 0.4, 0.02)
    zone = [(0.4, 0.4, 0.001)]
    sel = select_images(quad + [faint_seed], 4, cfg=lc, protect=zone)
    assert sel is not None and len(sel) == 4 and faint_seed not in sel
    # without the zone the same image is cut -> the quad passes
    sel = select_images(quad + [faint_seed], 4, cfg=lc)
    assert sel is not None and len(sel) == 4
    # ... but where the protected root IS the fourth image it is kept, so that
    # the audit can still measure the cluster it may stand for
    sel = select_images(quad[:3] + [faint_seed], 4, cfg=lc, protect=zone)
    assert sel is not None and len(sel) == 4 and faint_seed in sel
    assert select_images(quad[:3] + [faint_seed], 4, cfg=lc) is None
    # of several protected roots only the faintest surplus ones go
    fainter = (0.4, 0.4005, 0.01)
    sel = select_images(quad[:3] + [faint_seed, fainter], 4, cfg=lc, protect=zone)
    assert sel is not None and faint_seed in sel and fainter not in sel
    # the cut can leave FEWER than n_obs: rejected unless allow_partial
    faint_quad = quad[:3] + [(0.3, -0.3, 0.01)]
    assert select_images(faint_quad, 4, cfg=lc) is None
    sel = select_images(faint_quad, 4, allow_partial=True, cfg=lc)
    assert sel is not None and len(sel) == 3


def test_center_image_keys_config_plumbing():
    from core.optimize.loss import LossConfig, derive_lens_center
    cfg = _cfg()
    lc = LossConfig.from_cfg(cfg)
    assert lc.center_image_ignore is True             # .dat default on
    assert lc.ignore_center_mag == 0.1
    assert lc.ignore_global_mag == 0.0
    # no component is role 'lens' (point = substructure) -> falls back to the
    # first component; optimizable {lo, hi} positions use the midpoint:
    # point1 x {-0.30, -0.20} -> -0.25, y {-0.05, 0.05} -> 0.0
    assert abs(lc.lens_center_xy[0] - (-0.25)) < 1e-12
    assert abs(lc.lens_center_xy[1] - 0.0) < 1e-12
    assert derive_lens_center(cfg) == lc.lens_center_xy

    cfg2, issues = lint_text(
        TEST_CFG + "\ncenter_image_ignore = False\nignore_center_mag = 0.25\n"
        "IGNORE_GLOBAL_MAG = 0.02\n", backend="cpu", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    lc2 = LossConfig.from_cfg(cfg2)
    assert lc2.center_image_ignore is False
    assert lc2.ignore_center_mag == 0.25
    assert lc2.ignore_global_mag == 0.02              # via the UPPER-case alias

    # {lo, hi} / negative values are validation ERRORs, not from_cfg crashes
    _, bad1 = lint_text(TEST_CFG + "\nignore_center_mag = {0.05, 0.2}\n",
                        backend="cpu", with_defaults=True)
    assert any(i.is_error and "ignore_center_mag" in str(i) for i in bad1)
    _, bad2 = lint_text(TEST_CFG + "\nignore_global_mag = -0.3\n",
                        backend="cpu", with_defaults=True)
    assert any(i.is_error and "ignore_global_mag" in str(i) for i in bad2)


def test_derive_lens_center_shared_bounds_unit_scale():
    """A shared {lo, hi} position is dimensionless: its slot's unit_scales
    factor (non-default UnitSetting, e.g. comp_pos in mas) must convert the
    midpoint to engine arcsec, exactly as scene injection does."""
    from core.format.config import GladeConfig
    from core.format.values import Component, Fixed, SharedBounds
    from core.optimize.loss import derive_lens_center

    comp = Component(
        name="sie1", type="sie", z=Fixed(0.216),
        params=[Fixed(200.0), SharedBounds(90.0, 110.0, name="lx"),
                Fixed(0.04)],
        unit_scales=[1.0, 0.001, 1.0])   # x authored in mas
    cfg = GladeConfig()
    cfg.components.append(comp)
    cx, cy = derive_lens_center(cfg)
    assert abs(cx - 0.1) < 1e-12         # 0.5*(90+110) * 0.001, NOT 100.0
    assert abs(cy - 0.04) < 1e-12


def test_point_source_loss_scene_center_override():
    """Scene-holding paths follow the candidate's ACTUAL lens position: an
    off-centre lens with a faint image at ITS centre drops that image even
    though the config-level lens_center_xy points elsewhere."""
    from core.optimize.loss import LossConfig, scene_lens_center
    from core.optimize.objective import INVALID_LOSS, point_source_loss
    from core.optimize.scene import ObsData, Scene, SceneComponent

    obs = ObsData(
        positions=np.array([[-0.07, 0.0], [0.47, 0.0],
                            [0.2, -0.27], [0.2, 0.27]]),
        magnifications=np.array([10.0, 10.0, 10.0, 10.0]),
        mag_errors=np.array([1.0, 1.0, 1.0, 1.0]),
        pos_sigma_mas=np.array([1.0, 1.0, 1.0, 1.0]),
        center_offset=(0.0, 0.0),
    )
    quad = [(-0.07, 0.0, 10.0), (0.47, 0.0, 10.0),
            (0.2, -0.27, 10.0), (0.2, 0.27, 10.0)]
    faint_central = (0.2, 0.01, 0.02)    # at the LENS centre (0.2, 0), not (0,0)
    scene = Scene(omega=0.3, lam=0.7, weos=-1.0, hubble=0.7,
                  xmin=-0.5, ymin=-0.5, xmax=0.5, ymax=0.5,
                  pix_ext=0.01, pix_poi=0.2, maxlev=5,
                  source_z=0.409, source_x=0.0, source_y=0.0,
                  components=[SceneComponent(
                      "sie", 0.216, [200.0, 0.2, 0.0, 0.3, 45.0, 0.0])])
    assert scene_lens_center(scene) == (0.2, 0.0)

    lc = LossConfig(center_image_ignore=True)   # lens_center_xy stays (0, 0)
    # without the scene the config centre (0,0) picks the bright image at
    # (-0.07, 0) -> kept -> over-imaged -> rejected
    assert point_source_loss(quad + [faint_central], obs, lc) >= INVALID_LOSS
    # with the scene the candidate's real centre finds the faint image -> ~0
    assert point_source_loss(quad + [faint_central], obs, lc,
                             scene=scene) < 1e-9


def test_objective_routes_missing_penalty():
    from core.optimize.objective import INVALID_LOSS, Objective
    from core.optimize.loss import LossConfig
    cfg = _cfg()
    p = OptProblem(cfg)
    obs = build_obs(cfg)

    class ShortBackend:
        """Returns the first ``k`` observed images exactly (k < n_obs)."""
        name = "short"

        def __init__(self, k):
            self.k = k

        def compute_images(self, scene):
            return [(obs.positions[i, 0], obs.positions[i, 1],
                     obs.magnifications[i]) for i in range(self.k)]

    cand = [0.03, 6.0, -0.25, 0.0]
    # disabled -> the short candidate is rejected
    obj0 = Objective(p, obs, LossConfig(missing_img_penalty=0.0), ShortBackend(3))
    assert obj0(cand) >= INVALID_LOSS
    # enabled -> graded (1 missing image * penalty, residuals ~0)
    obj1 = Objective(p, obs, LossConfig(missing_img_penalty=1000.0), ShortBackend(3))
    assert math.isclose(obj1(cand), 1000.0, rel_tol=1e-6)


def test_objective_is_picklable_by_name():
    import pickle
    from core.optimize.objective import Objective
    from core.optimize.loss import LossConfig
    cfg = _cfg()
    p = OptProblem(cfg)
    obs = build_obs(cfg)
    obj = Objective(p, obs, LossConfig.from_cfg(cfg), "cpu")  # backend by name
    blob = pickle.dumps(obj)               # must not try to pickle an engine module
    obj2 = pickle.loads(blob)
    assert obj2.backend_name == "cpu"
    assert obj2._backend is None


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #

def _run_all() -> int:
    funcs = sorted((n, f) for n, f in globals().items()
                   if n.startswith("test_") and callable(f))
    failures = 0
    for name, fn in funcs:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            import traceback
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
    print(f"\n{len(funcs) - failures}/{len(funcs)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
