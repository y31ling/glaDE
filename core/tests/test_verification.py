"""Small, reproducible point-source verification fixtures, no run tree needed."""
import json

import pytest

from core.format.config import GladeConfig
from core.format.values import Bounds, CodeBlock, Component, Fixed
from core.optimize.problem import OptProblem
from core.optimize.verification import CandidateVerifier, Verification


QUAD = [(-.25, 0., -10.), (0., .25, 8.), (.25, 0., -6.), (0., -.25, 4.)]


class Field:
    """A solver returning either static roots or a grid-dependent field."""

    def __init__(self, roots):
        self.roots = roots

    def compute_images(self, scene):
        return self.roots(scene) if callable(self.roots) else self.roots


def problem(*, compact=False, loss="Loss = chi2_pos + chi2_mag"):
    cfg = GladeConfig(
        source={"source_x": Bounds(-.1, .1)},
        obs={"obs_positions_mas_list": [[-250, 0], [0, 250], [250, 0], [0, -250]],
             "obs_magnifications_list": [10., 8., 6., 4.],
             "obs_mag_errors_list": [1.] * 4, "obs_pos_sigma_mas_list": [1.] * 4},
        algorithm={"Loss": CodeBlock(loss + "\n"), "missing_img_penalty": 1e7,
                   "ignore_center_mag": .4, "ignore_global_mag": .1})
    cfg.components.append(Component("sie1", "sie", Fixed(.216),
                                    list(map(Fixed, [180, 0, 0, .1, 0, 0, 0])),
                                    category_override="lens", index=1))
    if compact:
        cfg.components.append(Component("point1", "point", Fixed(.216),
                                        list(map(Fixed, [3.5e5, .004, -.25])),
                                        category_override="substructure", index=2))
    return OptProblem(cfg)


def test_all_four_parities_recorded_even_for_rejected_nine_image_model():
    roots = [(x, y, abs(mu)) for x, y, mu in QUAD]
    v = CandidateVerifier(problem(), Field(roots))
    assert v.verify([0.]).valid  # parity is a diagnostic, never a universal veto
    roots += [(.01, .01, .1982), (.13, .12, -14.65), (.14, .12, -6.14),
              (.13, .15, -6.98), (-.13, .18, -38.1)]
    assert not v.coarse([0.])
    result = v.verify([0.])
    assert not result.valid and result.status == "extra_images"
    assert result.parity == "++++" and len(result.images) == 9
    assert len(result.extra_images) == 4


def test_report_cut_equality_and_historical_center_limit_are_explicit():
    p = problem()
    roots = QUAD + [(0., 0., .4), (-.1, .1, -.1)]
    report = CandidateVerifier(p, Field(roots)).verify([0.])
    assert report.valid and report.q == report.loss == 0.
    assert len(report.warnings) == 2
    for rows in report.cross_check["cut_sensitivity"].values():
        assert [row["visible"] for row in rows] == [5, 4]
    assert not CandidateVerifier(p, Field(roots), inclusive=False).verify([0.]).valid
    engine = Field(QUAD + [(0., 0., .999618)])
    assert CandidateVerifier(p, engine, ignore_center_mag=1.).verify([0.]).valid
    assert not CandidateVerifier(p, engine).verify([0.]).valid
    assert p.cfg.algorithm["ignore_center_mag"] == .4


def test_faint_center_does_not_give_another_image_a_second_center_exemption():
    hidden = (0., 0., .03)
    extra = (.1, 0., -.15)
    result = CandidateVerifier(problem(), Field(QUAD + [hidden, extra])).verify([0.])
    assert result.status == "extra_images" and result.center_image == hidden
    assert result.extra_images == [extra]


def test_missing_image_penalty_does_not_certify_a_partial_model():
    v = CandidateVerifier(problem(), Field(QUAD[:-1]))
    assert v.coarse([0.])
    result = v.verify([0.])
    assert not result.valid and result.status == "missing_images"
    data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert data["q"] is None and not data["valid"]
    assert v.verify([.2]).status == "physical_invalid"
    assert not Verification.invalid("physical_invalid", "circle").valid


def test_coarse_failures_are_inconclusive_and_reference_errors_are_explicit():
    def fail(scene):
        raise RuntimeError("solver failed")

    v = CandidateVerifier(problem(), Field(fail))
    assert v.coarse([0.]) and v.verify([0.]).status == "unverified"
    v = CandidateVerifier(problem(), Field(QUAD + [(0., 0., float("nan"))]))
    assert v.coarse([0.]) and v.verify([0.]).status == "unstable"
    v = CandidateVerifier(problem(loss="Loss = INVALID"), Field(QUAD))
    assert v.verify([0.]).status == "invalid_loss"


def test_grid_sensitive_branch_is_not_certified():
    field = Field(lambda s: QUAD + ([(.15, .12, -10)] if s.maxlev > 6 else []))
    v = CandidateVerifier(problem(), field, grid_check=True)
    result = v.verify([0.])
    assert not result.valid and result.status == "unstable"
    assert result.cross_check["fine"]["status"] == "extra_images"


def test_signed_primary_and_centroid_use_consistent_coordinates_in_custom_loss():
    p = problem(compact=True, loss="Loss = chi2_mag + abs(delta_x[3]) + delta_pos[3]")
    primary = QUAD[:-1] + [(0., -.25, -4.)]
    faint = (.006, -.25, .09972655)
    field = Field(primary + [(0., 0., .399111)])
    v = CandidateVerifier(p, field, zoom_solver=lambda *_: primary + [faint, faint])
    result = v.verify([0.])
    assert result.valid and result.parity == "-+--"
    assert result.loss == 0
    assert any("unusual quad parity" in message for message in result.warnings)
    for threshold in ("ignore_center_mag", "ignore_global_mag"):
        assert sum(threshold in message for message in result.warnings) == 1
    row = result.per_image[3]
    assert row["mu_single"] == -4. and row["n_micro"] == 2
    assert row["sum_abs_mu"] == pytest.approx(4.09972655)
    dx = 6 * faint[2] / row["sum_abs_mu"]
    assert row["centroid"][0] * 1000 == pytest.approx(dx)
    assert result.blended_loss == pytest.approx(faint[2] ** 2 + 2 * dx)
    assert result.blended_q == pytest.approx(dx)
    json.dumps(result.to_dict(), allow_nan=False)


def test_lost_microimages_invalidate_an_apparently_good_fit():
    p = problem(compact=True)
    # The closely spaced images are opposite-parity roots. A repeated root
    # in a second zoom must not be counted twice.
    cluster = [(0., -.25, -9.094541), (1e-8, -.25, 16.16067),
               (-.0018, -.249, 15.78977), (-.0007, -.251, -.1792199)]
    field = Field(QUAD[:3] + cluster[:1])
    v = CandidateVerifier(p, field, zoom_solver=lambda *_: QUAD[:3] + cluster)
    assert v.coarse([0.])
    result = v.verify([0.])
    assert not result.valid and result.status == "extra_images"
    assert result.per_image[3]["n_micro"] == 4
    assert result.per_image[3]["sum_abs_mu"] == pytest.approx(41.2242, abs=.0001)
    assert result.per_image[3]["mu_single"] == pytest.approx(-9.094541)
    assert result.blended_chi2 > result.chi2
    failed = CandidateVerifier(p, field, zoom_solver=lambda *_: None).verify([0.])
    assert failed.status == "unverified" and not failed.valid


def test_ratio_q_and_loss_use_the_same_normalisation():
    p = problem()
    p.cfg.obs["mag_type"] = "ratio"
    result = CandidateVerifier(p, Field([(x, y, 2 * mu) for x, y, mu in QUAD])).verify([0.])
    assert result.valid and result.loss == result.q == 0.


def test_q_is_a_maximum_of_radial_and_absolute_flux_residuals():
    roots = [(-.247, .004, -12.)] + QUAD[1:]
    result = CandidateVerifier(problem(), Field(roots)).verify([0.])
    assert result.valid and result.q == pytest.approx(5.)
    assert result.chi2 == pytest.approx(29.)
    assert result.loss == pytest.approx(result.chi2)


def _fold_field(gap, *, broken=False):
    """Every point is an image, except in a patch with a fold at x = 0.11.

    There the source lies `gap` arcsec outside the caustic (inside for a
    negative gap). broken=True makes the solver fail next to the start point.
    """
    from contextlib import contextmanager

    @contextmanager
    def field(scene):
        def calc(z, x, y, **_):
            if max(abs(x - .11), abs(y - .13)) > .01:
                return x - scene.source_x, y - scene.source_y, 0., 0., 0., 0., 1., 0.
            if broken and x != .110001:
                return (float("nan"),) * 8
            u = x - .11
            return (x - scene.source_x - gap - .5 * u * u, y - scene.source_y, 0.,
                    .5 * (1. - u), .5 * (1. - u), 0., u, 0.)
        yield calc
    return field


def _beside_a_fold(monkeypatch, gap, **kw):
    from core.optimize import zoom
    monkeypatch.setattr(zoom, "_field", _fold_field(gap, **kw))
    v = CandidateVerifier(problem(), independent=False)
    # Even a tiny source-plane residual can imply a large image correction.
    monkeypatch.setattr(v, "_solve", lambda _: QUAD + [(.110001, .13, 1.e6)])
    return v, v.verify([0.])


def test_image_that_does_not_exist_leaves_a_valid_ill_conditioned_model(monkeypatch):
    v, result = _beside_a_fold(monkeypatch, 2.e-9)
    assert result.valid and result.images == QUAD and not result.extra_images
    rejected, = result.cross_check["root_check"]["rejected"]
    assert rejected["image"] == (.110001, .13, 1.e6) and rejected["step_arcsec"] > 1.e-7
    assert rejected["outcome"] == "caustic"
    assert result.ill_conditioned and result.caustic_arcsec == pytest.approx(2.e-9)
    assert sum("ill-conditioned" in message for message in result.warnings) == 1
    assert v.coarse([0.]) and v.coarse([0.], require_all=True)
    data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert data["valid"] and data["ill_conditioned"]
    assert result.describe() == "valid, ill-conditioned"
    # The label says how the images were obtained, not that they are wrong.
    plain = CandidateVerifier(problem(), Field(QUAD)).verify([0.])
    assert not plain.ill_conditioned and not plain.to_dict()["ill_conditioned"]


def test_inexact_root_between_two_real_images_yields_both(monkeypatch):
    v, result = _beside_a_fold(monkeypatch, -2.e-9)
    assert result.status == "extra_images" and not result.ill_conditioned
    half, mu = 4.e-9 ** .5, 4.e-9 ** -.5
    assert [r[0] - .11 for r in sorted(result.extra_images)] == pytest.approx([-half, half], abs=1.e-9)
    assert [r[2] for r in sorted(result.extra_images)] == pytest.approx([-mu, mu], rel=1.e-3)
    row, = result.cross_check["root_check"]["rejected"]
    assert row["outcome"] == "image" and sorted(row["exact"]) == sorted(result.extra_images)
    assert not v.coarse([0.]) and not v.coarse([0.], require_all=True)


def test_undecided_root_is_not_an_extra_bright_image(monkeypatch):
    v, result = _beside_a_fold(monkeypatch, 2.e-9, broken=True)
    assert result.status == "unstable" and not result.valid
    assert not result.extra_images and result.images == QUAD
    row, = result.cross_check["root_check"]["rejected"]
    assert row["outcome"] == "unresolved"
    assert v.coarse([0.])       # only a full check may reject it


def test_optional_gpu_zoom_corrects_roots_in_the_cpu_field():
    from core.optimize.zoom import _polish_root
    scene = problem().make_scene([.01])

    def calc(z, x, y, **_):
        return 0., 0., 0., 0., 0., 0., 1., 0.

    root = _polish_root(calc, scene, [.01001, scene.source_y, 1.], .00025)
    assert root == pytest.approx([.01, scene.source_y, 1.])
    with pytest.raises(FloatingPointError):
        _polish_root(calc, scene, [.01001, scene.source_y, -1.], .00025)
    with pytest.raises(ValueError, match="built-in"):
        CandidateVerifier(problem(), Field(QUAD), gpu_zoom=True)


# Regressions with the real engine on invented lenses. MACRO and SOURCE are the
# model behind core/examples/quad14.dat, and QUAD14 lists its images.
MACRO = [("sers", (6e10, -.015, .02, .18, 38., .42, 2.4)),
         ("sers", (3e10, -.03, .005, .46, 31., 1.15, 1.)),
         ("anfw", (8e12, -.01, .01, .35, 52., 9.))]
SOURCE = (.03, -.02)
QUAD14 = [(-490.63, -861.66, 5.177), (602.17, -603.42, -4.76),
          (809.71, 583.43, 5.035), (-570.3, 524.27, -2.756)]


def _lens(rows, source, images, points=(), half=1.6):
    """A fixed lens. images are (x, y) in mas and mu, observed to 2 mas and 5%."""
    pytest.importorskip("glafic")
    cfg = GladeConfig(
        source={"source_x": source[0], "source_y": source[1]},
        redshifts={"source_z": 1.5},
        obs={"obs_positions_mas_list": [list(row[:2]) for row in images],
             "obs_magnifications_list": [row[2] for row in images],
             "obs_mag_errors_list": [.05 * abs(row[2]) for row in images],
             "obs_pos_sigma_mas_list": [2.] * len(images)},
        algorithm={"Loss": CodeBlock("Loss = chi2_pos + chi2_mag\n"),
                   "ignore_center_mag": .4, "ignore_global_mag": .1})
    cfg.grid.update(xmin=-half, ymin=-half, xmax=half, ymax=half)
    for i, (name, params) in enumerate([*rows, *(("point", p) for p in points)], 1):
        cfg.components.append(Component(f"{name}{i}", name, Fixed(.4), list(map(Fixed, params)),
                                        index=i, category_override="substructure" if i > len(rows)
                                        else "lens"))
    return OptProblem(cfg)


def test_glafic_perfect_matches_do_not_hide_five_extra_images():
    # Two merging galaxies with nine images. The four observed ones are its
    # four bright minima, so every local score is excellent.
    rows = [("sie", (216.967, -.396, 0., .516, 116.828, 0., 0.)),
            ("sie", (193.405, .325, -.087, .599, 31.665, 0., 0.))]
    seen = [(-299., -1502., 3.75), (-1218., 900., 13.26), (425., 1395., 20.39),
            (1419., -315., 33.95)]
    v = CandidateVerifier(_lens(rows, (-.053, -.022), seen, half=2.), independent=False)
    assert not v.coarse([])
    bad = v.verify([])
    assert bad.status == "extra_images" and bad.parity == "++++"
    assert len(bad.images) == 9 and len(bad.extra_images) == 5 and bad.q < 3.
    assert "5 extra images" in bad.describe()
    good = CandidateVerifier(_lens(MACRO, SOURCE, QUAD14), independent=False).verify([])
    assert good.valid and good.parity == "+-+-" and good.loss < 1.e-3
    assert good.visible_images == good.expected_images == 4 and len(good.images) == 5


def test_glafic_central_image_is_judged_at_the_configured_cut():
    def model(core):
        lens = [("sie", (230., .01, -.02, .3, 40., core, 0.))]
        images = {.18: [(-506.6, -657.5, 6.046), (412.6, -634.4, -4.899),
                        (760.3, 439.2, 4.828), (-445.3, 432.5, -3.534)],
                  .235: [(-459.6, -610.6, 6.475), (363.2, -571., -5.521),
                         (710.9, 404.5, 5.042), (-377.4, 358.8, -4.196)]}[core]
        return _lens(lens, (.05, -.03), images)

    ok = CandidateVerifier(model(.18), independent=False).verify([])
    assert ok.valid and .3 < ok.center_image[2] < .4
    bright = model(.235)
    new = CandidateVerifier(bright, independent=False).verify([])
    assert new.status == "extra_images" and new.extra_images == [new.center_image]
    old = CandidateVerifier(bright, ignore_center_mag=1.2, independent=False).verify([])
    assert old.valid and .9 < old.center_image[2] < 1.2


def test_glafic_three_point_masses_retain_nominal_and_blended_scores():
    from core.verify import find_glafic_bin
    model = _lens(MACRO, SOURCE, QUAD14, [(6e5, -.50104, -.85386), (3e6, .585, -.585),
                                          (4e6, -.55, .5)])
    has_binary = bool(find_glafic_bin())
    r = CandidateVerifier(model, independent=has_binary).verify([])
    assert r.valid, r.to_dict()
    assert r.loss == pytest.approx(12.3132, abs=.001)
    if has_binary:
        assert r.glafic_loss == pytest.approx(12.3051, abs=.001)
    # The point mass beside image 1 casts a second image just below the cut.
    # It adds to the light of that image, but does not count as another one.
    assert r.blended_loss == pytest.approx(11.5056, abs=.001)
    assert r.per_image[0]["n_micro"] == 2
    assert r.per_image[0]["mu_single"] == pytest.approx(4.8835, abs=.001)
    assert r.per_image[0]["sum_abs_mu"] == pytest.approx(4.9723, abs=.001)
    assert sum(abs(mu) < .1 for *_, mu in r.images) == 4


def test_glafic_point_mass_on_an_image_hides_flux_from_the_input_grid():
    # The observations are what the input grid finds: one root per image and a
    # perfect Loss. At higher resolution the first image has four roots.
    seen = [(-485.84, -864.83, 4.015), *QUAD14[1:]]
    r = CandidateVerifier(_lens(MACRO, SOURCE, seen, [(1e6, -.48914, -.86116)]),
                          independent=False).verify([])
    assert r.status == "extra_images", r.to_dict()
    assert r.cross_check["input_grid"]["count_ok"]
    assert r.cross_check["input_grid"]["loss"] < .001
    assert r.cross_check["input_grid"]["mu_single"][0] == pytest.approx(4.015, abs=.001)
    assert r.per_image[0]["n_micro"] == 4
    assert r.per_image[0]["sum_abs_mu"] == pytest.approx(10.482, abs=.001)
    assert r.blended_loss > 1000.
