"""Fits that have to avoid additional images.

An isothermal ellipsoid has four images while the source is inside its inner
caustic, and two outside. Here two images are observed, and they come from a
model 3 mas inside. The best model with exactly two images then lies directly
at the caustic. With a core there is also a central image, which has to stay
below its cut.
"""
import numpy as np
import pytest

import glade
from core.format import lint_text

pytest.importorskip("torch")
pytest.importorskip("glafic")

from core.optimize.descent import _FOLD_MARGIN, descend  # noqa: E402

LENS = """
source_z = 1.0
lens_z = 0.3
pix_ext = 0.02
pix_poi = 0.1
maxlev = 5
xmin, ymin = -2.0, -2.0
xmax, ymax = 2.0, 2.0
obs_positions_mas_list = {pos}
obs_magnifications_list = {mu}
obs_mag_errors_list = {err}
obs_pos_sigma_mas_list = {sigma}
obs_x_flip = False
center_offset_x = 0.0
center_offset_y = 0.0
center_image_ignore = True
ignore_center_mag = 0.1
ignore_global_mag = 0.05
source_x = {{-0.3,0.3}}
source_y = {{-0.3,0.3}}
'sie': (1, 'sie', lens_z, {{200,300}}, 0.0, 0.0, {{0.05,0.6}}, {{0.0,90.0}}, {core})
"""
INSIDE = np.array([.08, .05, np.log10(250.), .3, 20.])      # a model with four images
# Starts: the distance of the source from the caustic, then a change of the lens.
STARTS = ((3e-3, [0., 0., 0., 0., 0.]), (3e-3, [0., 0., .0017, .01, 1.]),
          (3e-3, [0., 0., -.0017, -.02, 3.]), (5e-6, [0., 0., 0., 0., 0.]))


def configure(rows, core="0.0"):
    rows = np.asarray(rows)
    cfg, issues = lint_text(LENS.format(pos=(1e3 * rows[:, :2]).tolist(), mu=rows[:, 2].tolist(),
                                        err=(.1 * np.abs(rows[:, 2])).tolist(),
                                        sigma=[3.] * len(rows), core=core))
    assert not glade.has_errors(issues)
    glade.set_loss(cfg, "Loss = chi2_pos + chi2_mag")
    return cfg


def context(rows, **kw):
    return glade.SearchContext(glade.build_problem(configure(rows, **kw)), "cpu", use_loss=True)


def shifted(ctx, x, pair, distance):
    """The same lens, with the source at this distance from the caustic of a pair."""
    y = np.array(x, dtype=float)
    for _ in range(4):
        _, now, slope = ctx.single.fold(y, pair)
        y[:2] += (distance - now) * slope[:2] / np.sum(slope[:2]**2)
    return y


@pytest.fixture(scope="module")
def lens():
    ctx = context([[1., 0., 5.], [-1., 0., 5.]])
    found, _ = ctx.verifier.visible(INSIDE)
    assert len(found) == 4
    plus, minus = ([r[:2] for r in found if sign * r[2] > 0] for sign in (1, -1))
    return ctx, [[p, m] for p in plus for m in minus]


def observe(lens, k):
    """The two images that stay, and the pair that appears inside the caustic."""
    ctx, pairs = lens
    truth = shifted(ctx, INSIDE, pairs[k], -3e-3)
    x, y = ctx.single.fold(truth, pairs[k])[0]
    images = sorted(ctx.verifier.visible(truth)[0], key=lambda r: np.hypot(r[0] - x, r[1] - y))
    assert len(images) == 4
    return images[2:], pairs[k]


@pytest.mark.parametrize("k", range(4))
def test_distance_to_the_caustic_of_a_pair(lens, k):
    ctx, pairs = lens
    position, distance, slope = ctx.single.fold(INSIDE, pairs[k])
    assert distance < 0. and np.linalg.norm(slope[:2]) == pytest.approx(1.)
    numeric = []
    for i, step in enumerate(1e-5 * np.diff(ctx.bounds, axis=1).ravel()):
        up, down = (ctx.single.fold(INSIDE + s * step * np.eye(5)[i], position)[1] for s in (1, -1))
        numeric.append((up - down) / (2 * step))
    np.testing.assert_allclose(slope, numeric, rtol=1e-5, atol=1e-8)
    for d, count in ((1e-3, 2), (-1e-3, 4)):
        assert len(ctx.verifier.visible(shifted(ctx, INSIDE, pairs[k], d))[0]) == count


@pytest.mark.parametrize("k", range(4))
def test_fit_moves_along_the_caustic(lens, k):
    seen, pair = observe(lens, k)
    ctx = context(seen)
    coarse, visible, ends = ctx.verifier.coarse, ctx.verifier.visible, []
    for (distance, step), count in zip(STARTS, (2, 4, 2, 2)):
        x = shifted(ctx, INSIDE, pair, distance) + step
        assert len(visible(x)[0]) == count      # the second start is inside already
        fit = descend(ctx, x, maxiter=200, check=coarse, images=visible)
        fold, = fit.folds
        assert fit.success and fold(fit.x)[1] == pytest.approx(_FOLD_MARGIN, rel=.11)
        checked = ctx.verify(fit.x)
        assert checked.valid and checked.loss == pytest.approx(fit.score, rel=1e-6)
        ends.append(fit.score)
        # Without the constraint the fit has to stop somewhere in front of it.
        assert descend(ctx, x, maxiter=200, check=coarse).score > 1.5 * fit.score
    assert np.ptp(ends) < .01 * max(ends)
    free = descend(ctx, x, maxiter=200)
    assert free.score < 1e-6 and ctx.verify(free.x).status == "extra_images"


def test_search_repairs_a_model_with_an_additional_pair(lens):
    seen, pair = observe(lens, 0)
    ctx = context(seen)
    start = shifted(ctx, INSIDE, pair, 3e-3)
    best = descend(ctx, start, maxiter=200, check=ctx.verifier.coarse, images=ctx.verifier.visible)
    bad = start + STARTS[1][1]
    assert ctx.verify(bad).status == "extra_images"
    result = glade.optimize(configure(seen), seeds=[bad], backend="cpu", options={"budget": 0})
    assert result.verification.valid
    assert result.loss == pytest.approx(best.score, rel=.01)


def test_central_image_that_brightens_on_the_way():
    """The true core gives a central image of 0.18, above the cut of 0.1."""
    truth = np.append(INSIDE, .165)
    images, center = context([[1., 0., 5.], [-1., 0., 5.]], core="{0.01,0.4}").verifier.visible(truth)
    assert len(images) == 5 and center[2] == pytest.approx(.183, abs=.001)
    ctx, ends = context([r for r in images if r != center], core="{0.01,0.4}"), []
    coarse, visible = ctx.verifier.coarse, ctx.verifier.visible
    for step, count in (([0., 0., 0., 0., 0., -.035], 4), ([.002, -.002, 0., .01, 1., -.03], 5)):
        x = truth + step
        assert len(visible(x)[0]) == count      # the second start is too bright already
        fit = descend(ctx, x, maxiter=200, check=coarse, images=visible)
        checked = ctx.verify(fit.x)
        assert fit.success and not fit.folds and checked.valid
        assert checked.center_image[2] == pytest.approx(.1, rel=1e-3)
        ends.append(fit.score)
        assert descend(ctx, x, maxiter=200, check=coarse).score > 10. * fit.score
    # The same result as with a central image that is known from the start.
    known = descend(ctx, x, maxiter=200, center=ctx.verify(x).center_image)
    assert ends == pytest.approx([known.score] * 2, rel=1e-6)


def test_full_check_beside_a_caustic(lens):
    """glafic lists images there that do not exist. They do not count.

    The first three models were once rejected. The executable and the library
    stopped at different false images (21), or the search for the closest point
    of the caustic ended early (8 and 138).
    """
    seen, pair = observe(lens, 1)
    ctx, labels = context(seen), set()

    def check(seed, distance):
        x = INSIDE + np.random.default_rng(seed).normal(size=5) * [0., 0., .001, .01, 1.]
        return ctx.verify(shifted(ctx, x, pair, distance))

    for seed, distance in [(21, 1e-5), (8, 5e-5), (138, 5e-5),
                           *((s, d) for s in range(4) for d in (5e-6, 2e-5, 1e-4))]:
        checked = check(seed, distance)
        assert checked.valid, (seed, distance, checked.describe(), checked.warnings)
        labels.add(checked.describe())
    assert labels == {"valid", "valid, ill-conditioned"}
    for seed in range(4):
        checked = check(seed, -1e-5)
        assert checked.status == "extra_images" and len(checked.extra_images) == 2
