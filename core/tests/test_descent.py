"""The search minimizes the Loss written in the .dat, whatever its form.

A point mass has two images with |mu1| - |mu2| = 1. If the observed values
violate this by d, the best trade-off between them has a closed form, also for
weights, tiers and hinges. No glafic binding is needed.
"""
import numpy as np
import pytest

import glade
from core.optimize.verification import CandidateVerifier

pytest.importorskip("torch")

from core.optimize.descent import descend, settle  # noqa: E402
from core.optimize.local_loss import LocalLoss  # noqa: E402
from core.optimize.polish import refine_local  # noqa: E402
from core.optimize.research import active_bounds, seed_vector  # noqa: E402
from core.tests.test_local import _double  # noqa: E402

PLAIN = "Loss = chi2_pos + chi2_mag"
WEIGHTED = "Loss = 0.1*chi2_pos + chi2_mag_img1 + 0.25*chi2_mag_img2"
TIERED = "Loss = chi2_pos + chi2_mag_img2\nif chi2_mag_img1 > 4:\n    Loss += 40"
HINGED = "Loss = chi2_pos + chi2_mag_img2 + 30*max(0., chi2_mag_img1**.5 - 1)"
ERRORS = .1, .2         # of the two fluxes


def context(loss, offset=0., constraints=()):
    """The analytic double, with the first flux shifted by offset."""
    cfg, x, _, mu = _double()
    cfg.obs["obs_magnifications_list"] = [mu[0] + offset, mu[1]]
    glade.set_loss(cfg, loss)
    return glade.SearchContext(glade.OptProblem(cfg), constraints=constraints, use_loss=True), x


def start(x):
    return x + [2e-4, -3e-4, .001, 0., 0.]


# --- the Loss itself --------------------------------------------------------

def test_weights_are_read_from_the_block():
    loss = context(PLAIN)[0].loss
    assert loss.plain and loss.direct and loss.sensitive
    loss = context(WEIGHTED)[0].loss
    np.testing.assert_array_equal(loss.pos_weights, [.1, .1])
    np.testing.assert_array_equal(loss.mag_weights, [1., .25])
    assert loss.direct and not loss.plain
    for text in (TIERED, HINGED):
        loss = context(text)[0].loss
        assert not loss.quadratic and loss.sensitive
        assert np.all(loss.pos_weights > 0) and np.all(loss.mag_weights > 0)
    assert not context("Loss = (source_x - .01)**2")[0].loss.sensitive


def test_limits_are_read_from_the_block():
    ctx, x = context("r2 = pm_x**2 + pm_y**2\n" + PLAIN + "\nif r2 > 0.01**2:\n    Loss = INVALID")
    loss = ctx.loss
    assert loss.quadratic and loss.uses_model and not loss.direct
    assert [ctx.problem.dims[i].label for i in loss.dims] == ["pm.x", "pm.y"]
    np.testing.assert_allclose(loss.margins(x), [1.])
    np.testing.assert_allclose(loss.margins(x + [0, 0, 0, .02, 0]), [-3.])
    # Beyond the limit a population still sees how far away it is.
    near, far = loss.parameter_costs(np.array([x + [0, 0, 0, .012, 0], x + [0, 0, 0, .02, 0]]))
    assert 0. < near < far < 1e15
    # A batch without a single solved model is scored too.
    assert loss.scores(np.empty((0, 2, 2)), np.empty((0, 2)), np.empty((0, len(x)))).shape == (0,)
    # A condition on the images is no limit on the parameters.
    ctx, _ = context(PLAIN + "\nif delta_pos[0] > 5:\n    Loss = INVALID")
    assert ctx.loss.limits is None and not ctx.loss.quadratic


@pytest.mark.parametrize("text", [
    PLAIN, WEIGHTED, HINGED, WEIGHTED + "\nLoss += 20*(source_x - .02)**2/.01**2 + (pm_mass/1e9 - 1)**2"])
def test_scores_and_slopes_match_the_configured_loss(text):
    ctx, x = context(text, .35)
    x = start(x)
    b = ctx.single.branch(x)
    f, dt, dm, dx = ctx.loss.gradient(b.theta, b.mu, x)
    assert f == ctx.loss.value(b.theta, b.mu, x) == pytest.approx(ctx.scores(x, "loss")[0], rel=1e-9)
    slope = np.einsum("ij,ijk->k", dt, b.dtheta) + dm @ b.dmu + dx
    step = 1e-6 * np.diff(ctx.bounds, axis=1).ravel()
    for i, h in enumerate(np.diag(step)):
        fd = (ctx.scores(x + h, "loss")[0] - ctx.scores(x - h, "loss")[0]) / (2 * h[i])
        assert slope[i] == pytest.approx(fd, rel=1e-4, abs=1e-4 * np.abs(slope * step).max() / step[i])


def test_global_proposals_carry_the_weights():
    ctx, x = context(WEIGHTED, .5)
    r, ok = ctx.local.evaluate_batch(x[None])
    w = np.r_[np.repeat(ctx.loss.pos_weights, 2), ctx.loss.mag_weights]
    assert ok[0]
    assert ctx.scores(x, "loss")[0] == pytest.approx(w @ r[0]**2)
    plain = glade.SearchContext(ctx.problem)
    assert plain.loss is None and plain.scores(x, "loss")[0] == pytest.approx(r[0] @ r[0])
    # An error of the first flux weighs four times as much as in the second.
    for inverse in (True, False):
        def proxy(evaluator):
            return evaluator.evaluate_fast(x[None], inverse=inverse, fit_source=False)[0][0]

        first, even = proxy(ctx.local), proxy(plain.local)
        assert first == pytest.approx(even)
        ctx.local.set_weights(ctx.loss.pos_weights, np.array([.25, 1.]))
        assert proxy(ctx.local) == pytest.approx(first / 4)
        ctx.local.set_weights(ctx.loss.pos_weights, ctx.loss.mag_weights)


# --- local descent ----------------------------------------------------------

@pytest.mark.parametrize("weights", [(1., 1.), (1., .25), (.1, 1.)])
def test_every_local_method_finds_the_weighted_optimum(weights):
    d = .5
    ctx, x = context(f"Loss = 0.1*chi2_pos + {weights[0]}*chi2_mag_img1 + {weights[1]}*chi2_mag_img2", d)
    best = d**2 / sum(s**2 / w for s, w in zip(ERRORS, weights))
    for method in ("auto", "descent", "trf", "slsqp", "augmented"):
        fit = refine_local(ctx, start(x), method=method, maxiter=200)
        assert fit.score == pytest.approx(best, rel=1e-6), method
        assert ctx.scores(fit.x, "loss")[0] == pytest.approx(fit.score, rel=1e-6)
    assert refine_local(ctx, start(x)).method == "descent"


@pytest.mark.parametrize("text", [
    TIERED, HINGED, PLAIN + "\nif pm_x**2 + pm_y**2 < 0.004**2:\n    Loss = INVALID"])
def test_fits_without_derivatives_keep_the_configured_loss(text):
    ctx, x = context(text, .35)
    x = start(x)
    x[3] += .006        # outside the excluded disk
    fit = refine_local(ctx, x, autodiff=False)
    assert fit.method == "powell"
    assert fit.score <= ctx.scores(x, "loss")[0] < 1e15
    np.testing.assert_allclose(fit.score, ctx.scores(fit.x, "loss")[0])
    with pytest.raises(ValueError, match="weighted"):
        refine_local(ctx, x, autodiff=False, center=(0., 0., .01))
    assert refine_local(*context(WEIGHTED, .35), autodiff=False).method == "trf"


def test_descent_respects_limits_constraints_and_pins():
    disc = PLAIN + "\nif pm_x**2 + pm_y**2 < 0.004**2:\n    Loss = INVALID"
    ctx, x = context(disc)
    # The exact fit is inside the forbidden disc. Start there and leave it.
    fit = descend(ctx, x, maxiter=200)
    assert fit.success and fit.score == pytest.approx(19.7716, abs=.001)
    assert np.hypot(*fit.x[3:]) == pytest.approx(.004, abs=1e-8)
    assert ctx.loss.margins(fit.x)[0] >= -1e-9
    # The same cut as a Python constraint gives the same model.
    other, _ = context(PLAIN, constraints=[lambda p: (p["pm.x"]**2 + p["pm.y"]**2) / .004**2 - 1.])
    again = descend(other, x, maxiter=200)
    assert again.score == pytest.approx(fit.score, abs=1e-4) and other.allowed(again.x)
    pinned = descend(ctx, x, maxiter=200, fixed={3: .005})
    assert pinned.x[3] == .005 and pinned.score > fit.score
    with pytest.raises(ValueError, match="weighted"):
        refine_local(context(TIERED)[0], x, method="trf")


@pytest.mark.parametrize("text, best", [(TIERED, 2.25), (HINGED, 4.)])
def test_edges_of_tiers_and_hinges_are_reached(text, best):
    # d = 0.5. The first flux may be off by 0.2 (tier) or 0.1 (hinge) for free,
    # the rest falls on the second: ((0.5 - 0.2)/0.2)**2 or ((0.5 - 0.1)/0.2)**2.
    ctx, x = context(text, .5)
    first = descend(ctx, start(x), maxiter=200)
    fit = settle(ctx, first.x, seed=1)
    assert best - 1e-6 < fit.score < best + .002
    assert fit.score <= first.score
    again = settle(ctx, first.x, seed=1)
    np.testing.assert_array_equal(again.x, fit.x)


# --- the whole search -------------------------------------------------------

class PointLens:
    """Exact images of one point mass, plus optional false ones."""
    name = "point"

    def __init__(self, problem, extra=None):
        self.extra = extra
        self.calls = 0

    def compute_images(self, scene):
        from core.micro_audit import Distances, theta_e_point_arcsec
        self.calls += 1
        mass, x, y = scene.components[0].params[:3]
        dis = Distances.build(scene.omega, scene.lam, scene.weos,
                              scene.components[0].z, scene.source_z)
        re = theta_e_point_arcsec(mass, dis)
        beta = np.array([scene.source_x - x, scene.source_y - y])
        b = np.linalg.norm(beta)
        out = []
        for s in (1., -1.):
            r = (b + s * np.sqrt(b*b + 4 * re*re)) / 2
            px, py = r * beta / b + [x, y]
            out.append((px, py, 1. / (1. - (re / r)**4)))
        if self.extra is not None and self.extra(scene):
            out.append((.3, .3, 1.))
        return out


@pytest.fixture
def exact(monkeypatch):
    """Full checks by the exact point lens, proposals by the usual evaluator."""
    real = CandidateVerifier.__init__
    engine = PointLens(None)

    def init(self, problem, backend="cpu", **kw):
        kw.pop("gpu_zoom", None)
        real(self, problem, engine, **kw)

    monkeypatch.setattr(CandidateVerifier, "__init__", init)
    return engine


def run(cfg, x, **options):
    return glade.optimize(cfg, algorithm="hybrid", backend="cpu", seeds=[x],
                          options=dict(budget=0, **options))


def test_the_best_model_is_refined_until_it_settles(exact):
    ctx, x = context(WEIGHTED, .5)
    best = .25 / (.01 + .16)
    x = x + [.004, -.003, .02, .001, -.002]
    short = run(ctx.problem.cfg, x, deep_steps=1, leader_rounds=0)
    assert short.verification.valid and short.loss > 1.01 * best
    r = run(ctx.problem.cfg, x, deep_steps=1)
    assert r.verification.valid and r.metrics["leader_rounds"] > 1
    assert r.loss < short.loss
    r = run(ctx.problem.cfg, x, deep_steps=25)
    assert r.loss == pytest.approx(best, rel=1e-4)


def test_refinement_never_returns_a_model_with_extra_images(exact):
    ctx, x = context(WEIGHTED, .5)
    x = x + [.004, -.003, .02, .001, -.002]
    clean = run(ctx.problem.cfg, x, deep_steps=25)
    limit = .5 * (x[2] + clean.x[2])
    # A third image appears on the way to the optimum.
    exact.extra = lambda scene: np.log10(scene.components[0].params[0]) < limit
    r = run(ctx.problem.cfg, x, deep_steps=25)
    assert r.verification.valid and r.x[2] >= limit
    assert clean.loss < r.loss < ctx.scores(x, "loss")[0]


@pytest.mark.parametrize("text, best", [(WEIGHTED, .25 / .17), (TIERED, 2.25), (HINGED, 4.)])
def test_search_from_scratch_ranks_by_the_configured_loss(exact, text, best):
    ctx, _ = context(text, .5)
    ctx.problem.cfg.algorithm["CMAES_POPSIZE"] = 16
    r = glade.optimize(ctx.problem.cfg, algorithm="hybrid", backend="cpu",
                       options=dict(budget=320, alignment_starts=16, chains=2, seed=3))
    assert r.verification.valid and r.loss == pytest.approx(best, abs=.003)
    assert r.loss == r.verification.loss and r.algorithm == "HYBRID"


def test_a_local_loss_needs_only_the_problem():
    ctx, x = context(WEIGHTED, .5)
    loss = LocalLoss(ctx.problem)
    b = ctx.single.branch(x)
    assert loss.value(b.theta, b.mu, x) == pytest.approx(25.)
    assert "0.1*chi2_pos + [1, 0.25]*chi2_mag" in loss.describe()


# --- the end of an angle's box is no wall ------------------------------------

QUAD = """
omega = 0.3
lambda_cosmo = 0.7
weos = -1.0
hubble = 0.7
source_z = 1.5
lens_z = 0.5
xmin = -3.0
ymin = -3.0
xmax = 3.0
ymax = 3.0
pix_ext = 0.05
pix_poi = 0.2
maxlev = 5
source_x = {-0.3, 0.3}
source_y = {-0.3, 0.3}
center_offset_x = 0
center_offset_y = 0
obs_x_flip = False
obs_positions_mas_list = [[-821.12399697, 397.24686542], [-98.92691699, 839.39773672], [993.53957543, 190.20414002], [-139.95360796, -674.62175621]]
obs_pos_sigma_mas_list = [2., 2., 2., 2.]
obs_magnifications_list = [4.88566520, 4.06471661, 3.35915303, 1.77207502]
obs_mag_errors_list = [.2, .2, .2, .2]
'sie1': (1l, 'sie', lens_z, {150, 300}, 0., 0., {0.05, 0.6}, %s, 0.0)
'pert1': (2l, 'pert', lens_z, source_z, 0., 0., {0.001, 0.2}, {0, 180}, 0., 0.)
######
%s
######
"""
TURNED = {"source_x": .05, "source_y": .08, "sie1.sigma": 230., "sie1.e": .3, "sie1.pa": 6.,
          "pert1.gamma": .05, "pert1.theta_gamma": 176.}


def quad(pa="{0, 180}", loss=PLAIN, **options):
    """A SIE at pa = 172 with a shear at 4 degrees, and a start on the other side of 0."""
    cfg, issues = glade.lint_text(QUAD % (pa, loss), with_defaults=True)
    assert not glade.has_errors(issues), issues
    p = glade.build_problem(cfg)
    options.setdefault("use_loss", True)
    return glade.SearchContext(p, **options), seed_vector(p, TURNED)


def turning(ctx):
    return [d.label for d, t in zip(ctx.problem.dims, ctx.periodic) if t]


@pytest.mark.parametrize("method, target", [
    ("descent", "loss"), ("trf", "loss"), ("slsqp", "loss"), ("slsqp", "q"), ("gn", "loss")])
def test_every_local_method_turns_through_the_end_of_the_box(method, target):
    ctx, x = quad(use_loss=method == "descent")
    fit = refine_local(ctx, x, method=method, target=target, maxiter=60)
    values = ctx.problem.decode(fit.x)
    assert fit.score < 1e-2 and np.all((fit.x >= ctx.bounds[:, 0]) & (fit.x <= ctx.bounds[:, 1]))
    assert values["sie1.pa"] == pytest.approx(172., abs=.05)
    assert values["pert1.theta_gamma"] == pytest.approx(4., abs=.05)


def test_only_full_turns_have_no_wall():
    ctx, x = quad()
    assert turning(ctx) == ["sie1.pa", "pert1.theta_gamma"]
    np.testing.assert_allclose(ctx.into_box(x + 0.)[4], 6.)
    y = x.copy()
    y[4] = -8.
    assert ctx.into_box(y)[4] == 172.
    y[4] = 0.
    assert not active_bounds(ctx.problem, y)
    # A narrower range is a choice of the user, and so is a Loss that names the angle.
    ctx, x = quad("{0, 90}")
    assert turning(ctx) == ["pert1.theta_gamma"]
    fit = descend(ctx, x)
    assert fit.x[4] == pytest.approx(0., abs=1e-6) and fit.score > 100.
    assert turning(quad(loss=PLAIN + " + ((sie1_pa - 10)/5)**2")[0]) == ["pert1.theta_gamma"]
    limit = glade.ParameterRange("sie1.pa", upper=90.)
    assert turning(quad(constraints=[limit])[0]) == ["pert1.theta_gamma"]


def test_linear_images_follow_an_angle_across_the_end():
    ctx, x = quad(loss=TIERED)
    fit = settle(ctx, refine_local(ctx, x, maxiter=60).x)
    assert fit.score < 1e-4 and fit.x[4] == pytest.approx(172., abs=.05)


# --- an optimum on the edge of a tier ----------------------------------------

def test_margin_keeps_the_checked_images_on_the_same_side():
    ctx, x = context(TIERED, .3)
    end = settle(ctx, start(x)).x
    b = ctx.single.branch(end)
    r = ctx.loss.residuals(b.theta, b.mu)[4:]
    assert r[0]**2 == pytest.approx(4., abs=1e-3)       # right on the edge of the tier

    def further(mu):
        """What another solver may find: every flux .003 standard errors further off."""
        return mu + np.sign(mu) * np.sign(r) * .003 * np.array(ERRORS)

    assert ctx.loss.value(b.theta, further(b.mu), end) > 40.
    # That difference no longer matters once the search keeps its distance.
    images = [(*t, m) for t, m in zip(b.theta, further(b.mu))][::-1]
    gap = ctx.loss.disagreement(b.theta, b.mu, images)
    assert gap == pytest.approx(.003) and ctx.loss.disagreement(b.theta, b.mu, []) == 0.
    fit = settle(ctx, end, loss=ctx.loss.guarded(3 * gap))
    b = ctx.single.branch(fit.x)
    here, there = (ctx.loss.value(b.theta, mu, fit.x) for mu in (b.mu, further(b.mu)))
    assert here < there < fit.score < 5.
    # A smooth Loss has no edge.
    plain = context(PLAIN, .3)[0].loss
    assert plain.guarded(.009) is plain and ctx.loss.guard == 0.
