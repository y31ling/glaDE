"""Regression checks for opt-in point-source algorithms and the public facade."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import glade
from core.format import lint_text
from core.optimize.polish import _error_jacobian, refine_local
from core.optimize.research import physical_values, squared_errors


class SampleEngine:
    name = "synthetic"

    def compute_images(self, scene):
        return [(scene.source_x, scene.source_y, 3.)]


def sample():
    cfg, issues = lint_text("""
source_z = 1.0
lens_z = 0.3
source_x = {-0.02,0.02}
source_y = {-0.02,0.02}
center_offset_x = 0
center_offset_y = 0
obs_x_flip = False
obs_positions_mas_list = [[5.,-8.]]
obs_pos_sigma_mas_list = [1]
obs_magnifications_list = [3.]
obs_mag_errors_list = [0.1]
'sie1': (1l, 'sie', lens_z, 200., .002, .001, .2, 45., 0.)
OPTIMIZER = 'hybrid'
Iteration_autosave = 3
CMAES_POPSIZE = 8
######
Loss = chi2_pos + chi2_mag
######
""", backend="cpu", with_defaults=True)
    assert not glade.has_errors(issues), issues
    return cfg


def test_constraint_labels_and_seed_conversion():
    p = glade.build_problem(sample())
    d = {"source_x": .005, "source_y": -.008}
    x = glade.seed_vector(p, d)
    np.testing.assert_array_equal(x, [.005, -.008])
    assert physical_values(p, x)["sie1.x"] == .002
    with pytest.raises(ValueError):
        glade.seed_vector(p, {"source_x": 0.})
    with pytest.raises(ValueError):
        glade.seed_vector(p, [.5, 0.])
    ctx = glade.SearchContext(p, SampleEngine(), constraints=[
        glade.Circle("source_x", "source_y", (0., 0.), .01),
        glade.ParameterRange("sie1.x", lower=.001),
        lambda params: params["source_y"] < 0])
    assert ctx.verify(x).valid
    assert ctx.verify([0., .001]).status == "physical_invalid"
    assert ctx.verify([.015, -.008]).status == "physical_invalid"


def test_hybrid_uses_verified_results_and_resumes(tmp_path):
    cfg = sample()
    kwargs = dict(backend=SampleEngine(), seeds=[[.005, -.008]], options={"budget": 32})
    ck = str(tmp_path / "run.pkl")
    out = glade.optimize(cfg, checkpoint=ck, **kwargs)
    assert out.verification.valid and out.loss == out.archive[0].loss == 0.
    assert out.algorithm == "HYBRID"
    r = glade.optimize(cfg, checkpoint=ck, **kwargs)
    assert r.checkpoint.resumed_iteration == 4
    np.testing.assert_array_equal(r.x, out.x)
    assert r.verification.to_dict() == out.verification.to_dict()
    glade.save_archive(r, tmp_path)
    report = json.loads((tmp_path / "archive.json").read_text())
    assert report["models"][0]["verification"]["parity"] == "+"
    assert (tmp_path / "model_000.dat").is_file()
    with pytest.raises(ValueError, match="checkpoint"):
        glade.optimize(cfg, checkpoint=ck, constraints=[
            glade.ParameterRange("source_x", lower=.019)], **kwargs)


def test_hybrid_interruption_and_resume(tmp_path):
    path = str(tmp_path / "autosave.pkl")
    cfg = sample()
    kw = dict(backend=SampleEngine(), options={"budget": 80, "seed": 11})
    expected = glade.optimize(cfg, **kw)

    def interrupt(it, *_):
        if it == 7:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        glade.optimize(cfg, checkpoint=path, on_iteration=interrupt, **kw)
    result = glade.optimize(cfg, checkpoint=path, **kw)
    assert result.checkpoint.resumed_iteration == 6
    np.testing.assert_array_equal(result.x, expected.x)
    assert result.loss == expected.loss
    assert [m.loss for m in result.archive] == [m.loss for m in expected.archive]


def test_unverified_cannot_win_or_be_exported():
    cfg = sample()
    with pytest.raises(glade.NoVerifiedSolution):
        glade.optimize(cfg, backend=SampleEngine(), constraints=[lambda _: False],
                       options={"budget": 16})


def one_of_two():
    """Two observed images, of which SampleEngine can cast only the first."""
    cfg = sample()
    cfg.obs.update(obs_positions_mas_list=[[5., -8.], [-200., 100.]],
                   obs_magnifications_list=[3., 2.], obs_mag_errors_list=[.1, .1],
                   obs_pos_sigma_mas_list=[1., 1.])
    cfg.algorithm["missing_img_penalty"] = 1e7
    return cfg


def test_closest_candidate_when_no_model_is_valid(tmp_path):
    cfg = one_of_two()
    kw = dict(backend=SampleEngine(), options={"budget": 32, "seed": 5},
              checkpoint=tmp_path / "run.pkl")
    with pytest.warns(RuntimeWarning, match="only 1 of 2 images"):
        r = glade.optimize(cfg, **kw)
    assert r.verification.status == "missing_images" and not r.verification.valid
    assert r.verification.describe() == "only 1 of 2 images"
    assert r.archive == () and r.de.stop_reason == "NoVerifiedModel" and not r.de.converged
    # The images that do exist are fitted, with the penalty of a full-field search.
    np.testing.assert_allclose(r.x, [.005, -.008], atol=2e-4)
    de = glade.optimize(cfg, backend=SampleEngine(), algorithm="de")
    assert r.loss == pytest.approx(1e7, rel=1e-3) and r.loss == pytest.approx(de.loss, rel=1e-3)
    glade.save_archive(r, tmp_path)
    data = json.loads((tmp_path / "archive.json").read_text())
    assert data["models"] == [] and data["closest"]["loss"] == r.loss
    assert data["closest"]["verification"]["status"] == "missing_images"
    text = open(glade.write_glade_output(r, str(tmp_path / "out"))).read()
    assert "# image check: only 1 of 2 images" in text
    with pytest.warns(RuntimeWarning, match="closest candidate"):
        again = glade.optimize(cfg, **kw)
    np.testing.assert_array_equal(again.x, r.x)
    assert again.loss == r.loss and again.metrics == r.metrics


def test_valid_model_wins_over_every_rejected_one(recwarn):
    class Rare(SampleEngine):
        """Both images exist only where the first one fits badly."""

        def compute_images(self, scene):
            images = super().compute_images(scene)
            return images + [(-.2, .1, 2.)] * int(scene.source_x > .015)

    r = glade.optimize(one_of_two(), backend=Rare(), options={"budget": 64, "seed": 5})
    assert r.verification.valid and r.x[0] > .015
    assert r.loss == r.archive[0].loss < 1e7
    assert not [w for w in recwarn if "closest" in str(w.message)]


def test_two_leading_parities_share_the_refinement_places():
    from core.optimize.hybrid import HybridOptions, _Population
    from core.optimize.research import UNSOLVED
    ctx = glade.SearchContext(glade.build_problem(sample()), SampleEngine())
    state = _Population(ctx, HybridOptions(chains=8), 0)
    X = np.random.default_rng(1).uniform(*ctx.bounds.T, (40, 2))
    kinds = np.repeat([0, 1, 2, -1], 10)
    # The second family is far behind now, but only its own descent can tell.
    scores = np.arange(40.) + np.repeat([0., 1e4, 1e5, UNSOLVED], 10)
    picks = state.pick(X, scores, kinds)
    assert [int(np.sum(kinds[picks] == k)) for k in (0, 1, 2, -1)] == [5, 3, 0, 0]
    assert picks == sorted(picks) and picks[0] == 0
    # Without any solved model the order of the scores is all there is.
    assert state.pick(X, scores, np.full(40, -1))[0] == 0
    state.opt = HybridOptions(chains=1)
    assert state.pick(X, scores, kinds) == [0]


def test_optimum_on_a_limit_is_kept():
    """Rounding puts it on either side of the limit, but a limit is strict."""
    pytest.importorskip("torch")
    from core.tests.test_local import _double
    cfg, x, _, _ = _double()
    glade.set_loss(cfg, "Loss = chi2_pos + chi2_mag")
    problem, radius, pins = glade.OptProblem(cfg), 8e-4, {2: 9., 3: 0., 4: 0.}
    ctx = glade.SearchContext(problem, constraints=[
        glade.Circle("source_x", "source_y", (x[0], x[1]), radius)])
    for side, sign in (("lower", -1.), ("upper", 1.)):
        for method in ("slsqp", "augmented"):
            fit = refine_local(ctx, x, target=side, axis="source_x", q_max=2.9, fixed=pins,
                               method=method)
            assert fit.success and ctx.allowed(fit.x)
            assert fit.score == pytest.approx(x[0] + sign * radius, abs=1e-9)
    # The best source lies outside of these discs.
    for angle in np.linspace(0., 6., 7):
        off = 1.2e-3 * np.array([math.cos(angle), math.sin(angle)])
        ctx = glade.SearchContext(problem, use_loss=True, constraints=[
            glade.Circle("source_x", "source_y", tuple(x[:2] + off), radius)])
        for method in ("descent", "slsqp"):
            fit = refine_local(ctx, [*(x[:2] + 1.1 * off), *x[2:]], method=method, fixed=pins)
            assert ctx.allowed(fit.x)
            assert ctx.slack(fit.x)[0] == pytest.approx(0., abs=1e-6)
    # A pinned parameter may lie right on a limit. Nothing has to be kept then.
    ctx = glade.SearchContext(problem, use_loss=True, constraints=[
        glade.ParameterRange("pm.x", upper=0.)])
    for method in ("descent", "slsqp"):
        fit = refine_local(ctx, [*(x[:2] + 1e-3), *x[2:]], method=method, fixed=pins)
        assert fit.success and fit.score < 1e-6 and fit.evaluations < 40


def test_endpoint_far_from_the_seed_keeps_its_central_image():
    """On the way from c = 9 to 1.8 the central image moves out of its first window."""
    pytest.importorskip("torch")
    root = Path(__file__).parents[1] / "examples"
    cfg, _ = glade.load_config([str(root / "quad14.dat")], backend="cpu")
    ctx = glade.SearchContext(glade.build_problem(cfg), constraints=[
        glade.Circle(name + ".x", name + ".y", (-.02, .01), .05) for name in ("sers1", "sers2")])
    fit = refine_local(ctx, glade.read_seed(str(root / "quad14_seed.json")), target="lower",
                       axis="anfw1.c", q_max=2.99, maxiter=150,
                       center=(-.0169618, .0211747, .0020934))
    assert fit.success and fit.score == pytest.approx(1.7816, abs=.02)
    assert ctx.allowed(fit.x) and ctx.scores(fit.x)[0] <= 2.99 + 1e-6


def test_central_image_is_followed_in_steps():
    """Newton only finds a root near its start, and an angle has a short way."""
    from types import SimpleNamespace
    from core.optimize.research import TrackedImage
    seen = []

    class Local:
        def point_branch(self, x, start, *, jac=True):
            seen.append(x.copy())
            here = np.array([.3 * x[0], 0.])
            if x[0] > 2. or np.linalg.norm(here - start) > .05:
                raise ValueError("nonlocal")
            return here, .1, np.array([1., 0.]) if jac else None

    ctx = SimpleNamespace(single=Local(), bounds=np.array([[0., 4.], [0., 180.]]),
                          periodic=np.array([False, True]))
    follow = TrackedImage(ctx, [0., 1.], (0., 0., .1))
    pos, mu, dmu = follow(np.array([1.5, 179.]))
    np.testing.assert_allclose(pos, [.45, 0.])
    assert mu == .1 and list(dmu) == [1., 0.]
    assert list(seen[-1]) == [1.5, 179.] and all(abs(x[1]) <= 1. for x in seen if x[1] != 179.)
    solves = len(seen)
    follow(np.array([1.6, 179.]))       # one step away from the last model
    assert len(seen) == solves + 1
    with pytest.raises(ValueError):
        follow(np.array([3., 1.]))      # this root ends on the way


def test_limits_of_any_size_are_seen_alike():
    # The rounding error of a limit on a mass is about 1e-4 solar masses.
    from core.optimize.research import solver_margins
    bounds, x = np.array([[0., 1.], [-3., 1.], [0., 1.]]), np.array([0., 0., 1.])
    units, margins = solver_margins(
        lambda v: [1e11 * (v[0] - v[1]), v[0] - v[1], v[2] - 1., np.nan], x, bounds, [0, 1])
    assert 1e7 < units[0] < 4e8 and list(units[1:]) == [1., 1., 1.]
    np.testing.assert_array_equal(margins, [1e-9, 1e-9, 0., 0.])
    cut = glade.ParameterRange("m", upper=3e11)
    assert cut({"m": cut.nearest(4e11)}) > 0 and cut.nearest(2e11) == 2e11
    assert cut.nearest(4e11) == pytest.approx(3e11, rel=1e-9)
    assert glade.ParameterRange("m", 2., 2.).nearest(3.) == 2.


def test_epigraph_groups_xy_at_zero():
    n = 3
    rng = np.random.default_rng(45)
    r = rng.normal(size=3*n)
    r[:2] = 0
    J = rng.normal(size=(3*n, 8))
    step = 1e-6
    fd = (squared_errors(r + J.T*step) - squared_errors(r - J.T*step)).T / (2*step)
    np.testing.assert_allclose(_error_jacobian(r, J), fd, atol=1e-8)
    assert np.all(fd[0] == 0)


def test_torch_fits_are_local_and_do_not_open_pinned_slots():
    pytest.importorskip("torch")
    from core.tests.test_local import _double
    cfg, x, _, _ = _double()
    ctx = glade.SearchContext(glade.OptProblem(cfg))
    start = x + [2.e-4, -3.e-4, 0., 0., 0.]
    before = ctx.scores(start)[0]
    for method, target, ad in [("slsqp", "q", True), ("trf", "loss", True),
                                ("trf", "loss", False), ("augmented", "loss", True),
                                ("augmented", "loss", False)]:
        fit = refine_local(ctx, start, method=method, target=target, maxiter=55,
                           fixed={i: x[i] for i in (2, 3, 4)}, autodiff=ad)
        assert math.isfinite(fit.score) and ctx.scores(fit.x)[0] < before
        np.testing.assert_array_equal(fit.x[2:], x[2:])
    with pytest.raises(ValueError, match="pinned"):
        ctx.refine(start, fixed={0: 1.})
    with pytest.raises(ValueError, match="require"):
        ctx.refine(start, method="trf", target="q")


def test_response_map_is_a_proposal_and_respects_box(tmp_path):
    pytest.importorskip("torch")
    from core.tests.test_local import _double
    cfg, x, _, _ = _double()
    before = repr(cfg)
    response = glade.scan_substructure(cfg, x, "pm", grid_size=4, samples=3)
    assert response.grid_count == 16 and response.positions.shape[0] > 16
    assert len(response.scores) == len(response.candidates)
    assert np.isfinite(response.baseline)
    np.testing.assert_allclose(response.scores, (response.position_scores +
                                                  response.flux_scores).sum(1),
                               rtol=1e-7, atol=1e-7)
    bounds = np.array(glade.build_problem(cfg).bounds)
    assert np.all(response.candidates >= bounds[:, 0])
    assert np.all(response.candidates <= bounds[:, 1])
    response.save(tmp_path / "map.npz")
    assert repr(cfg) == before
    with pytest.raises(ValueError, match="no free substructure"):
        glade.scan_substructure(cfg, x, "other")


def test_alignment_is_bounded_and_independent_of_chunking():
    pytest.importorskip("torch")
    from core.tests.test_local import _double
    cfg, x, _, _ = _double()
    e = glade.LocalEvaluator(glade.OptProblem(cfg))
    X = np.tile(x, (7, 1))
    X[:, :2] += np.random.default_rng(7).uniform(-.002, .002, size=(7, 2))
    aligned = e.align_batch(X, steps=5)
    e._chunk = 2
    np.testing.assert_allclose(e.align_batch(X, steps=5), aligned)
    before, _ = e.evaluate_fast(X, fit_source=False)
    after, _ = e.evaluate_fast(aligned, fit_source=False)
    assert np.isfinite(after).all() and after.sum() < before.sum()
    with pytest.raises(ValueError):
        e.align_batch(X, steps=-1)


def test_quad_alignment_keeps_parity_trials_across_chunks():
    pytest.importorskip("torch")
    examples = Path(__file__).resolve().parents[1] / "examples"
    cfg, issues = glade.load_config([str(examples / "quad14.dat")], backend="cpu")
    assert not glade.has_errors(issues)
    x = json.loads((examples / "quad14_seed.json").read_text())
    e = glade.LocalEvaluator(glade.OptProblem(cfg))
    trials = np.tile(x, (7, 1))
    trials[:, 0] += .001
    e._chunk = 7
    expected = e.align_batch(trials, steps=2)
    assert not np.allclose(expected[1], expected[2])
    trials[0, 0] = np.nan
    e._chunk = 1
    actual = e.align_batch(trials, steps=2)
    np.testing.assert_allclose(actual[1:], expected[1:], rtol=1e-8, atol=1e-10)
    assert np.isnan(actual[0, 0])


def test_substructure_joint_preserves_inherited_and_replays(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from core.tests.test_local import _double
    from core.optimize.verification import Verification
    cfg, x, _, _ = _double()
    def verify(self, row):
        loss = float(np.sum((x-row)**2))
        return Verification(status="valid", q=loss**.5, loss=loss, parity="+-")
    monkeypatch.setattr(glade.CandidateVerifier, "verify", verify)
    monkeypatch.setattr(glade.CandidateVerifier, "coarse", lambda self, x: True)
    options = glade.HybridOptions(budget=8, chains=1, short_steps=1, deep_steps=2,
                                  macro_budget=0, grid_size=3, beam=2)
    cfg.algorithm["CMAES_POPSIZE"] = 8
    kwargs = dict(algorithm="substructure", seeds=[x], options=options,
                  checkpoint=tmp_path / "search.pkl")
    r = glade.optimize(cfg, **kwargs)
    assert r.loss == 0. and len(r.responses) == 1
    assert r.archive[0].origin == "inherited"
    np.testing.assert_array_equal(r.x, x)
    second = glade.optimize(cfg, **kwargs)
    assert second.loss == 0.
    np.testing.assert_array_equal(r.responses[0].scores, second.responses[0].scores)
    assert second.metrics == r.metrics


def test_custom_seed_and_metadata_are_not_confused_with_proxy_scores():
    import glade
    from core.optimize.research import seed_vector
    cfg = sample()
    first = glade.optimize(cfg, backend=SampleEngine(), options={"budget": 0},
                           seeds=[[.005, -.008]])
    other = glade.build_problem(cfg)
    np.testing.assert_allclose(seed_vector(other, first), first.x)
    assert first.loss == 0.


def test_arclength_correction_and_seed_only_checkpoint(tmp_path):
    pytest.importorskip("torch")
    from core.tests.test_local import _double
    cfg, truth, _, _ = _double()
    ctx = glade.SearchContext(glade.build_problem(cfg))
    d = np.array([1., 0., 0., 0., 0.])
    offset = (truth[0] + .05) / .1
    x = truth + [0., .0001, 0., 0., 0.]
    corrected = refine_local(ctx, x, target="q", arc=(d, offset))
    assert abs(corrected.x[0]-truth[0]) < 1.e-10
    assert corrected.score < 1.e-4
    opts = dict(backend=SampleEngine(), options={"budget": 0}, seeds=[[.005, -.008]],
                checkpoint=tmp_path / "seed.pkl")
    first = glade.optimize(sample(), **opts)
    second = glade.optimize(sample(), **opts)
    assert second.checkpoint.resumed_iteration == 0
    assert second.metrics == first.metrics


def test_target_requires_a_verified_loss_and_replays(tmp_path):
    path = tmp_path / "target.pkl"
    kw = dict(backend=SampleEngine(), options={"budget": 64, "target_loss": 1.},
              seeds=[[.005, -.008]], checkpoint=path)
    direct = glade.optimize(sample(), **kw)
    assert direct.metrics["target_reached"] and direct.de.n_evals == 0
    replay = glade.optimize(sample(), **kw)
    assert direct.metrics == replay.metrics
    assert replay.de.stop_reason == "VerifiedTarget"
    # An infeasible seed cannot trigger this stop. Use an easy target to
    # test the generation-level predicate as well as seed-only stopping.
    r = glade.optimize(sample(), backend=SampleEngine(), seeds=[[.005, -.008]],
                       constraints=[lambda p: abs(p["source_x"]-.005) > 1e-9],
                       options={"budget": 64, "target_loss": 1.e5})
    assert r.metrics["target_reached"] and r.de.n_evals == 8
    assert r.loss > 0. and r.verification.valid


def test_project_preserves_pins_and_does_not_change_admission():
    p = glade.OptProblem(sample())
    ctx = glade.SearchContext(p, SampleEngine(), constraints=[
        glade.Circle("source_x", "source_y", (0., 0.), .01)])
    trial = np.array([.006, -.018])
    projected = ctx.project(trial, fixed={0: .006})
    assert ctx.allowed(projected) and not ctx.allowed(trial)
    np.testing.assert_allclose(projected, [.006, -.008])
    assert ctx.verify(trial).status == "physical_invalid"
    assert ctx.verify(projected).valid


def test_limit_preserves_pins_both_directions():
    pytest.importorskip("torch")
    from core.tests.test_local import _double
    cfg, x, _, _ = _double()
    ctx = glade.SearchContext(glade.OptProblem(cfg))
    for side, sign in (("lower", -1.), ("upper", 1.)):
        r = glade.polish(cfg, x, target=side, axis="source_x", q_max=2.9,
                         fixed={2: 9., 3: 0., 4: 0.}, verify=False)
        assert r.success and r.score == r.x[0] and sign * (r.score-x[0]) > .001
        assert 2.89 < ctx.scores(r.x)[0] <= 2.9
        np.testing.assert_array_equal(r.x[2:], x[2:])
    with pytest.raises(ValueError, match="free axis"):
        glade.polish(cfg, x, target="upper", axis="source_x", fixed={0: .017}, verify=False)
