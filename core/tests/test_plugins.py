"""End-to-end extension tests without torch, glafic or a web server."""
import numpy as np
import pytest

import glade
from core import plugins
from core.format import schema


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(plugins, "_REGISTRY", {kind: {} for kind in plugins._REGISTRY})
    monkeypatch.setattr(plugins, "_MODELS", {})
    monkeypatch.setattr(plugins, "_LOADED", set())
    monkeypatch.setattr(schema, "MODELS", schema.MODELS.copy())


class MyBackend:
    name = "test-lens"

    def compute_images(self, scene):
        lens = scene.components[0]
        assert lens.glafic_type == "affine"
        return [(scene.source_x * lens.params[0], 0., 1.)]


def register_example():
    glade.register_backend("test-lens", MyBackend)
    glade.register_model(glade.ModelSpec("affine", "affine",
                         (glade.ParamSpec("scale"),), required_min=1),
                         backend="test-lens")


MODEL = """
source_x = {-0.1, 0.1}
source_y = 0.
lens_z = 0.2
source_z = 1.
'obj': (1l, 'affine', lens_z, 2.)
center_offset_x = 0
center_offset_y = 0
obs_x_flip = False
obs_positions_mas_list = [[10.,0.]]
obs_magnifications_list = [1.]
obs_mag_errors_list = [1.]
obs_pos_sigma_mas_list = [1.]
OPTIMIZER = 'tiny'
######
Loss = chi2_pos + chi2_mag
######
"""


def test_python_lens_optimizer_and_analysis():
    register_example()

    class Sweep:
        def optimize(self, problem, evaluator, budget):
            assert budget == 3 and problem.ndim == 1
            pop = np.array([[-.1], [.005], [.04]])
            return pop[evaluator.batch(pop).argmin()]

    glade.register_optimizer("tiny", Sweep)
    cfg, issues = glade.lint_text(MODEL, backend="test-lens", with_defaults=True)
    assert not glade.has_errors(issues), issues
    r = glade.optimize(cfg, backend="test-lens", options={"budget": 3})
    assert r.verification.valid and r.loss == 0.
    glade.register_analysis("inspect", lambda result: result.fitted["source_x"])
    assert glade.analyze("inspect", r) == .005
    assert glade.has_errors(glade.lint_text(MODEL, backend="cpu")[1])
    with pytest.raises(ValueError, match="duplicate"):
        glade.register_optimizer("de", Sweep)


def test_strategy_can_use_a_proposal_but_cannot_certify_its_own_score():
    register_example()
    glade.register_evaluator("proxy", lambda ctx: lambda x: -1.e8)
    glade.register_strategy("tiny", lambda p, evaluate, budget: [.004] if evaluate([.004]) < 0 else [.01])
    cfg, issues = glade.lint_text(MODEL, backend="test-lens", with_defaults=True)
    assert not glade.has_errors(issues)
    r = glade.optimize(cfg, backend="test-lens", options={"evaluator": "proxy"})
    assert r.loss == pytest.approx(4.)
    r = glade.optimize(cfg, backend="test-lens", options={"evaluator": "proxy"},
                       seeds=[[.005]])
    assert r.loss == 0.


def test_strategy_without_a_valid_model_returns_its_closest_candidate():
    register_example()
    glade.register_strategy("tiny", lambda p, evaluate, budget: [.004] if evaluate([.03]) else [.03])
    text = (MODEL.replace("[[10.,0.]]", "[[10.,0.],[-10.,0.]]").replace("[1.]", "[1.,1.]")
            + "missing_img_penalty = 1e6\n")
    cfg, issues = glade.lint_text(text, backend="test-lens", with_defaults=True)
    assert not glade.has_errors(issues), issues
    with pytest.warns(RuntimeWarning, match="TINY found no model that passes every check"):
        r = glade.optimize(cfg, backend="test-lens")
    # The proposal .004 fits the one image better than the trial .03 did.
    assert r.x[0] == .004 and not r.verification.valid and r.archive == ()
    assert r.loss == pytest.approx(1e6 + 4.)


def test_entry_points_are_explicit_idempotent_and_selective(monkeypatch):
    called = []

    class Entry:
        name = "external"

        def load(self):
            called.append(True)
            return lambda api: api.register_backend("external", MyBackend)

    monkeypatch.setattr(plugins.metadata, "entry_points", lambda group: [Entry()])
    assert not called
    assert glade.load_plugins("external") == ["external"]
    assert glade.load_plugins() == ["external"]
    assert len(called) == 1
    with pytest.raises(ValueError, match="missing"):
        glade.load_plugins("missing")
