"""Shape tests with deterministic analytic models and a mock point engine."""
import json

import numpy as np
import pytest

from core.format import Bounds, GladeConfig
from core.optimize import shape
from core.optimize.problem import Dim, OptProblem
from core.optimize.research import ParameterRange, SearchContext
from core.optimize.verification import Verification


def _config():
    return GladeConfig(
        source=dict(source_x=Bounds(0., 1.), source_y=Bounds(0., 1.)),
        obs=dict(obs_positions_mas_list=[[0., 0.]], obs_magnifications_list=[10.],
                 obs_mag_errors_list=[1.], obs_pos_sigma_mas_list=[1.]),
    )


class Balls(SearchContext):
    """Two disjoint feasible balls, with an exact within-basin corrector."""

    centers = np.array([[.3, .25, .3], [.8, .75, .8]])
    radii = np.array([.12, .08])

    def __init__(self, problem, backend, constraints, verify_options):
        self.problem = problem
        self.bounds = np.array(problem.bounds)
        self.constraints = constraints
        self.verify_options = verify_options or {}
        self.local = True

    def jacobian(self, x):
        return np.eye(3)

    def _scores(self, x):
        return 3 * np.linalg.norm(self.centers - x, axis=-1) / self.radii

    def scores(self, X, target="q"):
        assert target == "q"
        return self._scores(np.asarray(X)[:, None, :]).min(axis=1)

    def verify(self, x, grid_check=None):
        assert grid_check
        if not self.allowed(x):
            return Verification.invalid("physical_invalid", "outside physical domain")
        q = self._scores(x)
        return Verification(status="valid", q=q.min(), loss=q.min() ** 2,
                            parity=("+", "-")[q.argmin()])

    def refine(self, x, target="q", fixed=None, **_kwargs):
        assert target == "q"
        i = self._scores(x).argmin()
        y = self.centers[i].copy()
        for j, value in fixed.items():
            y[j] = value
        return y


@pytest.fixture
def toy(monkeypatch):
    cfg = _config()
    cfg.cosmology["hubble"] = Bounds(0., 1.)
    monkeypatch.setattr(shape, "SearchContext", Balls)
    return cfg


def test_disjoint_balls_from_one_seed(toy):
    r = shape.scan_shape(toy, seeds=[(.3, .25, .3)], profiles=["source_x"])
    assert r.status == "verified"
    intervals = r.intervals["source_x"]
    assert [a["parity"] for a in intervals] == ["+", "-"]
    for region, true_bounds in zip(intervals, [(.18, .42), (.72, .88)]):
        for side, bound in zip(("lower", "upper"), true_bounds):
            assert abs(region[side] - bound) <= .01
            m = r.models[region[side + "_witness"]]
            assert m["valid"] and m["q"] <= 3 and m["x"][0] == region[side]
    assert r.best["geometry"]["rank"] == 3
    assert len(r.branches) == 2


def test_no_solution_is_not_exclusion(toy, monkeypatch):
    monkeypatch.setattr(Balls, "_scores", lambda self, x: np.linalg.norm(
        self.centers - x, axis=-1) + 4.)
    r = shape.scan_shape(toy, profiles="source_x", steps=3)
    assert r.status == "not_found" and r.best["q"] >= 4
    assert r.intervals["source_x"] == []
    assert not r.branches
    with pytest.raises(ValueError, match="q_max"):
        r.export_witness(toy, r.points[0]["witness"], "must_not_exist.dat")


def test_physical_intersection_requires_one_model(toy):
    # Both ranges individually touch a ball. No common point fits both.
    joint = (ParameterRange("source_x", upper=.4), ParameterRange("source_y", lower=.65))
    r = shape.scan_shape(toy, profiles=[], physical_constraints=joint,
                         seeds=[(.3, .25, .3), (.8, .75, .8)])
    assert r.status == "verified" and r.intersection["status"] == "not_found"
    assert r.intersection["best"]["q"] > 3
    assert r.points[0]["domain"] == "intersection"


def test_fast_hit_separate_from_profile(toy):
    kwargs = dict(seeds=[dict(source_x=.35, source_y=.25, hubble=.3)],
                  profiles=[], discovery=0)
    early = shape.scan_shape(toy, mode="feasibility", **kwargs)
    best = shape.scan_shape(toy, **kwargs)
    assert 0 < early.best["q"] < 3 and best.best["q"] == 0
    assert early.points[0]["attempts"] == 1


def test_adaptive_profiles_witnesses_and_plot(toy, tmp_path):
    grid = {"source_x": [.2, .3, .5],
            ("source_x", "source_y"): ([.2, .3, .5], [.2, .25, .5])}
    r = shape.scan_shape(toy, profiles=grid, seeds=[(.3, .25, .3)], bisect=0,
                         discovery=0, output=tmp_path / "r.json")
    report = json.loads((tmp_path / "r.json").read_text())
    rows = [p for p in report["points"] if len(p["axes"]) == 2]
    assert len(rows) > 9
    for p in rows:
        m = report["models"][p["witness"]]
        assert m["x"][:2] == p["at"]
        assert p["q"] == m["verification"]["q"]
    pytest.importorskip("matplotlib")
    assert len(r.plot(tmp_path / "r.png").axes) == 2
    assert (tmp_path / "r.png").is_file()


def test_unstable_hole_is_kept(toy, monkeypatch):
    original = Balls.verify

    def verify(self, x, grid_check):
        if x[0] == .3:
            return Verification.invalid("unstable", "different image count")
        return original(self, x, grid_check)

    monkeypatch.setattr(Balls, "verify", verify)
    r = shape.scan_shape(toy, profiles={"source_x": [.2, .3, .4]}, bisect=0,
                         seeds=[(.2, .25, .3)], discovery=0)
    assert [row["status"] for row in r.points[1:]] == ["verified", "unstable", "verified"]
    assert len(r.intervals["source_x"]) == 2


def test_small_grid_shift_can_flip_q_membership(toy, monkeypatch):
    def borderline(self, x, grid_check):
        return Verification(status="valid", parity="+", q=2.999,
                            cross_check={"fine": {"q": 3.001}})

    monkeypatch.setattr(Balls, "verify", borderline)
    r = shape.scan_shape(toy, profiles=[], discovery=0)
    assert r.status == "unstable" and r.best is None


def test_center_violation_is_corrected_and_reverified(toy, monkeypatch):
    center = (.01, -.03, .423)
    actions = []

    class Local:
        def evaluate_fast(self, X, fit_source):
            assert fit_source
            X = X.copy()
            X[:, :2] = [.3, .25]
            actions.append("source")
            return np.zeros(len(X)), X

        def evaluate_local(self, x):
            raise ValueError("unresolved starting image")

    class NeedsCenter(Balls):
        def __init__(self, *args):
            super().__init__(*args)
            self.local = Local()

        def refine(self, x, target, fixed, method="auto", **kwargs):
            if "center" in kwargs:
                assert tuple(kwargs["center"]) == center and x[1] == .2
                actions.append("center")
                return np.array([.3, .25, .3])
            assert x[0] == .3 and method == "augmented"
            actions.append("augmented")
            return np.array([.3, .2, .3])

        def verify(self, x, grid_check):
            actions.append("verify")
            if x[1] == .2:
                return Verification(status="extra_images", q=.01, parity="+",
                                    center_image=center, extra_images=[center])
            return super().verify(x, grid_check)

    monkeypatch.setattr(shape, "SearchContext", NeedsCenter)
    r = shape.scan_shape(toy, mode="feasibility", discovery=4, top_k=1)
    assert actions == ["source", "augmented", "verify", "center", "verify"]
    assert r.best["source"] == "cold:center" and r.status == "verified"


def test_resume_grid_and_changed_threshold(toy, tmp_path):
    path = tmp_path / "shape.pkl"
    opts = dict(profiles=["source_x", ("source_y", "source_x")], steps=3, bisect=2,
                seeds=[(.3, .25, .3)], particle_rounds=1, walk_steps=2)
    first = shape.scan_shape(toy, max_nodes=3, checkpoint=path, **opts)
    assert not first.metadata["complete"]
    assert any(p["status"] == "unexplored" for p in first.points)
    resumed = shape.scan_shape(toy, checkpoint=path, **opts)
    reference = shape.scan_shape(toy, **opts)
    assert resumed.to_dict() == reference.to_dict()
    with pytest.raises(ValueError, match="checkpoint"):
        shape.scan_shape(toy, checkpoint=path, q_max=2., **opts)
    with pytest.raises(ValueError, match="checkpoint"):
        shape.scan_shape(toy, checkpoint=path, constraints=(ParameterRange(
            "source_x", upper=.5),), **opts)


def test_profile_input_and_log_grid(toy):
    with pytest.raises(ValueError, match="fixed"):
        shape.scan_shape(toy, profiles=["missing"])
    with pytest.raises(ValueError, match="outside"):
        shape.scan_shape(toy, profiles={"source_x": [-.001, .5]})
    d = Dim(("var", "halo.mass"), 3., 9., True, "halo.mass")
    assert np.array_equal(shape._coordinates(d, [1e3, 1e6, 1e9]), [3., 6., 9.])


def test_predictor_compensates_in_search_coordinates():
    class Context:
        local = True
        bounds = np.array([[0., 1.], [0., 20.]])

        def jacobian(self, x):
            return np.array([[2., 1.]])

    x = np.array([.5, 10.])
    pred = shape._predict(Context(), x, {0: .6}, np.array([1., 20.]))
    assert np.allclose(pred, [.6, 9.8])
    assert np.array_equal(x, [.5, 10.])


def test_real_context_with_no_derivatives_and_exact_pins(tmp_path):
    class Engine:
        name = "fixture"

        def compute_images(self, scene):
            return [(scene.source_x / 1000., scene.source_y / 1000., 10.)]

    cfg = _config()
    assert OptProblem(cfg).ndim == 2
    result = shape.scan_shape(cfg, backend=Engine(), profiles={"source_x": [0., 1.]},
                              discovery=0, maxiter=8, bisect=0)
    interval, = result.intervals["source_x"]
    assert interval["lower_status"] == interval["upper_status"] == "input_boundary"
    assert result.best["verification"]["parity"] == "+"
    dest = tmp_path / "witness.dat"
    result.export_witness(cfg, interval["upper_witness"], dest)
    assert "source_x = 1.0" in dest.read_text()
    cfg.obs["obs_magnifications_list"] = [9.]
    with pytest.raises(ValueError, match="configuration mismatch"):
        result.export_witness(cfg, interval["upper_witness"], dest)


def test_corner_preserves_feasible_trials_and_joint_filters(toy, tmp_path):
    import glade
    # Two of these seeds occupy the same small neighborhood. Both must
    # survive even though only one is used for continuation.
    seeds = [(.3, .25, .3), (.31, .25, .3), (.8, .75, .8)]
    r = shape.scan_shape(toy, mode="corner", seeds=seeds, joint_samples=0, top_k=1)
    assert r.labels == ("source_x", "source_y", "hubble")
    assert len(r.indices()) == 3
    np.testing.assert_allclose(r.samples(["source_y", "source_x"], parity="-"), [[.75, .8]])
    assert r.samples(where={"source_y": (.7, None), "source_x": (None, .4)}).shape == (0, 3)
    assert r.samples(q_max=.1).shape == (2, 3)
    assert r.best_for("loss", parity="-")["x"] == [.8, .75, .8]
    assert r.best_for(where={"source_x": (.5, .6)}) is None
    with pytest.raises(ValueError, match="metric"):
        r.best_for("posterior")
    with pytest.raises(ValueError, match="unknown SHAPE"):
        r.samples("missing")
    with pytest.raises(ValueError, match="threshold"):
        r.indices(q_max=3.2)
    for suffix in ("json", "npz"):
        path = tmp_path / ("shape." + suffix)
        r.save(path)
        restored = glade.load_shape(path)
        assert restored.to_dict() == r.to_dict()
    assert glade.ShapeResult.load(tmp_path).to_dict() == r.to_dict()
    with np.load(tmp_path / "shape.npz", allow_pickle=False) as z:
        assert z["x"].shape == (3, 3) and z["x"].dtype == np.float64
        assert z["feasible"].all() and z["labels"].tolist() == list(r.labels)


def test_corner_sampling_resume_and_render(toy, tmp_path):
    seeds = [(.3, .25, .3), (.8, .75, .8)]
    args = dict(mode="corner", seeds=seeds, joint_samples=36, checkpoint=tmp_path/"resume.pkl")
    r = shape.scan_shape(toy, **args)
    assert 2 < len(r.indices()) <= 38
    assert 0 < r.metadata["joint_checks"] <= 36
    same = shape.scan_shape(toy, **args)
    assert r.to_dict() == same.to_dict()
    path = r.corner(tmp_path/"map.html")
    assert "GLADE" in path.read_text() and "__GLADE_SHAPE__" not in path.read_text()
    with pytest.raises(ValueError, match="no verified models"):
        r.corner(tmp_path/"map.html", where={"source_x": (3., 4.)})
    pytest.importorskip("matplotlib")
    r.corner(tmp_path/"corner.png", labels=["source_x", "source_y"])
    assert (tmp_path/"corner.png").stat().st_size > 1024


def test_compact_archive_intersection_and_empty_result(toy, tmp_path):
    import glade
    path = tmp_path/"result.npz"
    r = shape.scan_shape(toy, profiles="source_x", steps=3,
                         physical_constraints=[ParameterRange("source_x", upper=.4)],
                         seeds=[(.3, .25, .3), (.8, .75, .8)], output=path)
    s = glade.load_shape(path)
    assert r.to_dict() == s.to_dict()
    assert s.indices(domain="intersection").size > 0
    assert np.all(s.samples("source_x", domain="intersection") <= .4)
    assert s.samples("source_x").max() > .4
    r = shape.scan_shape(toy, mode="corner", constraints=[lambda p: False], output=path)
    assert glade.load_shape(path).samples().shape == (0, 3)
    assert r.best is None


def test_web_view_portable_shape_without_a_worker(toy, tmp_path):
    from io import BytesIO
    pytest.importorskip("flask")
    from webui.app import app
    client = app.test_client()
    r = shape.scan_shape(toy, mode="corner", seeds=[(.3, .25, .3)], joint_samples=0)
    for suffix in ("npz", "json"):
        path = tmp_path/("shape." + suffix)
        r.save(path)
        reply = client.post("/api/shape/view", data={"shape": (BytesIO(path.read_bytes()), path.name)})
        assert reply.status_code == 200 and b"dataset" in reply.data
    reply = client.post("/api/shape/view", data={"shape": (BytesIO(b"junk"), "bad.npz")})
    assert reply.status_code == 400
