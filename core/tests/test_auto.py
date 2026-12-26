"""Auto selection, parameter ownership, and the FindImage worker contract."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import glade
from core.optimize import auto
from core.optimize.runner import normalize_algorithm
from core.optimize.substructure import _common_center

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TEXT = """
source_z = 1.0
lens_z = 0.3
source_x = {-0.02,0.02}
source_y = {-0.02,0.02}
center_offset_x = 0
center_offset_y = 0
obs_x_flip = False
obs_positions_mas_list = [[-240.,100.],[240.,100.]]
obs_pos_sigma_mas_list = [1,1]
obs_magnifications_list = [3.,2.]
obs_mag_errors_list = [0.1,0.1]
'sie1': (1l, 'sie', lens_z, {140.,220.}, .002, .001, .2, 45., 0.)
######
Loss = chi2_pos + chi2_mag
######
"""


def parse(text=TEXT):
    cfg, issues = glade.lint_text(text, backend="auto", with_defaults=True)
    assert not glade.has_errors(issues), issues
    return cfg


@pytest.fixture(autouse=True)
def cuda(monkeypatch):
    monkeypatch.delenv("GLADE_GPU_CHUNK", raising=False)
    monkeypatch.setattr(auto, "_hardware", lambda probe: (True, probe))


def test_automatic_dispatch_and_ownership(monkeypatch):
    from core.optimize import hybrid

    def run(problem, **kwargs):
        return SimpleNamespace(problem=problem, metrics={}, call=kwargs)

    monkeypatch.setattr(hybrid, "run_hybrid", run)
    cfg = parse()
    original = deepcopy(cfg)
    plan = glade.plan_auto(cfg)
    assert (plan.backend, plan.task, plan.algorithm, plan.dimensions) == ("cpu", "fit", "HYBRID", 3)
    r = glade.optimize(cfg)
    assert r.auto_plan == plan
    assert r.call["backend"] == plan.backend
    assert r.problem.cfg.algorithm["CMAES_POPSIZE"] == plan.settings["CMAES_POPSIZE"]
    assert r.call["options"] == plan.options
    assert r.problem.cfg.algorithm["Draw_Graph"] is False
    assert r.metrics["auto_plan"] == plan.to_dict()
    assert cfg == original
    assert "CMAES_POPSIZE" not in original.algorithm
    assert normalize_algorithm("auto_fit") == "AUTO"
    assert not glade.has_errors(glade.lint_text(TEXT + "OPTIMIZER = 'auto'\n", backend="auto")[1])
    cfg.algorithm.update(OPTIMIZER="hybrid", CMAES_POPSIZE=13)
    manual = glade.optimize(cfg)
    assert manual.problem.cfg is cfg and manual.call["options"] is None
    assert glade.optimize(cfg, algorithm="auto").auto_plan.settings["CMAES_POPSIZE"] != 13
    assert glade.auto(cfg, backend="gpu").auto_plan.backend == "gpu"
    assert cfg.algorithm["CMAES_POPSIZE"] == 13


def test_batched_search_respects_host_cap_and_sizing(monkeypatch):
    cfg = parse((EXAMPLES / "quad14.dat").read_text())
    cfg.algorithm.update(chunk_size=8, CMAES_MAXEVALS=200, CMAES_POPSIZE=7)
    plan = glade.plan_auto(cfg)
    assert plan.backend == "gpu" and plan.settings["chunk_size"] == 128
    assert plan.settings["CMAES_POPSIZE"] == 80 and plan.options["budget"] == 200
    assert cfg.algorithm["chunk_size"] == 8
    assert glade.plan_auto(cfg, backend="cpu").backend == "cpu"
    override = glade.plan_auto(cfg, options={"budget": 16, "popsize": 8})
    assert override.settings["CMAES_POPSIZE"] == 8 and override.options["budget"] == 16
    monkeypatch.setenv("GLADE_GPU_CHUNK", "12")
    assert glade.plan_auto(cfg).backend == "cpu"
    monkeypatch.setattr(auto, "_hardware", lambda probe: (True, False))
    assert glade.plan_auto(cfg, backend="gpu").backend == "cpu"


def test_roles_and_response_grid():
    def plan(radius, role="s"):
        extra = (f"'nfw1': (2{role}, 'nfw', lens_z, {{1e5,1e9}}, "
                 f"{{{-radius},{radius}}}, {{-.01,.01}}, 0., 0., {{1,40}})\n")
        return glade.plan_auto(parse(TEXT + extra))

    narrow, wide = plan(.04), plan(.32)
    assert narrow.algorithm == "SUBSTRUCTURE" and narrow.gpu_zoom
    assert wide.options["grid_size"] > narrow.options["grid_size"]
    assert wide.options["grid_size"] <= 64
    assert wide.options["macro_starts"] > 0
    assert plan(.32, "l").algorithm == "HYBRID"
    cfg = parse(TEXT + "'nfw1': (2s, 'nfw', lens_z, {1e5,1e9}, .1, .2, 0., 0., 20.)\n")
    assert glade.plan_auto(cfg).algorithm == "HYBRID"
    assert glade.plan_auto(cfg).gpu_zoom
    assert not glade.plan_auto(cfg, backend="cpu").gpu_zoom


def test_common_center_is_only_a_proposal():
    cfg = parse((EXAMPLES / "quad14.dat").read_text())
    original = deepcopy(cfg)
    p = glade.build_problem(cfg)
    macro, mapping = _common_center(p)
    assert macro.ndim == 10 and p.ndim == 14 and len(mapping) == 14
    x = np.asarray(macro.bounds).mean(1)
    y = np.array([x[j] / scale for i, j, scale in sorted(mapping)])
    assert macro.make_scene(x) == p.make_scene(y)
    assert cfg == original
    assert cfg.algorithm["Loss"] == original.algorithm["Loss"]


def test_fallbacks():
    cfg = parse()
    cfg.obs.update(mag_type="ratio")
    assert glade.plan_auto(cfg).algorithm == "DE"
    with pytest.raises(ValueError, match="absolute magnifications"):
        glade.plan_auto(cfg, task="shape")
    cfg = parse(TEXT + "'sie2': (2l, 'sie', .5, 160., .1, .1, .3, 10., .001)\n")
    plan = glade.plan_auto(cfg)
    assert (plan.algorithm, plan.backend) == ("DE", "cpu")
    cfg = parse()
    glade.set_loss(cfg, "Loss = (source_x - 0.01)**2")
    assert glade.plan_auto(cfg).algorithm == "DE"


def test_no_torch_fits_with_de(monkeypatch):
    monkeypatch.setattr(auto, "_hardware", lambda probe: (False, False))
    cfg = parse(TEXT + "DE_MAXITER = 4\nDE_WORKERS = 1\n")
    plan = glade.plan_auto(cfg)
    assert (plan.algorithm, plan.backend) == ("DE", "cpu")
    assert plan.settings["DE_MAXITER"] == 4
    assert plan.settings["DE_WORKERS"] == 1
    with pytest.raises(ValueError, match="constraints"):
        glade.auto(cfg, constraints=[lambda values: -1.])


def test_de_fallback_keeps_the_search_size_of_the_file():
    from core.optimize.de import DEConfig
    ratio = TEXT + "mag_type = 'ratio'\n"
    plan = glade.plan_auto(parse(ratio), backend="cpu")
    default = DEConfig.from_cfg(parse(ratio))
    assert plan.algorithm == "DE" and "absolute magnifications" in plan.reason
    assert plan.settings["DE_POPSIZE"] == default.popsize == 64
    assert plan.settings["DE_MAXITER"] == default.maxiter == 650
    assert plan.settings["DE_WORKERS"] == -1
    cfg = parse(ratio + "DE_POPSIZE = 60\nDE_MAXITER = 3000\nDE_WORKERS = 2\n")
    plan = glade.plan_auto(cfg, backend="cpu")
    assert [plan.settings["DE_" + k] for k in ("POPSIZE", "MAXITER", "WORKERS")] == [60, 3000, 2]
    # One process drives the whole batch on a GPU.
    assert glade.plan_auto(cfg, backend="gpu").settings["DE_WORKERS"] == 1


def test_fine_tuning_saves_one_checkpoint_per_stage(monkeypatch, tmp_path):
    from core.optimize import fine_tuning
    from core.optimize.checkpoint import Checkpointer
    calls = []

    def run(cfg, **kwargs):
        calls.append((cfg, kwargs))
        return SimpleNamespace(winner=SimpleNamespace(metrics=None))

    monkeypatch.setattr(fine_tuning, "run_fine_tuning", run)
    cfg = parse(TEXT + "'pm1': (2s, 'point', lens_z, {1e5,1e7}, {-.3,-.2}, {-.05,.05})\n"
                "fine_tuning = (True, 'DE', 4., 1., 'DE', 4., 1., 'DE', 0.01, 4., 1.)\n")
    assert glade.plan_auto(cfg).algorithm == "FINE_TUNING"
    glade.auto(cfg)
    assert "checkpoint_dir" not in calls[-1][1]
    glade.auto(cfg, checkpoint=tmp_path / "fit.pkl")
    assert calls[-1][1]["checkpoint_dir"] == str(tmp_path / "fit_stages")
    glade.auto(cfg, checkpoint=str(tmp_path))
    assert calls[-1][1]["checkpoint_dir"] == str(tmp_path)
    seen = []
    glade.auto(cfg, checkpoint=Checkpointer(str(tmp_path / "fit.pkl"), every=7, resume=False,
                                            on_save=seen.append))
    used, kwargs = calls[-1]
    assert used.algorithm["Iteration_autosave"] == 7 and kwargs["resume"] is False
    assert "Iteration_autosave" not in cfg.algorithm or cfg.algorithm["Iteration_autosave"] != 7
    kwargs["autosave_hook"]("round1", 0, "snapshot")
    assert seen == ["snapshot"]


def test_seed_tasks_and_shape_defaults():
    cfg = parse((EXAMPLES / "quad14.dat").read_text())
    p = glade.build_problem(cfg)
    x = glade.read_seed(EXAMPLES / "quad14_seed.json")
    for seed in (auto.parse_seed(json.dumps({"models": [{"fitted": p.decode(x)}]})),
                 auto.parse_seed("\n".join(f"{k} = {v}" for k, v in p.decode(x).items()))):
        np.testing.assert_allclose(glade.seed_vector(p, seed), x)
    with pytest.raises(ValueError, match="starting model"):
        glade.auto(cfg, task="refine")
    with pytest.raises(ValueError, match="outside"):
        glade.plan_auto(cfg, task="refine", seeds=[[1e6] * p.ndim])
    ref = glade.plan_auto(cfg, task="FREFINE", seeds=[x])
    assert ref.task == "refine" and ref.options["budget"] == 0 and ref.backend == "cpu"
    profile = glade.plan_auto(cfg, task="SHAPE")
    assert profile.profiles == (("anfw1.c",),) and profile.q_max == 3
    pair = glade.plan_auto(cfg, task="profile", profiles=[("anfw1.c", "anfw1.e")], seeds=[x])
    assert pair.options["steps"] < profile.options["steps"]
    assert pair.options["global_budget"] == 0
    assert glade.plan_auto(cfg, task="feasibility").profiles == ()
    joint = glade.plan_auto(cfg, task="shape", profiles="corner", options={"joint_samples": 16})
    assert joint.profiles == () and joint.options["joint_samples"] == 16
    with pytest.raises(ValueError, match="joint_samples"):
        glade.plan_auto(cfg, task="shape", profiles="corner", options={"joint_samples": -1})
    with pytest.raises(ValueError, match="distinct"):
        glade.plan_auto(cfg, task="shape", profiles=[("source_y", "source_y")])
    with pytest.raises(ValueError, match="positive"):
        glade.plan_auto(cfg, task="shape", q_max=0)
    with pytest.raises(ValueError, match="fixed"):
        glade.plan_auto(cfg, task="verify")
    frozen = parse(TEXT.replace("{-0.02,0.02}", "0.").replace("{140.,220.}", "150."))
    assert glade.plan_auto(frozen).task == "verify"


def test_web_preview_launch_replay(tmp_path, monkeypatch):
    pytest.importorskip("flask")
    from webui import app as web, runjob, jobs, auto as web_auto

    root = tmp_path / "InputFiles"
    root.mkdir()
    (root / "a.dat").write_text(TEXT)
    manager = jobs.JobManager(str(tmp_path))
    calls = []
    monkeypatch.setattr(manager, "_spawn_terminal", lambda cmd, _: (calls.append(cmd) or "test", 1))
    monkeypatch.setattr(web, "INPUT_DIR", str(root))
    monkeypatch.setattr(web, "jobs", manager)
    client = web.app.test_client()

    def post(data, launch=False):
        path = "/api/run" if launch else "/api/run/check"
        return client.post(path, json={"files": ["a.dat"], "force": True, **data}).get_json()

    assert post({})["auto_plan"]["task"] == "fit"
    assert post({"backend": "cpu", "purpose": "optimize", "optimizer": "de"})["optimizer"] == "DE"
    assert post({"backend": "gpu", "purpose": "optimize", "optimizer": "amoeba"})["errors"]
    assert post({"task": "refine"}, launch=True)["errors"]
    assert post({"task": "refine", "initial": "../best_params.txt"}, launch=True)["errors"]
    data = dict(backend="auto", task="shape", axes=["source_x", "source_y"], q_max=2.5,
                circles=[["source_x", "source_y", 0., 0., .01]],
                initial="source_x = 0\nsource_y = 0\nsie1.sigma = 180\n")
    preview = post(data)
    launch = post(data, launch=True)
    assert preview["auto_plan"] == launch["auto_plan"]
    assert preview["auto_plan"]["circles"][0]["radius"] == .01
    assert post({**data, "circles": [["bad", "axis", 0, 0, 1]]})["errors"]
    job = manager.get(launch["job_id"])
    req = Path(job.job_dir) / "auto_request.json"
    assert "--auto-request" in calls[0] and str(req) in calls[0]
    assert "sie1.sigma" not in calls[0]
    assert json.loads(req.read_text())["initial"][-1] == pytest.approx(np.log10(180.))
    delivered = []
    monkeypatch.setattr(web_auto, "run_shape",
                        lambda args, *_: delivered.append(args.auto_plan) or 0)
    assert runjob.main(["--backend", "auto", "--files", str(root / "a.dat"),
                        "--out", job.job_dir, "--auto-request", str(req)]) == 0
    assert json.loads(json.dumps(delivered[0].to_dict())) == preview["auto_plan"]
    # A restarted WebUI has only the on-disk state to replay.
    st = Path(job.job_dir) / "status.json"
    meta = json.loads(st.read_text())
    st.write_text(json.dumps({**meta, "state": "interrupted"}))
    ck = Path(job.job_dir) / "autosave" / "checkpoint.pkl"
    ck.parent.mkdir()
    ck.touch()
    manager.jobs.clear()
    replay = manager.resume(job.id)
    assert replay.backend == "auto" and replay.auto_request == job.auto_request
    assert "--auto-request" in calls[-1]


def test_seed_from_pinned_model_and_grid_policy(tmp_path):
    cfg = parse((EXAMPLES / "example.dat").read_text())
    p = glade.build_problem(cfg)
    x = np.asarray(p.bounds).mean(axis=1)
    model = SimpleNamespace(problem=p, x=x, loss=1., algorithm="HYBRID", backend="cpu")
    path = glade.write_glade_output(model, str(tmp_path))
    np.testing.assert_allclose(glade.seed_vector(p, glade.read_seed(path)), x)
    with pytest.raises(ValueError, match="fixed output"):
        glade.read_seed(EXAMPLES / "example.dat")
    assert glade.plan_auto(cfg).grid["maxlev"] == 6
    cfg.grid["maxlev"] = 8
    cfg.obs["obs_positions_mas_list"][0] = [-1038.55, -373.85]
    assert glade.plan_auto(cfg).grid == {"maxlev": 8, "coarse_maxlev": 4}


def test_triptych_and_critical_curve_share_coordinates(monkeypatch, tmp_path):
    from core import plot, report
    cfg = parse()
    cfg.obs.update(center_offset_x=.02, center_offset_y=-.01)
    p = glade.build_problem(cfg)
    obs = glade.build_obs(cfg)
    x = np.asarray(p.bounds).mean(axis=1)
    model = SimpleNamespace(problem=p, scene=p.make_scene(x))
    original = obs.positions - obs.center_offset
    engine = SimpleNamespace(compute_images=lambda _: [(*v, 1.) for v in original])
    monkeypatch.setattr(report, "compute_crit_curves", lambda *_: ([original.tolist()], []))
    monkeypatch.setattr(report, "mag_at_points", lambda *_: None)
    monkeypatch.setattr(plot, "plot_triptych", lambda **kw: kw)
    data = report.make_triptych(model, obs, backend=engine, output_file=str(tmp_path / "test.png"))
    np.testing.assert_allclose(data["pred_positions_arcsec"], obs.positions)
    np.testing.assert_allclose(data["crit_segments"][0], obs.positions)
