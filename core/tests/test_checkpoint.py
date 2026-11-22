"""Tests for optimizer checkpoints (V0.8.2): autosave + exact resume.

For each of DE / BIPOP-CMA-ES / jSO the invariant is: a run that is killed
after an autosave and then resumed from the checkpoint ends with the SAME
result -- x, loss, iteration count, evaluation count, best-loss history --
as the uninterrupted run, and merely checkpointing an uninterrupted run
changes nothing either. Plus the optimize() plumbing (Iteration_autosave,
fingerprint refusal, completed checkpoints, provisional results).

    python -m pytest core/tests/test_checkpoint.py
    python core/tests/test_checkpoint.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.format import lint_text  # noqa: E402
from core.optimize import build_obs, optimize  # noqa: E402
from core.optimize.checkpoint import (Checkpointer, Snapshot,  # noqa: E402
                                      autosave_interval)
from core.optimize.cmaes import CMAESConfig, run_cmaes  # noqa: E402
from core.optimize.de import DEConfig, run_de  # noqa: E402
from core.optimize.jso import JSOConfig, run_jso  # noqa: E402

from test_optimize import TEST_CFG, FakeBackend  # noqa: E402


class _Killed(RuntimeError):
    """Raised by the objective to simulate a crash mid-run."""


class _Countdown:
    """Objective wrapper that raises after ``after`` calls (None = never)."""

    def __init__(self, fn, after=None):
        self.fn, self.after, self.calls = fn, after, 0

    def __call__(self, x):
        self.calls += 1
        if self.after is not None and self.calls > self.after:
            raise _Killed(f"killed after {self.after} evaluations")
        return self.fn(x)


def _rosen(x):
    x = np.asarray(x)
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2
                        + (1.0 - x[:-1]) ** 2))


_BOUNDS = [(-3.0, 3.0)] * 6


def _tmp():
    return tempfile.mkdtemp(prefix="glade_ckpt_")


def _same(a, b) -> None:
    assert np.array_equal(a.x, b.x), (a.x, b.x)
    assert a.fun == b.fun, (a.fun, b.fun)
    assert a.nit == b.nit, (a.nit, b.nit)
    assert [h["best_energy"] for h in a.history] == \
        [h["best_energy"] for h in b.history]
    if hasattr(a, "n_evals"):
        assert a.n_evals == b.n_evals, (a.n_evals, b.n_evals)


def _resume_roundtrip(runner, make_cfg, kill_after, every):
    """plain run / checkpointed run / killed-then-resumed run must agree."""
    d = _tmp()
    try:
        plain = runner(_Countdown(_rosen), _BOUNDS, make_cfg(),
                       record_population=False)
        # checkpointing alone must not perturb the trajectory
        ck = Checkpointer(os.path.join(d, "a.pkl"), every=every)
        with_ck = runner(_Countdown(_rosen), _BOUNDS, make_cfg(),
                         record_population=False, checkpoint=ck)
        _same(plain, with_ck)
        assert ck.saves >= 2, ck.saves
        # kill mid-run, then resume from the last autosave
        path = os.path.join(d, "b.pkl")
        ck1 = Checkpointer(path, every=every)
        try:
            runner(_Countdown(_rosen, after=kill_after), _BOUNDS, make_cfg(),
                   record_population=False, checkpoint=ck1)
            raise AssertionError("the run was not killed")
        except _Killed:
            pass
        assert os.path.isfile(path)
        ck2 = Checkpointer(path, every=every)
        resumed = runner(_Countdown(_rosen), _BOUNDS, make_cfg(),
                         record_population=False, checkpoint=ck2)
        assert ck2.resumed_iteration is not None and ck2.resumed_iteration > 0
        _same(plain, resumed)
        # a completed checkpoint returns the result without evaluating
        counter = _Countdown(_rosen)
        ck3 = Checkpointer(path, every=every)
        again = runner(counter, _BOUNDS, make_cfg(), record_population=False,
                       checkpoint=ck3)
        assert counter.calls == 0, counter.calls
        _same(plain, again)
        return plain
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_de_resume_is_exact():
    def cfg():
        return DEConfig(maxiter=40, popsize=8, seed=5, early_stopping=False)
    r = _resume_roundtrip(run_de, cfg, kill_after=8 * 6 * 25, every=7)
    assert r.nit == 41                       # the historical nit convention


def test_de_resume_with_early_stopping_counter():
    """The patience counter is part of the state: a resumed run stops on the
    same generation as the uninterrupted one."""
    def cfg():
        return DEConfig(maxiter=400, popsize=6, seed=1, early_stopping=True,
                        early_stop_patience=12, atol=1e-6, tol=1e-6)
    plain = _resume_roundtrip(run_de, cfg, kill_after=6 * 6 * 60, every=5)
    assert plain.converged and plain.nit < 400


def test_cmaes_resume_is_exact_across_restarts():
    def cfg():
        return CMAESConfig(maxevals=6000, seed=3, popsize=8)
    r = _resume_roundtrip(run_cmaes, cfg, kill_after=3500, every=10)
    assert r.restarts >= 1                   # the kill/resume spanned a restart


def test_cmaes_resume_keeps_stop_reason():
    d = _tmp()
    try:
        path = os.path.join(d, "c.pkl")
        cfg = CMAESConfig(maxevals=6000, seed=3, popsize=8, stop_at_loss=1e-3)
        plain = run_cmaes(_Countdown(_rosen), _BOUNDS, cfg,
                          record_population=False)
        try:
            run_cmaes(_Countdown(_rosen, after=900), _BOUNDS, cfg,
                      record_population=False,
                      checkpoint=Checkpointer(path, every=5))
        except _Killed:
            pass
        res = run_cmaes(_Countdown(_rosen), _BOUNDS, cfg,
                        record_population=False,
                        checkpoint=Checkpointer(path, every=5))
        _same(plain, res)
        assert res.stop_reason == plain.stop_reason
        again = run_cmaes(_Countdown(_rosen), _BOUNDS, cfg,
                          record_population=False,
                          checkpoint=Checkpointer(path, every=5))
        assert again.stop_reason == plain.stop_reason
        assert again.restarts == plain.restarts
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_jso_resume_is_exact():
    def cfg():
        return JSOConfig(maxevals=5000, seed=9)
    _resume_roundtrip(run_jso, cfg, kill_after=2200, every=6)


def test_budget_may_grow_on_resume():
    """Execution keys are not fingerprinted: a finished DE run resumed with a
    larger DE_MAXITER continues from its final population."""
    d = _tmp()
    try:
        path = os.path.join(d, "d.pkl")
        short = DEConfig(maxiter=20, popsize=6, seed=2, early_stopping=False)
        r1 = run_de(_rosen, _BOUNDS, short, record_population=False,
                    checkpoint=Checkpointer(path, every=0))
        longer = DEConfig(maxiter=35, popsize=6, seed=2, early_stopping=False)
        counter = _Countdown(_rosen)
        r2 = run_de(counter, _BOUNDS, longer, record_population=False,
                    checkpoint=Checkpointer(path, every=0))
        assert r2.nit == 36 and r1.nit == 21
        assert counter.calls == 15 * 6 * 6       # only the new generations
        assert r2.fun <= r1.fun
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_fingerprint_and_algorithm_mismatch_refused():
    d = _tmp()
    try:
        path = os.path.join(d, "e.pkl")
        ck = Checkpointer(path, every=0, fingerprint="aaaa")
        run_de(_rosen, _BOUNDS, DEConfig(maxiter=3, popsize=5, seed=1),
               record_population=False, checkpoint=ck)
        try:
            run_de(_rosen, _BOUNDS, DEConfig(maxiter=3, popsize=5, seed=1),
                   record_population=False,
                   checkpoint=Checkpointer(path, every=0, fingerprint="bbbb"))
            raise AssertionError("fingerprint mismatch was not refused")
        except ValueError as exc:
            assert "aaaa" in str(exc) and "bbbb" in str(exc)
        try:
            run_jso(_rosen, _BOUNDS, JSOConfig(maxevals=200, seed=1),
                    record_population=False,
                    checkpoint=Checkpointer(path, every=0, fingerprint="aaaa"))
            raise AssertionError("algorithm mismatch was not refused")
        except ValueError as exc:
            assert "DE" in str(exc) and "JSO" in str(exc)
        # a different population shape is refused too
        try:
            run_de(_rosen, _BOUNDS, DEConfig(maxiter=3, popsize=7, seed=1),
                   record_population=False,
                   checkpoint=Checkpointer(path, every=0, fingerprint="aaaa"))
            raise AssertionError("population shape mismatch was not refused")
        except ValueError as exc:
            assert "population" in str(exc)
        # resume=False ignores the file entirely
        r = run_de(_rosen, _BOUNDS, DEConfig(maxiter=3, popsize=5, seed=1),
                   record_population=False,
                   checkpoint=Checkpointer(path, every=0, fingerprint="bbbb",
                                           resume=False))
        assert r.nit == 4
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_autosave_interval_defaults():
    assert autosave_interval({}, 650) == 162
    assert autosave_interval({}, 3) == 1
    assert autosave_interval({"Iteration_autosave": 25}, 650) == 25
    assert autosave_interval({"Iteration_autosave": 0}, 650) == 0
    ck = Checkpointer("x", every=None)
    assert ck.resolve_every(None, 100) == 25
    assert ck.due(25) and not ck.due(26)
    ck0 = Checkpointer("x", every=0)
    assert not ck0.due(0) and not ck0.due(10)
    # evaluation cadence: every 3 base generations of 8 = 24 evals
    ck = Checkpointer("x", every=3)
    ck.last_evals = 0
    assert not ck.due(1, 23, 8) and ck.due(1, 24, 8)


# --------------------------------------------------------------------------- #
# optimize() plumbing with the FakeBackend
# --------------------------------------------------------------------------- #

class _KillableBackend(FakeBackend):
    """Counts evaluations. (An exception raised in here would be swallowed by
    Objective.evaluate_one as INVALID_LOSS, so the kill goes through the
    on_iteration callback instead -- see _kill_at.)"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls = 0

    def compute_images(self, scene):
        self.calls += 1
        return super().compute_images(scene)


def _kill_at(iteration):
    def cb(it, pop, best, energies):
        if it >= iteration:
            raise _Killed(f"killed at generation {it}")
    return cb


def _cfg(extra: str = ""):
    text = TEST_CFG + extra
    cfg, issues = lint_text(text, backend="cpu", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    return cfg


_DE_SMALL = {"maxiter": 30, "popsize": 5, "seed": 0, "early_stopping": False}


def _backend(cfg):
    obs = build_obs(cfg)
    return _KillableBackend(obs.positions, obs.magnifications)


def test_optimize_resume_and_provisional_results():
    d = _tmp()
    try:
        cfg = _cfg("Iteration_autosave = 4\n")
        plain = optimize(cfg, backend=_backend(cfg), de_overrides=_DE_SMALL,
                         record_population=False)
        path = os.path.join(d, "autosave.pkl")
        snaps = []
        ck = Checkpointer(path, on_save=snaps.append)
        # the .dat key sets the cadence when the caller leaves `every` unset
        try:
            optimize(cfg, backend=_backend(cfg), de_overrides=_DE_SMALL,
                     record_population=False, checkpoint=ck,
                     on_iteration=_kill_at(11))
            raise AssertionError("not killed")
        except _Killed:
            pass
        assert ck.every == 4
        assert [s.iteration for s in snaps] == [4, 8]
        snap = snaps[-1]
        assert isinstance(snap, Snapshot) and snap.result is not None
        assert snap.result.algorithm == "DE" and snap.result.mode == "point"
        assert set(snap.result.fitted) == set(plain.fitted)
        assert snap.result.loss == snap.best_f
        assert snap.result.scene.source_x == snap.result.fitted["source_x"]

        ck2 = Checkpointer(path, on_save=snaps.append)
        res = optimize(cfg, backend=_backend(cfg), de_overrides=_DE_SMALL,
                       record_population=False, checkpoint=ck2)
        assert res.checkpoint is ck2 and ck2.resumed_iteration == 8
        assert np.array_equal(res.x, plain.x) and res.loss == plain.loss
        assert res.de.nit == plain.de.nit
        assert [s.iteration for s in snaps] == [4, 8, 12, 16, 20, 24, 28]

        # a path is accepted in place of a Checkpointer (completed -> instant)
        b = _backend(cfg)
        res2 = optimize(cfg, backend=b, de_overrides=_DE_SMALL,
                        record_population=False, checkpoint=path)
        assert b.calls == 0 and res2.loss == plain.loss
        assert res2.checkpoint.every == 4
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_optimize_refuses_a_changed_search():
    d = _tmp()
    try:
        path = os.path.join(d, "f.pkl")
        cfg = _cfg()
        optimize(cfg, backend=_backend(cfg), de_overrides=_DE_SMALL,
                 record_population=False, checkpoint=path)
        # a wider source_x box is a different search
        cfg2 = _cfg().__class__  # noqa: F841 (keeps flake quiet)
        text = TEST_CFG.replace("source_x = {-0.1, 0.1}", "source_x = {-0.2, 0.2}")
        cfgw, _ = lint_text(text, backend="cpu", with_defaults=True)
        try:
            optimize(cfgw, backend=_backend(cfgw), de_overrides=_DE_SMALL,
                     record_population=False, checkpoint=path)
            raise AssertionError("changed bounds were not refused")
        except ValueError as exc:
            assert "fingerprint" in str(exc) or "search" in str(exc)
        # a changed budget is fine (execution-only key)
        cfgb = _cfg("DE_MAXITER = 999\n")
        res = optimize(cfgb, backend=_backend(cfgb), de_overrides=_DE_SMALL,
                       record_population=False, checkpoint=path)
        assert res.checkpoint.resumed_iteration is not None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_iteration_autosave_zero_keeps_only_the_final_state():
    d = _tmp()
    try:
        path = os.path.join(d, "g.pkl")
        cfg = _cfg("Iteration_autosave = 0\n")
        snaps = []
        ck = Checkpointer(path, on_save=snaps.append)
        optimize(cfg, backend=_backend(cfg), de_overrides=_DE_SMALL,
                 record_population=False, checkpoint=ck)
        assert ck.every == 0 and ck.saves == 1 and snaps == []
        assert ck.peek()["complete"] is True
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_key_is_a_schema_key_not_a_user_variable():
    cfg, issues = lint_text(TEST_CFG + "ITERATION_AUTOSAVE = 3\n",
                            backend="cpu", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    assert cfg.algorithm.get("Iteration_autosave") == 3
    assert not any(i.code == "var_unused" for i in issues), [str(i) for i in issues]
    cfg, issues = lint_text(TEST_CFG + "Iteration_autosave = -2\n",
                            backend="cpu", with_defaults=True)
    assert any(i.is_error for i in issues), "a negative cadence must be an error"


def test_fingerprint_covers_observations_and_fixed_values():
    """Editing the data or a fixed model value is a different search: the
    stored population energies were scored against the old ones."""
    from core.optimize.checkpoint import config_fingerprint
    from core.optimize.loss import LossConfig
    from core.optimize.problem import OptProblem

    def fp(text):
        cfg, issues = lint_text(text, backend="cpu", with_defaults=True)
        assert not any(i.is_error for i in issues), [str(i) for i in issues]
        return config_fingerprint(OptProblem(cfg), "cpu", LossConfig.from_cfg(cfg), "DE")

    base = fp(TEST_CFG)
    assert fp(TEST_CFG) == base
    changed = {
        "obs positions": TEST_CFG.replace("[-266.0, 0.4]", "[-266.5, 0.4]"),
        "obs magnifications": TEST_CFG.replace("[-35.6, 15.7", "[-35.0, 15.7"),
        "obs sigma": TEST_CFG.replace("[0.41, 0.86", "[0.41, 0.90"),
        "obs_x_flip": TEST_CFG.replace("obs_x_flip = False", "obs_x_flip = True"),
        "center_offset": TEST_CFG.replace("center_offset_x = 0.0", "center_offset_x = 0.01"),
        "fixed source_y": TEST_CFG.replace("source_y = 0.024", "source_y = 0.025"),
        "fixed component z": TEST_CFG.replace("'point', lens_z,", "'point', 0.3,"),
        "extra fixed component": TEST_CFG + "'point2': (2, 'point', lens_z, 1e5, 0.3, 0.3)\n",
        "a bound": TEST_CFG.replace("{-0.05, 0.05}", "{-0.06, 0.05}"),
        "auto_check": TEST_CFG + "auto_check = False\n",
    }
    for what, text in changed.items():
        assert fp(text) != base, f"{what} did not change the fingerprint"
    # execution-only keys may change between sessions
    for extra in ("DE_MAXITER = 999\n", "EARLY_STOP_PATIENCE = 5\n",
                  "Iteration_autosave = 3\n", "DE_WORKERS = 2\n",
                  "MCMC_NSTEPS = 10\n", "Draw_Graph = 0\n"):
        assert fp(TEST_CFG + extra) == base, f"{extra.strip()} changed the fingerprint"


def test_mag_type_fingerprints():
    """mag_type (V0.8.4) must not disturb a run written before it existed --
    the key has no materialised default and stays out of repr(loss_cfg) --
    while switching to flux ratios is a different search / distribution."""
    from core.mcmc.runner import _target_fingerprint
    from core.optimize.checkpoint import config_fingerprint
    from core.optimize.loss import LossConfig
    from core.optimize.problem import OptProblem

    def fps(text):
        cfg, issues = lint_text(text, backend="cpu", with_defaults=True)
        assert not any(i.is_error for i in issues), [str(i) for i in issues]
        problem, lc = OptProblem(cfg), LossConfig.from_cfg(cfg)
        return (config_fingerprint(problem, "cpu", lc, "DE"),
                _target_fingerprint(problem, "cpu", lc),
                _target_fingerprint(problem, "cpu", lc, legacy=True),
                repr(lc), sorted(cfg.obs))

    base = fps(TEST_CFG)
    # neither input of the hashes knows the key when the .dat does not: no
    # default lands in cfg.obs and repr(loss_cfg) has no such field (the
    # hashes themselves depend on the workspace's active cost-function preset,
    # so they are compared, not pinned)
    assert "mag_type" not in base[3] and "mag_type" not in base[4]

    ratio = fps(TEST_CFG + "mag_type = 'ratio'\n")
    for k, what in enumerate(("DE autosave", "MCMC chain", "legacy MCMC chain")):
        assert ratio[k] != base[k], f"mag_type = 'ratio' kept the {what} fingerprint"
    assert ratio[3] == base[3]                 # repr(loss_cfg) is not the carrier
    # the legacy MCMC hash ignores cfg.obs: spelling out the default keeps a
    # pre-V0.8.2 chain resumable, flux ratios do not
    assert fps(TEST_CFG + "mag_type = 'abs'\n")[2] == base[2]


def test_early_stopped_de_continues_only_when_the_criterion_is_relaxed():
    d = _tmp()
    try:
        path = os.path.join(d, "h.pkl")
        tight = DEConfig(maxiter=400, popsize=6, seed=1, early_stopping=True,
                         early_stop_patience=8, atol=1e-6, tol=1e-6)
        r1 = run_de(_rosen, _BOUNDS, tight, record_population=False,
                    checkpoint=Checkpointer(path, every=0))
        assert r1.converged and r1.nit < 400
        # same criterion -> already finished, no evaluations
        c = _Countdown(_rosen)
        r2 = run_de(c, _BOUNDS, tight, record_population=False,
                    checkpoint=Checkpointer(path, every=0))
        assert c.calls == 0 and r2.nit == r1.nit and r2.fun == r1.fun
        # patience raised -> the stop no longer holds; it continues from the
        # generation after the one it stopped at
        c = _Countdown(_rosen)
        loose = DEConfig(maxiter=400, popsize=6, seed=1, early_stopping=True,
                         early_stop_patience=60, atol=1e-6, tol=1e-6)
        r3 = run_de(c, _BOUNDS, loose, record_population=False,
                    checkpoint=Checkpointer(path, every=0))
        assert c.calls > 0 and r3.nit > r1.nit and r3.fun <= r1.fun
        assert [h["iteration"] for h in r3.history] == list(range(0, r3.history[-1]["iteration"] + 1))
        # early stopping switched off -> runs out the budget
        c = _Countdown(_rosen)
        off = DEConfig(maxiter=r3.nit + 5, popsize=6, seed=1, early_stopping=False)
        r4 = run_de(c, _BOUNDS, off, record_population=False,
                    checkpoint=Checkpointer(path, every=0))
        assert r4.nit == r3.nit + 6 and not r4.converged
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_history_populations_are_not_pickled():
    d = _tmp()
    try:
        path = os.path.join(d, "i.pkl")
        ck = Checkpointer(path, every=3)
        r = run_de(_rosen, _BOUNDS, DEConfig(maxiter=6, popsize=5, seed=1,
                                             early_stopping=False),
                   record_population=True, checkpoint=ck)
        assert all("population" in h for h in r.history[1:])
        stored = ck.peek()["history"]
        assert len(stored) == len(r.history)
        assert not any("population" in h for h in stored)
        assert [h["best_energy"] for h in stored] == [h["best_energy"] for h in r.history]
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# fine_tuning: per-stage checkpoints + the round-1 basin archive
# --------------------------------------------------------------------------- #

def test_fine_tuning_resume_is_exact():
    from core.optimize.fine_tuning import (resolve_fine_tuning, run_fine_tuning,
                                           stage_checkpoint_name)
    from test_fine_tuning import _BASE, _COMPS, _FT_LINE, _cfg as _ft_cfg, _fake

    def pipeline(checkpoint_dir=None, kill_at=None, hooks=None):
        cfg, _ = _ft_cfg(_BASE + _FT_LINE + _COMPS)
        spec, _, _ = resolve_fine_tuning(cfg)
        n = {"it": 0}

        def on_iter(it, pop, best, energies):
            n["it"] += 1
            if kill_at is not None and n["it"] >= kill_at:
                raise _Killed(f"killed after {n['it']} generations overall")

        stages = []
        return run_fine_tuning(
            cfg, backend=_fake(cfg), spec=spec, on_iteration=on_iter,
            stage_hook=lambda st, ch, r: stages.append((st, ch, float(r.loss))),
            log=lambda m: None, checkpoint_dir=checkpoint_dir,
            autosave_hook=(lambda st, ch, snap: hooks.append((st, ch, snap.iteration))
                           if hooks is not None else None)), stages

    plain, plain_stages = pipeline()
    # generations consumed by round 1 (the stage hooks fire in order, and the
    # iteration counter is cumulative): kill a few generations into round 2 so
    # the resume has to restore round 1's result AND its basin archive
    cfg0, _ = _ft_cfg(_BASE + _FT_LINE + _COMPS)
    spec0, _, _ = resolve_fine_tuning(cfg0)
    marks = {"n": 0, "round1": None}
    run_fine_tuning(
        cfg0, backend=_fake(cfg0), spec=spec0,
        on_iteration=lambda *_a: marks.__setitem__("n", marks["n"] + 1),
        stage_hook=lambda st, ch, r: (marks.__setitem__("round1", marks["n"])
                                      if st == "round1" else None),
        log=lambda m: None)
    kill_at = marks["round1"] + 3
    d = _tmp()
    try:
        hooks = []
        try:
            pipeline(checkpoint_dir=d, kill_at=kill_at, hooks=hooks)
            raise AssertionError("not killed")
        except _Killed:
            pass
        assert os.path.isfile(os.path.join(d, stage_checkpoint_name("round1", None)))
        assert any(st == "round1" for st, _c, _i in hooks), hooks
        resumed, resumed_stages = pipeline(checkpoint_dir=d, hooks=hooks)
        assert resumed.winner_chain == plain.winner_chain
        assert np.array_equal(resumed.winner.x, plain.winner.x)
        assert resumed.winner.loss == plain.winner.loss
        assert resumed_stages == plain_stages, (resumed_stages, plain_stages)
        assert [ch.seed_loss for ch in resumed.chains] == \
            [ch.seed_loss for ch in plain.chains]
        # everything is complete now: a third run replays instantly
        again, again_stages = pipeline(checkpoint_dir=d)
        assert again_stages == plain_stages
        assert again.winner.loss == plain.winner.loss
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
def _run_all() -> int:
    names = [n for n in sorted(globals()) if n.startswith("test_")]
    failed = 0
    for name in names:
        try:
            globals()[name]()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")
    print(f"{len(names) - failed}/{len(names)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
