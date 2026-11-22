"""Tests for the micro-image audit (auto_check) — plan T1-T4.

Runs the layer-1 audit against the five anchor runs committed under runs/
(iptf-nfw-pm-1234 / iptf-sie-pm-1234 / iptf-sie-king-1234 convict as fake
solutions; iptf-nfw-nfw-1234 and -loose must come out clean), plus the T4
scale test (mass/100, distance/10 synthetic model) and unit checks of the
pure-numpy cosmology against known values.

    python -m pytest core/tests/test_micro_audit.py
    python core/tests/test_micro_audit.py

The anchor tests need the vendored glafic binary and the runs/ directories;
they self-skip when either is missing.
"""
from __future__ import annotations

import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core import micro_audit as ma  # noqa: E402
from core.optimize.loss import LossConfig  # noqa: E402
from core.optimize.matching import assign_images, select_images  # noqa: E402
from core.optimize.scene import ObsData, Scene, SceneComponent  # noqa: E402
from core.verify import _read_glafic_point, find_glafic_bin  # noqa: E402


# --- shared fixtures --------------------------------------------------------

def _obs() -> ObsData:
    """The iPTF16geu observation set used by every anchor run
    (core/examples/images_data.dat; obs_x_flip=True)."""
    pos_mas = np.array([[-266.035, 0.427], [118.835, -221.927],
                        [238.324, 227.27], [-126.157, 319.719]])
    positions = np.zeros_like(pos_mas)
    positions[:, 0] = -pos_mas[:, 0] / 1000.0
    positions[:, 1] = pos_mas[:, 1] / 1000.0
    return ObsData(
        positions=positions,
        magnifications=np.array([-35.6, 15.7, -7.5, 9.1]),
        mag_errors=np.array([2.1, 1.3, 1.0, 1.1]),
        pos_sigma_mas=np.array([0.41, 0.86, 2.23, 3.11]),
        center_offset=(-0.01535, 0.0322),
    )


def _load_scene(run_dir: str) -> Scene:
    """Build a Scene from a runs/<name>/glafic_verify.input model snapshot."""
    scal: dict = {}
    comps: list[SceneComponent] = []
    point = None
    with open(os.path.join(run_dir, "glafic_verify.input"), encoding="utf-8") as fh:
        for raw in fh:
            parts = raw.split()
            if not parts or parts[0].startswith("#"):
                continue
            key = parts[0]
            if key == "lens":
                comps.append(SceneComponent(
                    parts[1], float(parts[2]), [float(v) for v in parts[3:10]]))
            elif key == "point":
                point = [float(v) for v in parts[1:4]]
            elif len(parts) == 2:
                try:
                    scal[key] = float(parts[1])
                except ValueError:
                    pass
    assert point is not None
    return Scene(
        omega=scal["omega"], lam=scal["lambda"], weos=scal["weos"],
        hubble=scal["hubble"],
        xmin=scal["xmin"], ymin=scal["ymin"], xmax=scal["xmax"],
        ymax=scal["ymax"], pix_ext=scal["pix_ext"], pix_poi=scal["pix_poi"],
        maxlev=int(scal["maxlev"]),
        source_z=point[0], source_x=point[1], source_y=point[2],
        components=comps,
    )


def _matched(run_dir: str, obs: ObsData):
    """(model_xy, mu, obs_idx) matched exactly as verify_with_glafic does,
    from the run's archived single-root glafic_verify_point.dat."""
    images = _read_glafic_point(os.path.join(run_dir, "glafic_verify_point.dat"))
    sel = select_images(images, obs.n)
    assert sel is not None
    pred_pos = np.array([[im[0], im[1]] for im in sel], dtype=float)
    pred_mag = np.array([im[2] for im in sel], dtype=float)
    matched_pos, mm, _delta, obs_idx = assign_images(
        obs.positions, pred_pos, pred_mag, obs.center_offset)
    model_xy = matched_pos - np.asarray(obs.center_offset, dtype=float)
    return model_xy, mm, obs_idx


def _ready(run_name: str):
    run_dir = os.path.join(_ROOT, "runs", run_name)
    if not os.path.isfile(os.path.join(run_dir, "glafic_verify.input")):
        print(f"  (skipped: {run_name} anchor missing)")
        return None
    if not find_glafic_bin():
        print("  (skipped: glafic binary not found)")
        return None
    return run_dir


def _audit(run_name: str, scene=None):
    run_dir = _ready(run_name)
    if run_dir is None:
        return None
    obs = _obs()
    model_xy, mm, obs_idx = _matched(run_dir, obs)
    if scene is None:
        scene = _load_scene(run_dir)
    with tempfile.TemporaryDirectory(prefix="micro_audit_test_") as tmp:
        return ma.micro_audit(scene, obs, model_xy, mm, obs_idx,
                              LossConfig(), tmp)


def _img4_entry(report: dict):
    """The entry matched to observed image 4 (obs index 3)."""
    return report["per_image"][3]


# --- unit checks (no glafic needed) ----------------------------------------

def test_cosmology_theta_e():
    # theta_E(1e8 Msun/h) at zl=0.216 / zs=0.409 is 26.8 mas (plan §6.1)
    dis = ma.Distances.build(0.3, 0.7, -1.0, 0.216, 0.409)
    te = float(ma.theta_e_point_arcsec(1.0e8, dis)) * 1000.0
    assert abs(te - 26.8) < 0.5, te
    # scaling: theta_E ~ sqrt(M)
    te4 = float(ma.theta_e_point_arcsec(1.0e4, dis)) * 1000.0
    assert abs(te4 - te / 100.0) < 1e-9


def test_theta_scale_dispatch():
    dis = ma.Distances.build(0.3, 0.7, -1.0, 0.216, 0.409)
    # point: pure theta_E
    ts = ma.theta_scale_mas("point", [1.0e6, 0.0, 0.0], dis)
    assert abs(ts - float(ma.theta_e_point_arcsec(1.0e6, dis)) * 1000.0) < 1e-12
    # king: max(theta_E, rc)
    ts = ma.theta_scale_mas("king", [1.0e2, 0, 0, 0, 0, 0.005, 1.5], dis)
    assert abs(ts - 5.0) < 1e-9          # rc = 5 mas dominates
    # sie: SIS Einstein radius from sigma; a main lens is way over the cap
    ts = ma.theta_scale_mas("sie", [160.0, 0, 0, 0, 0, 0.0], dis)
    assert ts > ma.SCALE_CAP_MAS
    # floor
    ts = ma.theta_scale_mas("point", [1.0, 0.0, 0.0], dis)
    assert ts == ma.SCALE_FLOOR_MAS
    # irregular layouts are not perturbers
    assert ma.theta_scale_mas("pert", [0.409, 0, 0, 0.01, 0, 0, 0], dis) is None


def test_perturber_gate():
    scene = Scene(omega=0.3, lam=0.7, weos=-1.0, hubble=0.7,
                  xmin=-0.5, ymin=-0.5, xmax=0.5, ymax=0.5,
                  pix_ext=0.01, pix_poi=0.2, maxlev=5,
                  source_z=0.409, source_x=0.0, source_y=0.0,
                  components=[
                      SceneComponent("sers", 0.216, [2.1e10, 0, 0, 0.3, 112, 0.39, 1.06]),
                      SceneComponent("anfw", 0.216, [3.6e11, 0, 0, 0.46, 26, 29, 0]),
                      SceneComponent("point", 0.216, [1.0e6, 0.1, 0.2]),
                  ])
    perts = ma.find_compact_perturbers(scene)
    assert len(perts) == 1 and perts[0].glafic_type == "point"
    # trigger rule: R_trig = 10 ts + 2 mas
    pert = perts[0]
    d_in = (pert.r_trig_mas - 0.1) / 1000.0
    assert ma.triggered(perts, 0.1 + d_in, 0.2) is not None
    assert ma.triggered(perts, 0.1 + (pert.r_trig_mas + 0.1) / 1000.0, 0.2) is None


def test_perturber_role_gate():
    """V0.7.2 role gate: lens-role components are never perturbers even when
    compact; the Nl/Ns suffix override wins in both directions."""
    base = dict(omega=0.3, lam=0.7, weos=-1.0, hubble=0.7,
                xmin=-0.5, ymin=-0.5, xmax=0.5, ymax=0.5,
                pix_ext=0.01, pix_poi=0.2, maxlev=5,
                source_z=0.409, source_x=0.0, source_y=0.0)
    # sigma=20 SIE is far below SCALE_CAP_MAS, but its schema category is
    # 'lens' -> exempt (exploration-phase candidates sampling a small galaxy
    # profile no longer pay the micro-solve)
    sie_small = SceneComponent("sie", 0.216, [20.0, 0, 0, 0.3, 45, 0.0])
    assert ma.find_compact_perturbers(Scene(**base, components=[sie_small])) == []
    # an explicit 's' suffix forces the size gate on a galaxy profile
    # (a satellite modeled as sie/sers near an image)
    sie_marked = SceneComponent("sie", 0.216, [20.0, 0, 0, 0.3, 45, 0.0],
                                category_override="substructure")
    perts = ma.find_compact_perturbers(Scene(**base, components=[sie_marked]))
    assert len(perts) == 1 and perts[0].glafic_type == "sie"
    # dual-use nfw defaults to substructure -> unmarked goes through the
    # size gate...
    nfw_small = SceneComponent("nfw", 0.216, [1.0e7, 0, 0, 0.3, 45, 10.0])
    assert len(ma.find_compact_perturbers(
        Scene(**base, components=[nfw_small]))) == 1
    # ...and an explicit 'l' suffix (declared main lens) exempts it
    nfw_lens = SceneComponent("nfw", 0.216, [1.0e7, 0, 0, 0.3, 45, 10.0],
                              category_override="lens")
    assert ma.find_compact_perturbers(Scene(**base, components=[nfw_lens])) == []
    # a compact point mass stays gated no matter what locks it (run1 case)
    pt = SceneComponent("point", 0.216, [1.0e6, 0.1, 0.2])
    assert len(ma.find_compact_perturbers(Scene(**base, components=[pt]))) == 1


# --- audit loss gates (V0.7.2) ----------------------------------------------

def test_audit_gate_chi2_convention():
    """The gate chi2 is the FIXED 1*chi2_pos + 1*chi2_mag convention:
    parity-insensitive, no penalties, immune to user LOSS_COEF settings."""
    obs = _obs()
    delta = np.zeros(4)
    mm = np.array([20.0, -15.0, 8.0, 9.0])
    oidx = np.arange(4)
    v = ma.audit_gate_chi2(delta, mm, obs, oidx)
    exp = float(np.sum(((np.abs(mm) - np.abs(obs.magnifications))
                        / obs.mag_errors) ** 2))
    assert abs(v - exp) < 1e-12, (v, exp)
    # positions at exactly 1 sigma add chi2_pos = n with weight 1 and no
    # over-tolerance penalty (the gate convention has penalty_pl = 0)
    v2 = ma.audit_gate_chi2(obs.pos_sigma_mas.copy(), mm, obs, oidx)
    assert abs(v2 - (exp + 4.0)) < 1e-9, (v2, exp)


def _gate_scene(ix, iy):
    """sers main lens + compact point mass right on top of (ix, iy)."""
    return Scene(omega=0.3, lam=0.7, weos=-1.0, hubble=0.7,
                 xmin=-0.5, ymin=-0.5, xmax=0.5, ymax=0.5,
                 pix_ext=0.01, pix_poi=0.2, maxlev=5,
                 source_z=0.409, source_x=0.0, source_y=0.0,
                 components=[
                     SceneComponent("sers", 0.216,
                                    [2.1e10, 0, 0, 0.3, 112, 0.39, 1.06]),
                     SceneComponent("point", 0.216, [1.0e6, ix + 0.0005, iy]),
                 ])


def test_gate2_cpu_skips_micro_solve():
    """apply_loss_gate=True: a candidate above AUDIT_GATE_CHI2 is scored
    unaudited (the solver must never be reached); default stays unconditional."""
    from core.optimize.objective import point_source_loss
    obs = _obs()
    imgs = _synthetic_images()
    # degrade images 1+2's magnifications: chi2 ~ 324 > 300 (the gate cap)
    bad = [(imgs[0][0], imgs[0][1], 5.0),
           (imgs[1][0], imgs[1][1], 2.0)] + imgs[2:]
    scene = _gate_scene(imgs[3][0], imgs[3][1])
    a = point_source_loss(bad, obs, LossConfig())
    b = ma.checked_point_source_loss(bad, obs, LossConfig(), scene, _no_solver,
                                     apply_loss_gate=True)
    assert a == b, (a, b)
    # same scene, gate off -> the trigger still runs the solve

    def solver(sc, box):
        ix, iy = imgs[3][0], imgs[3][1]
        return [(ix, iy, -9.0), (ix + 1e-3, iy, 16.0), (ix - 1e-3, iy, 15.0)]
    c = ma.checked_point_source_loss(bad, obs, LossConfig(), scene, solver)
    assert c != a
    # a competitive candidate (chi2 ~ 56 < 300) passes the gate and audits
    d = ma.checked_point_source_loss(imgs, obs, LossConfig(), scene, solver,
                                     apply_loss_gate=True)
    assert d != point_source_loss(imgs, obs, LossConfig())
    # OPTIMISTIC bound: a |mu| DEFICIT on the triggered image itself
    # (obs 35.6, single root 5 -> erased, remaining chi2 ~ 111 < 300) must
    # NOT block the micro-solve — the blend could erase exactly that deficit
    scene1 = _gate_scene(imgs[0][0], imgs[0][1])       # perturber on image 1

    def solver1(sc, box):
        ix, iy = imgs[0][0], imgs[0][1]
        return [(ix, iy, -20.0), (ix + 1e-3, iy, -15.6)]
    e = ma.checked_point_source_loss(bad, obs, LossConfig(), scene1, solver1,
                                     apply_loss_gate=True)
    assert e != point_source_loss(bad, obs, LossConfig())


def test_batched_audit_gates():
    """GPU in-loop gates: gate 1 (worse than previous-generation best) and
    gate 2 (fixed chi2 cap) skip the micro-solve; a would-be record breaker
    still reaches it. Pure-CPU exercise via a stubbed local solve."""
    from core.optimize.batched import BatchedGPUObjective
    from core.optimize.objective import point_source_loss

    obs = _obs()
    imgs = _synthetic_images()          # delta=0, gate chi2 ~ 56

    class _StubProblem:
        def __init__(self, scene):
            self._scene = scene

        def make_scene(self, cand):
            return self._scene

    scene = _gate_scene(imgs[3][0], imgs[3][1])
    obj = BatchedGPUObjective(_StubProblem(scene), obs, LossConfig())
    obj._cache = {"auto_check": True}
    calls = []

    def fake_flat(pend, pairs, arr_t, legacy_tensors):
        calls.append(len(pairs))        # leave mmag unchanged

    obj._flat_local_solve = fake_flat

    arr = np.zeros((1, 1))
    loss = np.empty(1)

    # competitive candidate (prev best = inf, chi2 < 300) -> audited
    obj._losses_for_chunk(arr, [imgs], 0, loss)
    assert calls, "competitive candidate must reach the micro-solve"
    assert not getattr(obj, "_audit_warned", False)

    # gate 1: previous-generation best is better -> scored unaudited
    calls.clear()
    obj._gate_best = 10.0               # candidate loss ~ 56
    obj._losses_for_chunk(arr, [imgs], 0, loss)
    assert not calls
    assert loss[0] == point_source_loss(imgs, obs, LossConfig())

    # gate 2: chi2 ~ 324 > 300 -> scored unaudited even against prev best =
    # inf (the deficits sit on images 1+2, far from the triggered image 4,
    # so the optimistic bound gives no relief)
    calls.clear()
    obj._gate_best = float("inf")
    bad = [(imgs[0][0], imgs[0][1], 5.0),
           (imgs[1][0], imgs[1][1], 2.0)] + imgs[2:]
    obj._losses_for_chunk(arr, [bad], 0, loss)
    assert not calls
    assert loss[0] == point_source_loss(bad, obs, LossConfig())
    assert not getattr(obj, "_audit_warned", False)

    # OPTIMISTIC bound: the same >300 chi2 with the img1 deficit ON the
    # triggered image must be audited — the blend could erase it (erased,
    # the remaining img2 term leaves ~ 111 < 300)
    scene1 = _gate_scene(imgs[0][0], imgs[0][1])       # perturber on image 1
    obj1 = BatchedGPUObjective(_StubProblem(scene1), obs, LossConfig())
    obj1._cache = {"auto_check": True}
    calls1 = []
    obj1._flat_local_solve = (
        lambda pend, pairs, arr_t, legacy_tensors: calls1.append(len(pairs)))
    obj1._losses_for_chunk(arr, [bad], 0, loss)
    assert calls1, "deficit on the triggered image must reach the micro-solve"
    # ... and gate 1 gets the same relief: prev best beats the raw base but
    # not the optimistic bound -> still audited (img1-only deficit: raw base
    # ~ 213 > 10, optimistic ~ 0.5 < 10)
    calls1.clear()
    obj1._gate_best = 10.0
    bad1 = [(imgs[0][0], imgs[0][1], 5.0)] + imgs[1:]
    obj1._losses_for_chunk(arr, [bad1], 0, loss)
    assert calls1
    assert not getattr(obj1, "_audit_warned", False)

    # the gate-1 reference only moves at generation boundaries
    obj._note_generation(np.array([3.0]))
    assert obj._gate_best == 3.0
    # audit_gates=False (the MCMC wrapper) ignores both gates
    obj2 = BatchedGPUObjective(_StubProblem(scene), obs, LossConfig(),
                               audit_gates=False)
    obj2._cache = {"auto_check": True}
    calls2 = []
    obj2._flat_local_solve = (
        lambda pend, pairs, arr_t, legacy_tensors: calls2.append(len(pairs)))
    obj2._gate_best = 10.0              # would gate-1-skip if gates were on
    obj2._losses_for_chunk(arr, [imgs], 0, loss)
    assert calls2


def test_strict_gate_cpu_actual_chi2():
    """auto_check=2 on the CPU path: the gate uses the ACTUAL fixed chi2 —
    a |mu| deficit ON the triggered image no longer buys optimistic relief."""
    import core.micro_audit as ma
    from core.optimize.objective import point_source_loss

    obs = _obs()
    imgs = _synthetic_images()
    # deficits on images 1+2, perturber on image 1: actual chi2 ~ 324 > 300
    # but the optimistic bound erases the triggered img1 term (~ 111 left)
    # -> True audits, 2 skips
    bad = [(imgs[0][0], imgs[0][1], 5.0),
           (imgs[1][0], imgs[1][1], 2.0)] + imgs[2:]
    scene1 = _gate_scene(imgs[0][0], imgs[0][1])

    def solver1(sc, box):
        ix, iy = imgs[0][0], imgs[0][1]
        return [(ix, iy, -20.0), (ix + 1e-3, iy, -15.6)]

    plain = point_source_loss(bad, obs, LossConfig())
    audited = ma.checked_point_source_loss(bad, obs, LossConfig(), scene1,
                                           solver1, apply_loss_gate=True)
    strict = ma.checked_point_source_loss(bad, obs, LossConfig(), scene1,
                                          solver1, apply_loss_gate=2)
    assert audited != plain, "optimistic mode must still audit the deficit"
    assert strict == plain, "strict mode must skip on the actual chi2"

    # a competitive candidate (chi2 ~ 56 < 300) is audited in BOTH modes
    scene4 = _gate_scene(imgs[3][0], imgs[3][1])

    def solver4(sc, box):
        ix, iy = imgs[3][0], imgs[3][1]
        return [(ix, iy, 9.0), (ix + 1e-3, iy, 16.0)]

    good_plain = point_source_loss(imgs, obs, LossConfig())
    for gate in (True, 2):
        v = ma.checked_point_source_loss(imgs, obs, LossConfig(), scene4,
                                         solver4, apply_loss_gate=gate)
        assert v != good_plain, gate


def test_batched_audit_gates_strict():
    """auto_check=2 on the batched path: both gates run on the candidate's
    ACTUAL values — plain loss must strictly beat the previous generation's
    best AND the actual fixed chi2 must be within the cap."""
    from core.optimize.batched import BatchedGPUObjective
    from core.optimize.objective import point_source_loss

    obs = _obs()
    imgs = _synthetic_images()

    class _StubProblem:
        def __init__(self, scene):
            self._scene = scene

        def make_scene(self, cand):
            return self._scene

    def _strict_obj(scene, **kw):
        obj = BatchedGPUObjective(_StubProblem(scene), obs, LossConfig(), **kw)
        obj._cache = {"auto_check": True, "auto_check_strict": True}
        obj._calls = []
        obj._flat_local_solve = (
            lambda pend, pairs, arr_t, legacy_tensors:
            obj._calls.append(len(pairs)))
        return obj

    arr = np.zeros((1, 1))
    loss = np.empty(1)
    plain = point_source_loss(imgs, obs, LossConfig())

    # competitive candidate (prev best = inf, chi2 ~ 56) -> audited
    obj = _strict_obj(_gate_scene(imgs[3][0], imgs[3][1]))
    obj._losses_for_chunk(arr, [imgs], 0, loss)
    assert obj._calls

    # strict gate 1: equal to the previous best is NOT better -> skipped
    obj._calls.clear()
    obj._gate_best = plain
    obj._losses_for_chunk(arr, [imgs], 0, loss)
    assert not obj._calls
    assert loss[0] == plain
    # ... strictly better -> audited again
    obj._calls.clear()
    obj._gate_best = plain + 1e-6
    obj._losses_for_chunk(arr, [imgs], 0, loss)
    assert obj._calls

    # strict gate 2: deficits on images 1+2 with the perturber on image 1
    # (actual chi2 ~ 324 > 300) are skipped — no optimistic relief in this
    # mode (the optimistic-bound test above asserts the same candidate IS
    # audited under auto_check=1)
    bad = [(imgs[0][0], imgs[0][1], 5.0),
           (imgs[1][0], imgs[1][1], 2.0)] + imgs[2:]
    obj1 = _strict_obj(_gate_scene(imgs[0][0], imgs[0][1]))
    obj1._losses_for_chunk(arr, [bad], 0, loss)
    assert not obj1._calls
    assert loss[0] == point_source_loss(bad, obs, LossConfig())

    # audit_gates=False (the MCMC wrapper) ignores strict gates too
    obj2 = _strict_obj(_gate_scene(imgs[3][0], imgs[3][1]), audit_gates=False)
    obj2._gate_best = 10.0
    obj2._losses_for_chunk(arr, [imgs], 0, loss)
    assert obj2._calls


# --- mag_type = 'ratio': the gates in the flux-ratio convention --------------

def _ratio_obs() -> ObsData:
    """The same four images, with flux ratios instead of magnifications:
    exactly the ratios of the synthetic images' |mu| (20 : 15 : 8 : 9)."""
    o = _obs()
    return ObsData(positions=o.positions,
                   magnifications=np.array([1.0, 0.75, 0.40, 0.45]),
                   mag_errors=np.full(4, 0.02),
                   pos_sigma_mas=o.pos_sigma_mas, center_offset=o.center_offset)


def test_audit_gate_chi2_ratio_convention():
    """With flux ratios the gate must use the free-normalisation chi2:
    scoring ratios against |mu| puts every candidate at ~1e6 and switches the
    in-loop audit off."""
    from core.optimize.loss import flux_norm
    obs = _ratio_obs()
    oidx = np.arange(4)
    mm = np.array([20.0, -15.0, 8.0, 9.0])                # the exact ratios
    assert ma.audit_gate_chi2(np.zeros(4), mm, obs, oidx, "ratio") < 1e-18
    assert ma.audit_gate_chi2(np.zeros(4), mm, obs, oidx) > 1.0e5   # 'abs'
    # a real misfit, against the closed form
    off = np.array([20.0, -15.0, 8.0, 13.0])
    n = flux_norm(off, obs.magnifications, obs.mag_errors)
    exp = float(np.sum(((n * np.abs(off) - obs.magnifications)
                        / obs.mag_errors) ** 2))
    v = ma.audit_gate_chi2(np.zeros(4), off, obs, oidx, "ratio")
    assert abs(v - exp) < 1e-9 * exp and exp > 10.0, (v, exp)
    # positions add chi2_pos with weight 1, no penalty (the fixed convention)
    v2 = ma.audit_gate_chi2(obs.pos_sigma_mas.copy(), off, obs, oidx, "ratio")
    assert abs(v2 - (exp + 4.0)) < 1e-9 * exp


def test_optimistic_mags_is_a_true_lower_bound():
    """'ratio': triggered rows go onto the line through the untriggered ones.
    Refitting everything returns that same normalisation, the triggered terms
    vanish, and no Sigma|mu| substitution can score lower."""
    from core.optimize.loss import flux_norm
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(3, 6))
        mu = rng.choice([-1.0, 1.0], n) * rng.uniform(2.0, 40.0, n)
        f = rng.uniform(0.1, 1.0, n)
        e = rng.uniform(0.02, 0.08, n)
        k = int(rng.integers(1, n))                       # >= 1 untriggered row
        trig = rng.choice(n, size=k, replace=False)
        rest = np.setdiff1d(np.arange(n), trig)
        opt = ma.optimistic_mags(mu, f, e, trig, "ratio")
        n_u = flux_norm(mu[rest], f[rest], e[rest])
        assert np.array_equal(opt[rest], mu[rest])        # untouched
        assert abs(flux_norm(opt, f, e) - n_u) < 1e-12 * n_u
        chi = float(np.sum(((flux_norm(opt, f, e) * np.abs(opt) - f) / e) ** 2))
        chi_u = float(np.sum(((n_u * np.abs(mu[rest]) - f[rest]) / e[rest]) ** 2))
        assert abs(chi - chi_u) < 1e-9 * max(chi_u, 1.0), (chi, chi_u)
        for _t in range(25):                              # any blend: |mu| only grows
            x = mu.copy()
            x[trig] = np.abs(x[trig]) * rng.uniform(1.0, 60.0, k)
            audited = float(np.sum(((flux_norm(x, f, e) * np.abs(x) - f) / e) ** 2))
            assert audited >= chi_u * (1.0 - 1e-12), (audited, chi_u)
    # every row triggered: nothing fixes the scale -> the observed ratios
    mu = np.array([20.0, -15.0, 8.0])
    f = np.array([1.0, -0.7, 0.4])
    e = np.full(3, 0.05)
    assert np.array_equal(ma.optimistic_mags(mu, f, e, [0, 1, 2], "ratio"), f)
    # 'abs' (and no trigger) keep the historical behaviour: pred := obs
    assert np.array_equal(ma.optimistic_mags(mu, f, e, [1]), [20.0, -0.7, 8.0])
    assert np.array_equal(ma.optimistic_mags(mu, f, e, [], "ratio"), mu)


def test_ratio_gates_cpu():
    """checked_point_source_loss under mag_type = 'ratio': a candidate that
    fits the ratios is audited (it never was while the gate read the ratios as
    |mu|), a hopeless one is skipped, and the optimistic bound still rescues
    a deficit that sits on the triggered image."""
    from core.optimize.objective import point_source_loss
    obs = _ratio_obs()
    lc = LossConfig(mag_type="ratio")
    imgs = _synthetic_images()                            # ratios exact, delta 0

    scene4 = _gate_scene(imgs[3][0], imgs[3][1])          # perturber on image 4

    def solver4(sc, box):
        ix, iy = imgs[3][0], imgs[3][1]
        return [(ix, iy, 9.0), (ix + 1e-3, iy, 16.0)]

    plain = point_source_loss(imgs, obs, lc)
    assert plain < 1e-12
    for gate in (False, True, 2):
        v = ma.checked_point_source_loss(imgs, obs, lc, scene4, solver4,
                                         apply_loss_gate=gate)
        assert v > 1.0, (gate, v)                         # audited: 9 -> 25
    # the same data read as magnifications: gate chi2 ~ 1e6, never audited
    abs_lc = LossConfig()
    assert (ma.checked_point_source_loss(imgs, obs, abs_lc, scene4, _no_solver,
                                         apply_loss_gate=True)
            == point_source_loss(imgs, obs, abs_lc))

    # a misfit on the UNTRIGGERED images 1+2: no relief, skipped unaudited
    bad = [(imgs[0][0], imgs[0][1], 5.0),
           (imgs[1][0], imgs[1][1], 2.0)] + imgs[2:]
    for gate in (True, 2):
        assert (ma.checked_point_source_loss(bad, obs, lc, scene4, _no_solver,
                                             apply_loss_gate=gate)
                == point_source_loss(bad, obs, lc))

    # a deficit ON the triggered image 1 (|mu| 5 instead of 20): the actual
    # ratio chi2 is ~1300, but erased it leaves the other three exact -> the
    # optimistic gate audits, the strict one does not
    bad1 = [(imgs[0][0], imgs[0][1], 5.0)] + imgs[1:]
    scene1 = _gate_scene(imgs[0][0], imgs[0][1])
    oidx = np.arange(4)
    mm1 = np.array([5.0, -15.0, 8.0, 9.0])
    assert ma.audit_gate_chi2(np.zeros(4), mm1, obs, oidx, "ratio") > ma.AUDIT_GATE_CHI2
    assert ma.audit_gate_chi2(
        np.zeros(4), ma.optimistic_mags(mm1, obs.magnifications, obs.mag_errors,
                                        [0], "ratio"), obs, oidx, "ratio") < 1e-12

    def solver1(sc, box):
        ix, iy = imgs[0][0], imgs[0][1]
        return [(ix, iy, 5.0), (ix + 1e-3, iy, -15.0)]    # the blend: 20

    plain1 = point_source_loss(bad1, obs, lc)
    audited = ma.checked_point_source_loss(bad1, obs, lc, scene1, solver1,
                                           apply_loss_gate=True)
    strict = ma.checked_point_source_loss(bad1, obs, lc, scene1, solver1,
                                          apply_loss_gate=2)
    assert plain1 > 1000.0 and audited < 1e-12, (plain1, audited)
    assert strict == plain1


def test_ratio_gates_batched():
    """The same three cases on the batched path (stubbed local solve), plus
    gate 1 against the previous generation's best."""
    from core.optimize.batched import BatchedGPUObjective
    from core.optimize.objective import point_source_loss

    obs = _ratio_obs()
    lc = LossConfig(mag_type="ratio")
    imgs = _synthetic_images()
    bad = [(imgs[0][0], imgs[0][1], 5.0),
           (imgs[1][0], imgs[1][1], 2.0)] + imgs[2:]
    bad1 = [(imgs[0][0], imgs[0][1], 5.0)] + imgs[1:]

    class _StubProblem:
        def __init__(self, scene):
            self._scene = scene

        def make_scene(self, cand):
            return self._scene

    def _obj(scene, loss_cfg=lc, strict=False):
        obj = BatchedGPUObjective(_StubProblem(scene), obs, loss_cfg)
        obj._cache = {"auto_check": True, "auto_check_strict": strict}
        obj._calls = []
        obj._flat_local_solve = (
            lambda pend, pairs, arr_t, legacy_tensors:
            obj._calls.append(len(pairs)))
        return obj

    arr = np.zeros((1, 1))
    loss = np.empty(1)
    scene4 = _gate_scene(imgs[3][0], imgs[3][1])
    scene1 = _gate_scene(imgs[0][0], imgs[0][1])

    for strict in (False, True):
        # a candidate that fits the ratios reaches the micro-solve ...
        obj = _obj(scene4, strict=strict)
        obj._losses_for_chunk(arr, [imgs], 0, loss)
        assert obj._calls, strict
        assert not getattr(obj, "_audit_warned", False)
        # ... a misfit on the untriggered images does not
        obj = _obj(scene4, strict=strict)
        obj._losses_for_chunk(arr, [bad], 0, loss)
        assert not obj._calls, strict
        assert loss[0] == point_source_loss(bad, obs, lc)
        assert not getattr(obj, "_audit_warned", False)

    # read as magnifications the same data never reached it (gate chi2 ~ 1e6)
    obj = _obj(scene4, loss_cfg=LossConfig())
    obj._losses_for_chunk(arr, [imgs], 0, loss)
    assert not obj._calls

    # a deficit on the triggered image: audited optimistically -- also against
    # a previous-generation best of 10 (plain loss ~1300, bound ~0) -- but
    # skipped by the strict gates
    obj = _obj(scene1)
    obj._losses_for_chunk(arr, [bad1], 0, loss)
    assert obj._calls
    obj._calls.clear()
    obj._gate_best = 10.0
    obj._losses_for_chunk(arr, [bad1], 0, loss)
    assert obj._calls
    assert not getattr(obj, "_audit_warned", False)
    obj = _obj(scene1, strict=True)
    obj._losses_for_chunk(arr, [bad1], 0, loss)
    assert not obj._calls
    assert loss[0] == point_source_loss(bad1, obs, lc)
    # gate 1 without relief: the exact candidate (loss 0) cannot beat a
    # previous best of -1
    obj = _obj(scene4)
    obj._gate_best = -1.0
    obj._losses_for_chunk(arr, [imgs], 0, loss)
    assert not obj._calls


def test_auto_check_mode_mapping():
    """The shared auto_check -> mode mapping every rail plumbs through."""
    import core.micro_audit as ma
    assert ma.auto_check_mode({}) == 1                      # hidden default
    assert ma.auto_check_mode({"auto_check": True}) == 1
    assert ma.auto_check_mode({"auto_check": 1}) == 1
    assert ma.auto_check_mode({"auto_check": False}) == 0
    assert ma.auto_check_mode({"auto_check": 0}) == 0
    assert ma.auto_check_mode({"auto_check": 2}) == 2
    assert ma.auto_check_mode({"auto_check": 2.0}) == 2     # parser floats


def test_auto_check2_reaches_batched_cache():
    """auto_check = 2 in a real .dat must arrive in the REAL batched cache as
    auto_check_strict — guards the plumbing (a reverted call site would
    otherwise degrade to optimistic mode with the suite green). Skips loudly
    when torch/CUDA is unavailable."""
    from core.format import lint_text
    from core.optimize.loss import LossConfig as _LC
    from core.optimize.problem import OptProblem
    from core.optimize.scene import build_obs

    cfg, issues = lint_text(_VALIDATE_BASE + "auto_check = 2\n",
                            backend="cpu", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    prob = OptProblem(cfg)
    obs = build_obs(cfg)
    try:
        from core.optimize.batched import BatchedGPUObjective, can_batch_gpu
        ok, reason = can_batch_gpu(cfg)
        assert ok, reason
        obj = BatchedGPUObjective(prob, obs, _LC.from_cfg(cfg))
        obj._build_cache()
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001 — no torch/CUDA on this machine
        print(f"  [skip] batched cache plumbing (torch/CUDA unavailable: "
              f"{exc})")
        return
    assert obj._cache["auto_check_strict"] is True
    assert obj._cache["auto_check"] is True


_VALIDATE_BASE = """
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
'sie1': (1, 'sie', lens_z, {150, 250}, 0.0, 0.0)
"""


def test_auto_check_validation():
    """auto_check accepts True/False/0/1/2; everything else is an ERROR."""
    from core.format import lint_text

    for ok in ("True", "False", "0", "1", "2"):
        cfg, issues = lint_text(_VALIDATE_BASE + f"auto_check = {ok}\n",
                                backend="cpu", with_defaults=True)
        assert not any(i.is_error for i in issues), (ok, [str(i) for i in issues])
    for nok in ("3", "'always'", "-1", "{0, 2}"):
        cfg, issues = lint_text(_VALIDATE_BASE + f"auto_check = {nok}\n",
                                backend="cpu", with_defaults=True)
        assert any(i.is_error and i.code == "bad_auto_check" for i in issues), nok


# --- T1: nfw+pm conviction --------------------------------------------------

def test_t1_nfw_pm_fake_solution():
    rep = _audit("iptf-nfw-pm-1234")
    if rep is None:
        return
    e = _img4_entry(rep)
    assert e["n_micro"] == 4, e
    assert abs(e["sum_abs_mu"] - 41.2) / 41.2 < 0.05, e["sum_abs_mu"]
    assert e["trigger"] is not None and e["trigger"]["type"] == "point"
    assert rep["fake_solution"] is True
    assert rep["physical_loss"] is not None and rep["physical_loss"] > 100.0


# --- T2: sie+pm / sie+king convictions --------------------------------------

def test_t2_sie_pm():
    rep = _audit("iptf-sie-pm-1234")
    if rep is None:
        return
    e = _img4_entry(rep)
    assert e["n_micro"] == 4, e
    assert abs(e["sum_abs_mu"] - 38.9) / 38.9 < 0.05, e["sum_abs_mu"]
    assert rep["fake_solution"] is True


def test_t2_sie_king():
    rep = _audit("iptf-sie-king-1234")
    if rep is None:
        return
    e = _img4_entry(rep)
    assert e["n_micro"] == 3, e
    assert abs(e["sum_abs_mu"] - 45.4) / 45.4 < 0.05, e["sum_abs_mu"]
    assert rep["fake_solution"] is True


# --- T3: legal demagnified-saddle solutions must come out clean --------------

def _assert_clean(rep: dict):
    for e in rep["per_image"]:
        assert e["n_micro"] == 1, e
    assert rep["fake_solution"] is False
    # physical_loss recomputed from single roots stays close to a direct
    # ml_loss of the same values (identical inputs => tiny numerical drift)
    assert rep["physical_loss"] is not None


def test_t3_nfw_nfw_clean():
    rep = _audit("iptf-nfw-nfw-1234")
    if rep is None:
        return
    _assert_clean(rep)


def test_t3_nfw_nfw_loose_clean():
    rep = _audit("iptf-nfw-nfw-1234-loose")
    if rep is None:
        return
    _assert_clean(rep)


# --- T4: adaptive-scale test (M/100, d/10) ----------------------------------

def test_t4_scaled_perturber():
    run_dir = _ready("iptf-nfw-pm-1234")
    if run_dir is None:
        return
    obs = _obs()
    model_xy, mm, obs_idx = _matched(run_dir, obs)
    scene = _load_scene(run_dir)
    # The self-similar scaling anchor is the MACRO image position (the
    # flux-weighted centroid of the original micro cluster), not the old
    # single-root position: theta_E scales with sqrt(M), so placing the
    # perturber at centroid + (offset/10) with M/100 shrinks the whole
    # 4-root structure by 10x around the macro image.
    rep0 = _audit("iptf-nfw-pm-1234")
    roots0 = np.array(_img4_entry(rep0)["roots"], dtype=float)
    w = np.abs(roots0[:, 2])
    cen = (roots0[:, :2] * w[:, None]).sum(axis=0) / w.sum()
    pm = scene.components[-1]
    assert pm.glafic_type == "point"
    ex, ey = pm.params[1] - cen[0], pm.params[2] - cen[1]
    pm.params[0] = pm.params[0] / 100.0          # theta_E -> /10
    pm.params[1] = cen[0] + ex / 10.0            # offset from macro image /10
    pm.params[2] = cen[1] + ey / 10.0
    with tempfile.TemporaryDirectory(prefix="micro_audit_t4_") as tmp:
        rep = ma.micro_audit(scene, obs, model_xy, mm, obs_idx,
                             LossConfig(), tmp)
    e = _img4_entry(rep)
    # The point of T4 is that the ADAPTIVE box still resolves the full
    # 4-root cluster at a 10x smaller theta_E. The scaling is not exactly
    # self-similar (the macro Jacobian has a gradient across the original
    # ~1 mas cluster; at 1/10 scale the local field is more uniform), so
    # Sigma|mu| lands near, not at, the original 41: measured 34.4. Assert
    # the cluster is fully resolved and far brighter than the |mu|~9 root.
    assert e["n_micro"] == 4, e
    assert 28.0 < e["sum_abs_mu"] < 55.0, e["sum_abs_mu"]
    assert rep["fake_solution"] is True


# --- T6 (unit): no-trigger paths are value-identical to the plain loss -------

def _synthetic_images():
    """Model-frame images that pair 1:1 with the observed positions
    (pred + center_offset == obs exactly, so delta == 0)."""
    obs = _obs()
    co = np.asarray(obs.center_offset, dtype=float)
    model = obs.positions - co
    mags = [20.0, -15.0, 8.0, 9.0]
    return [(float(x), float(y), m) for (x, y), m in zip(model, mags)]


def _no_solver(scene, box):  # pragma: no cover - must never be called
    raise AssertionError("solver called although nothing triggered")


def test_t6_no_perturber_identical():
    from core.optimize.objective import point_source_loss
    obs = _obs()
    scene = Scene(omega=0.3, lam=0.7, weos=-1.0, hubble=0.7,
                  xmin=-0.5, ymin=-0.5, xmax=0.5, ymax=0.5,
                  pix_ext=0.01, pix_poi=0.2, maxlev=5,
                  source_z=0.409, source_x=0.0, source_y=0.0,
                  components=[SceneComponent(
                      "sers", 0.216, [2.1e10, 0, 0, 0.3, 112, 0.39, 1.06])])
    imgs = _synthetic_images()
    a = point_source_loss(imgs, obs, LossConfig())
    b = ma.checked_point_source_loss(imgs, obs, LossConfig(), scene, _no_solver)
    assert a == b, (a, b)


def test_t6_far_perturber_identical():
    from core.optimize.objective import point_source_loss
    obs = _obs()
    # a compact point mass, but hundreds of mas from every image
    scene = Scene(omega=0.3, lam=0.7, weos=-1.0, hubble=0.7,
                  xmin=-0.5, ymin=-0.5, xmax=0.5, ymax=0.5,
                  pix_ext=0.01, pix_poi=0.2, maxlev=5,
                  source_z=0.409, source_x=0.0, source_y=0.0,
                  components=[
                      SceneComponent("sers", 0.216, [2.1e10, 0, 0, 0.3, 112, 0.39, 1.06]),
                      SceneComponent("point", 0.216, [1.0e6, 0.0, 0.0]),
                  ])
    assert ma.find_compact_perturbers(scene)
    imgs = _synthetic_images()
    a = point_source_loss(imgs, obs, LossConfig())
    b = ma.checked_point_source_loss(imgs, obs, LossConfig(), scene, _no_solver)
    assert a == b, (a, b)


def test_t6_triggered_substitutes_sum_mu():
    from core.optimize.objective import point_source_loss
    obs = _obs()
    imgs = _synthetic_images()
    # perturber right on top of image 4 (model frame)
    ix, iy = imgs[3][0], imgs[3][1]
    scene = Scene(omega=0.3, lam=0.7, weos=-1.0, hubble=0.7,
                  xmin=-0.5, ymin=-0.5, xmax=0.5, ymax=0.5,
                  pix_ext=0.01, pix_poi=0.2, maxlev=5,
                  source_z=0.409, source_x=0.0, source_y=0.0,
                  components=[
                      SceneComponent("sers", 0.216, [2.1e10, 0, 0, 0.3, 112, 0.39, 1.06]),
                      SceneComponent("point", 0.216, [1.0e6, ix + 0.0005, iy]),
                  ])

    def solver(sc, box):
        # a fake 3-root cluster around the triggered image (1 mas apart, above
        # the theta_scale/10 = 0.27 mas merge tolerance)
        return [(ix, iy, -9.0), (ix + 1e-3, iy, 16.0), (ix - 1e-3, iy, 15.0)]

    a = point_source_loss(imgs, obs, LossConfig())
    b = ma.checked_point_source_loss(imgs, obs, LossConfig(), scene, solver)
    assert b != a
    # image 4 magnification must have been scored as sum|mu| = 40
    from core.optimize.loss import ml_loss
    from core.optimize.matching import assign_images
    pred_pos = np.array([[im[0], im[1]] for im in imgs])
    pred_mag = np.array([im[2] for im in imgs], dtype=float)
    _, mm, delta, oi = assign_images(obs.positions, pred_pos, pred_mag,
                                     obs.center_offset)
    mm2 = mm.copy()
    mm2[3] = 40.0
    expect = float(ml_loss(delta, mm2, obs.magnifications[oi],
                           obs.mag_errors[oi], obs.pos_sigma_mas[oi],
                           LossConfig()))
    assert abs(b - expect) < 1e-12, (b, expect)


def test_t6_global_mag_cut_never_filters_cluster_roots():
    """ignore_global_mag drops faint MAIN-finder images, but the audit's
    Sigma|mu| must keep summing arbitrarily faint micro-roots (V0.7.3)."""
    obs = _obs()
    imgs = _synthetic_images()
    ix, iy = imgs[3][0], imgs[3][1]
    scene = Scene(omega=0.3, lam=0.7, weos=-1.0, hubble=0.7,
                  xmin=-0.5, ymin=-0.5, xmax=0.5, ymax=0.5,
                  pix_ext=0.01, pix_poi=0.2, maxlev=5,
                  source_z=0.409, source_x=0.0, source_y=0.0,
                  components=[
                      SceneComponent("sers", 0.216, [2.1e10, 0, 0, 0.3, 112, 0.39, 1.06]),
                      SceneComponent("point", 0.216, [1.0e6, ix + 0.0005, iy]),
                  ])

    def solver(sc, box):
        # two of the three roots sit BELOW the global cut; all must be summed
        return [(ix, iy, -9.0), (ix + 1e-3, iy, 0.2), (ix - 1e-3, iy, 0.3)]

    lc = LossConfig(ignore_global_mag=0.5)
    b = ma.checked_point_source_loss(imgs, obs, lc, scene, solver)
    from core.optimize.loss import ml_loss
    from core.optimize.matching import assign_images
    pred_pos = np.array([[im[0], im[1]] for im in imgs])
    pred_mag = np.array([im[2] for im in imgs], dtype=float)
    _, mm, delta, oi = assign_images(obs.positions, pred_pos, pred_mag,
                                     obs.center_offset)
    mm2 = mm.copy()
    mm2[3] = 9.5                       # |−9.0| + |0.2| + |0.3|
    expect = float(ml_loss(delta, mm2, obs.magnifications[oi],
                           obs.mag_errors[oi], obs.pos_sigma_mas[oi], lc))
    assert abs(b - expect) < 1e-12, (b, expect)


def test_t6_global_mag_cut_spares_protected_seed_root():
    """A single FAINT root inside a perturber's trigger zone must survive the
    ignore_global_mag cut so the audit can measure its cluster Sigma|mu| —
    otherwise the true solution is rejected while bright-rooted fakes pass
    (the blind spot the guard exists to close)."""
    obs = _obs()
    imgs = _synthetic_images()
    ix, iy = imgs[3][0], imgs[3][1]
    # image 4's single root is BELOW the cut; its cluster is bright
    imgs = imgs[:3] + [(ix, iy, 0.3)]
    scene = Scene(omega=0.3, lam=0.7, weos=-1.0, hubble=0.7,
                  xmin=-0.5, ymin=-0.5, xmax=0.5, ymax=0.5,
                  pix_ext=0.01, pix_poi=0.2, maxlev=5,
                  source_z=0.409, source_x=0.0, source_y=0.0,
                  components=[
                      SceneComponent("sers", 0.216, [2.1e10, 0, 0, 0.3, 112, 0.39, 1.06]),
                      SceneComponent("point", 0.216, [1.0e6, ix + 0.0005, iy]),
                  ])

    def solver(sc, box):
        return [(ix, iy, -3.0), (ix + 1e-3, iy, 3.5), (ix - 1e-3, iy, 3.0)]

    lc = LossConfig(ignore_global_mag=0.5)
    b = ma.checked_point_source_loss(imgs, obs, lc, scene, solver)
    from core.optimize.objective import INVALID_LOSS
    assert b < INVALID_LOSS            # NOT rejected: the seed was protected
    from core.optimize.loss import ml_loss
    from core.optimize.matching import assign_images
    pred_pos = np.array([[im[0], im[1]] for im in imgs])
    pred_mag = np.array([im[2] for im in imgs], dtype=float)
    _, mm, delta, oi = assign_images(obs.positions, pred_pos, pred_mag,
                                     obs.center_offset)
    mm2 = mm.copy()
    mm2[3] = 9.5                       # |−3.0| + |3.5| + |3.0|
    expect = float(ml_loss(delta, mm2, obs.magnifications[oi],
                           obs.mag_errors[oi], obs.pos_sigma_mas[oi], lc))
    assert abs(b - expect) < 1e-12, (b, expect)


# --- T7 (unit): the module must not touch torch/rhongomyniad -----------------

def test_t7_no_torch_dependency():
    import importlib
    import importlib.util

    class _Block:
        def find_spec(self, name, path=None, target=None):
            if name == "torch" or name.startswith("rhongomyniad"):
                raise ImportError(f"blocked import of {name} (CPU-only test)")
            return None

    blocker = _Block()
    sys.meta_path.insert(0, blocker)
    try:
        for mod in ("core.micro_audit",):
            importlib.reload(importlib.import_module(mod))
        dis = ma.Distances.build(0.3, 0.7, -1.0, 0.216, 0.409)
        assert float(ma.theta_e_point_arcsec(1e8, dis)) > 0
    finally:
        sys.meta_path.remove(blocker)
        importlib.reload(importlib.import_module("core.micro_audit"))


# --- runner ------------------------------------------------------------------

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
