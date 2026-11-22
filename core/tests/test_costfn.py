"""Tests for the V0.8 explicit cost function (###### Loss blocks).

    python core/tests/test_costfn.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.format import load_config, lint_text  # noqa: E402
from core.format.diagnostics import GladeSyntaxError  # noqa: E402
from core.format.parser import (block_target, extract_fenced_blocks,  # noqa: E402
                                parse_text, render_fenced_block)
from core.format.values import CodeBlock  # noqa: E402
from core.optimize import costfn  # noqa: E402
from core.optimize.loss import ExtendLossConfig, LossConfig, ml_loss  # noqa: E402
from core.optimize.objective import INVALID_LOSS, point_source_loss  # noqa: E402
from core.optimize.scene import ObsData  # noqa: E402

BASE = """
omega = 0.3
lambda_cosmo = 0.7
weos = -1.0
hubble = 0.7
xmin, ymin = -1.0, -1.0
xmax, ymax = 1.0, 1.0
pix_ext = 0.01
pix_poi = 0.2
maxlev = 5
source_z = 0.5
lens_z = 0.2
source_x = {-0.1, 0.1}
source_y = {-0.1, 0.1}
obs_positions_mas_list = [[500, 0], [0, 500], [-500, 0], [0, -500]]
obs_magnifications_list = [10, -8, 6, -4]
obs_mag_errors_list = [1, 1, 1, 1]
obs_pos_sigma_mas_list = [5, 5, 5, 5]
center_offset_x = 0.0
center_offset_y = 0.0
obs_x_flip = False
'sie1': (1, 'sie', lens_z, 250.0, 0.0, 0.0, 0.2, 30.0, 0.0, 0.0)
"""

HINGE = costfn.HINGE_POINT_SOURCE
FENCED_HINGE = "######\n" + HINGE + "######\n"


def _obs(n=4, seed=1):
    rng = np.random.default_rng(seed)
    return ObsData(positions=rng.uniform(-1, 1, size=(n, 2)),
                   magnifications=rng.uniform(3, 20, size=n) * np.where(np.arange(n) % 2, -1, 1),
                   mag_errors=rng.uniform(0.5, 2, size=n),
                   pos_sigma_mas=rng.uniform(2, 8, size=n))


def _matched(obs, seed=2, n_pred=None):
    rng = np.random.default_rng(seed)
    n_pred = obs.n if n_pred is None else n_pred
    idx = np.arange(n_pred)
    pred_pos = obs.positions[idx] + rng.normal(0, 0.004, size=(n_pred, 2))
    delta = np.hypot(*((pred_pos - obs.positions[idx]) * 1000.0).T)
    pred_mag = obs.magnifications[idx] * rng.uniform(0.7, 1.3, size=n_pred)
    return idx, pred_pos, delta, pred_mag


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #

def test_fence_extraction_keeps_line_numbers():
    text = "omega = 0.3\n######\nx = 1\nLoss = x + chi2_pos\n######\nlambda_cosmo = 0.7\n"
    lines, blocks = extract_fenced_blocks(text)
    assert len(lines) == 6 and lines[1:5] == ["", "", "", ""]
    assert blocks == [("x = 1\nLoss = x + chi2_pos\n", 2, 5)]
    pf = parse_text(text, "t.dat")
    by = {a.name: a for a in pf.assignments}
    assert isinstance(by["Loss"].value, CodeBlock)
    assert by["Loss"].value.name == "Loss" and by["Loss"].lineno == 2
    assert by["lambda_cosmo"].lineno == 6


def test_block_body_is_verbatim_python():
    body = "# 'quote' and { braces } and # hash\nLoss = chi2_pos  # trailing\n"
    pf = parse_text("######\n" + body + "######\n")
    assert pf.assignments[0].value.source == body


def test_block_target_rules():
    assert block_target("Loss_2 = 1\n") == "Loss_2"
    for bad, frag in [("loss = 1\n", "spelled 'Loss'"),
                      ("LOSS = 1\n", "spelled 'Loss'"),
                      ("Loss = 1\nLoss_1 = 2\n", "exactly one"),
                      ("x = 1\n", "must assign Loss"),
                      ("import os\nLoss = 1\n", "import is not allowed"),
                      ("Loss = ().__class__\n", "double-underscore"),
                      ("Loss = (1\n", "invalid Python"),
                      ("Loss_7 = 1\n", "Loss_1 / Loss_2 / Loss_3")]:
        try:
            block_target(bad)
        except GladeSyntaxError as exc:
            assert frag in str(exc), (bad, exc)
        else:
            raise AssertionError(f"accepted {bad!r}")


def test_unterminated_and_duplicate_blocks():
    for bad, frag in [("######\nLoss = 1\n", "unterminated"),
                      ("######\nLoss = 1\n######\nLoss = 2\n", "more than once"),
                      ("######\nLoss = 1\n######\n######\nLoss = 2\n######\n", "more than once")]:
        try:
            parse_text(bad)
        except GladeSyntaxError as exc:
            assert frag in str(exc), (bad, exc)
        else:
            raise AssertionError(f"accepted {bad!r}")


def test_render_round_trip():
    blk = CodeBlock(source=HINGE, name="Loss")
    text = render_fenced_block(blk)
    assert text.startswith("######\n") and text.endswith("######\n")
    pf = parse_text(BASE + text)
    assert pf.scalar("Loss").source == HINGE


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #

def test_legacy_preset_is_bit_identical_to_native():
    rng = np.random.default_rng(0)
    for trial in range(40):
        n = int(rng.integers(2, 7))
        obs = _obs(n, seed=trial)
        idx, pred_pos, delta, pred_mag = _matched(obs, seed=100 + trial)
        if trial % 3 == 0:
            delta = delta * 3.0           # push some images past 1 sigma
        cfg_native = LossConfig(coef_a=rng.uniform(0, 5), coef_b=rng.uniform(0, 3),
                                penalty_pl=rng.choice([0.0, 10.0, 1e4]),
                                abs_mag=bool(trial % 2),
                                mag_trend_coef=float(rng.choice([0.0, 0.7])))
        blk = CodeBlock(source=costfn.LEGACY_POINT_SOURCE, name="Loss")
        cfg_block = LossConfig(**{k: getattr(cfg_native, k) for k in
                                  ("coef_a", "coef_b", "penalty_pl", "abs_mag",
                                   "mag_trend_coef")}, loss_block=blk)
        args = (delta, pred_mag, obs.magnifications[idx], obs.mag_errors[idx],
                obs.pos_sigma_mas[idx])
        native = ml_loss(*args, cfg_native)
        via_block = ml_loss(*args, cfg_block, pred_pos=pred_pos, obs=obs, obs_idx=idx)
        assert native == via_block, (trial, native, via_block)
    # the same body is detected as the legacy formula -> native path in from_cfg
    assert costfn.is_legacy_source(costfn.LEGACY_POINT_SOURCE)
    assert costfn.is_legacy_source("Loss_2 = LOSS_COEF_A*chi2_pos + LOSS_COEF_B*chi2_mag + penalty + mag_trend")
    assert not costfn.is_legacy_source(costfn.SIMPLE_POINT_SOURCE)


def test_legacy_preset_is_bit_identical_to_native_for_flux_ratios():
    """mag_type = 'ratio': the block path's chi2_mag / mag_trend use the same
    normalised fluxes as the native formula, full and partial matches alike."""
    rng = np.random.default_rng(1)
    for trial in range(40):
        n = int(rng.integers(2, 7))
        obs = _obs(n, seed=trial)
        idx, pred_pos, delta, pred_mag = _matched(obs, seed=100 + trial)
        kw = dict(coef_a=rng.uniform(0, 5), coef_b=rng.uniform(0, 3),
                  penalty_pl=float(rng.choice([0.0, 10.0, 1e4])),
                  abs_mag=bool(trial % 2),
                  mag_trend_coef=float(rng.choice([0.0, 0.7])),
                  mag_type="ratio")
        args = (delta, pred_mag, obs.magnifications[idx], obs.mag_errors[idx],
                obs.pos_sigma_mas[idx])
        native = ml_loss(*args, LossConfig(**kw))
        via_block = ml_loss(*args, LossConfig(
            **kw, loss_block=CodeBlock(source=costfn.LEGACY_POINT_SOURCE,
                                       name="Loss")),
            pred_pos=pred_pos, obs=obs, obs_idx=idx)
        assert native == via_block, (trial, native, via_block)
        # ... and it is a different number from the 'abs' reading
        kw["mag_type"] = "abs"
        assert ml_loss(*args, LossConfig(**kw)) != native or kw["coef_b"] == 0.0


def test_mag_type_variables_are_catalogued():
    names = {v["name"] for v in costfn.variable_names("point", 4)}
    assert {"mag_type", "mag_norm"} <= names
    assert not {"mag_type", "mag_norm"} & {v["name"] for v in
                                           costfn.variable_names("extend")}
    for lang in ("en", "zh"):
        hdr = costfn.header_text("point", 4, lang)
        assert "mag_type" in hdr and "mag_norm" in hdr
    # a block may branch on the key; the dry run (abs data) accepts both names
    blk = CodeBlock(source=("Loss = chi2_pos + chi2_mag\n"
                            "if mag_type == 'ratio':\n"
                            "    Loss += 0.0 * mag_norm\n"), name="Loss")
    assert costfn.dry_run(blk) > 0.0
    env = costfn.point_env(LossConfig(), np.zeros(2), np.array([4.0, -2.0]),
                           np.array([2.0, 1.0]), np.ones(2), np.ones(2))
    assert env["mag_type"] == "abs" and env["mag_norm"] == 1.0
    env = costfn.point_env(LossConfig(mag_type="ratio"), np.zeros(2),
                           np.array([4.0, -2.0]), np.array([2.0, 1.0]),
                           np.ones(2), np.ones(2))
    assert env["mag_type"] == "ratio" and env["mag_norm"] == 0.5
    assert env["chi2_mag"] == 0.0 and list(env["pred_mag"]) == [4.0, -2.0]


def test_per_image_variables_and_partial_matching():
    obs = _obs(4)
    idx, pred_pos, delta, pred_mag = _matched(obs, n_pred=3)     # image 4 unmatched
    idx = np.array([0, 1, 3])                                     # images 1, 2, 4 matched
    pred_pos = obs.positions[idx] + np.array([[0.001, 0.0], [0.0, -0.002], [0.003, 0.004]])
    delta = np.hypot(*((pred_pos - obs.positions[idx]) * 1000.0).T)
    pred_mag = np.array([11.0, -7.0, -3.0])
    cfg = LossConfig(coef_a=1, coef_b=1, penalty_pl=0.0, missing_img_penalty=100.0)
    env = costfn.point_env(cfg, delta, pred_mag, obs.magnifications[idx],
                           obs.mag_errors[idx], obs.pos_sigma_mas[idx],
                           pred_pos=pred_pos, obs=obs, obs_idx=idx)
    assert env["n_img"] == 4 and env["n_pred"] == 3 and env["n_missing"] == 1
    assert list(env["matched"]) == [True, True, False, True]
    assert np.isnan(env["pred_pos_x"][2]) and np.isnan(env["delta_pos"][2])
    assert env["chi2_pos_img"][2] == 0.0 and env["chi2_mag_img"][2] == 0.0
    assert abs(env["delta_x"][0] - 1.0) < 1e-9 and abs(env["delta_y"][1] + 2.0) < 1e-9
    assert abs(env["delta_img4_x"] - 3.0) < 1e-9 and abs(env["delta_img4_y"] - 4.0) < 1e-9
    assert abs(env["delta_img4"] - 5.0) < 1e-9
    assert env["obs_img3_pos_x"] == obs.positions[2, 0]      # unmatched image keeps obs values
    assert abs(sum(env["chi2_pos_img"]) - env["chi2_pos"]) < 1e-12
    assert abs(sum(env["chi2_mag_img"]) - env["chi2_mag"]) < 1e-12
    assert env["pred_img2_mag"] == -7.0 and env["obs_img1_mag"] == obs.magnifications[0]
    # a block over per-image names evaluates through ml_loss
    blk = CodeBlock(source="Loss = delta_img4_x + delta_img4_y + n_missing\n", name="Loss")
    cfg2 = LossConfig(missing_img_penalty=100.0, loss_block=blk)
    v = ml_loss(delta, pred_mag, obs.magnifications[idx], obs.mag_errors[idx],
                obs.pos_sigma_mas[idx], cfg2, pred_pos=pred_pos, obs=obs, obs_idx=idx)
    assert abs(v - 8.0) < 1e-9


def test_point_source_loss_with_block_and_missing_penalty():
    obs = ObsData(positions=np.array([[0.5, 0.0], [0.0, 0.5], [-0.5, 0.0], [0.0, -0.5]]),
                  magnifications=np.array([10.0, -8.0, 6.0, -4.0]),
                  mag_errors=np.ones(4), pos_sigma_mas=np.full(4, 5.0))
    images = [(0.5, 0.0, 10.0), (0.0, 0.5, -8.0), (-0.5, 0.0, 6.0)]     # one image missing
    blk = CodeBlock(source="Loss = chi2_pos + chi2_mag + 7 * n_missing\n", name="Loss")
    cfg = LossConfig(missing_img_penalty=1000.0, loss_block=blk)
    v = point_source_loss(images, obs, cfg)
    assert abs(v - (7.0 + 1000.0)) < 1e-9          # 7*n_missing inside + penalty outside
    cfg_native = LossConfig(missing_img_penalty=1000.0)
    assert abs(point_source_loss(images, obs, cfg_native) - 1000.0) < 1e-9


def test_runtime_errors_reject_candidate():
    obs = _obs(3)
    idx, pred_pos, delta, pred_mag = _matched(obs)
    for src in ("Loss = 1 / 0\n", "Loss = np.nan\n", "Loss = 'text'\n",
                "Loss = INVALID\n", "Loss = obs_img9_mag\n"):
        cfg = LossConfig(loss_block=CodeBlock(source=src, name="Loss"))
        v = ml_loss(delta, pred_mag, obs.magnifications[idx], obs.mag_errors[idx],
                    obs.pos_sigma_mas[idx], cfg, pred_pos=pred_pos, obs=obs, obs_idx=idx)
        assert v == INVALID_LOSS, src


def test_loss_config_pickles_and_recompiles():
    cfg = LossConfig(loss_block=CodeBlock(source=HINGE, name="Loss"))
    assert cfg.loss_fn() is not None
    cfg2 = pickle.loads(pickle.dumps(cfg))
    assert cfg2.loss_block == cfg.loss_block and cfg2._fn is None
    obs = _obs(4)
    idx, pred_pos, delta, pred_mag = _matched(obs)
    a = ml_loss(delta, pred_mag, obs.magnifications[idx], obs.mag_errors[idx],
                obs.pos_sigma_mas[idx], cfg, pred_pos=pred_pos, obs=obs, obs_idx=idx)
    b = ml_loss(delta, pred_mag, obs.magnifications[idx], obs.mag_errors[idx],
                obs.pos_sigma_mas[idx], cfg2, pred_pos=pred_pos, obs=obs, obs_idx=idx)
    assert a == b
    assert "loss_block" in repr(cfg) and "_fn" not in repr(cfg)


def test_extend_block_matches_native_combine():
    comp = (1.5, 0.7, 0.3, 0.2, 120.0, 0.1, 0.4, 0.0)
    native = ExtendLossConfig(w_pos=2.0, w_flux=0.5, w_td=1.0, w_ext=0.25, w_prior=3.0)
    blk = ExtendLossConfig(w_pos=2.0, w_flux=0.5, w_td=1.0, w_ext=0.25, w_prior=3.0,
                           loss_block=CodeBlock(source=costfn.LEGACY_EXTEND_SOURCE, name="Loss"))
    assert native.combine(comp) == blk.combine(comp)
    assert native.combine_missing(comp, 1) == blk.combine_missing(comp, 1)
    simple = ExtendLossConfig(loss_block=CodeBlock(source="Loss = pixel + 2 * n_missing\n", name="Loss"))
    assert abs(simple.combine_missing(comp, 2) - 124.0) < 1e-12
    assert costfn.is_legacy_source(costfn.LEGACY_EXTEND_SOURCE, "extend")


def test_dry_run_and_rename():
    assert costfn.dry_run(CodeBlock(source=HINGE, name="Loss"), "point", 5) > 0
    try:
        costfn.dry_run(CodeBlock(source="a = 1\nLoss = chi2_pos + nope\n", name="Loss"))
    except costfn.LossEvalError as exc:
        assert exc.line == 2 and "nope" in str(exc)
    else:
        raise AssertionError("NameError not reported")
    assert costfn.rename_target("Loss = 1\nLoss += chi2_pos\n", "Loss_3") == \
        "Loss_3 = 1\nLoss_3 += chi2_pos\n"
    txt = costfn.fenced_text("x = 2\nLoss = x * chi2_pos\n", "Loss_2")
    assert txt == "######\nx = 2\nLoss_2 = x * chi2_pos\n######\n"
    assert parse_text(txt).scalar("Loss_2").name == "Loss_2"


# --------------------------------------------------------------------------- #
# precedence through load_config / validation
# --------------------------------------------------------------------------- #

def _write(tmp, name, text):
    p = os.path.join(tmp, name)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text)
    return p


def _codes(issues):
    return sorted(i.code for i in issues)


def test_precedence_block_over_legacy_keys():
    with tempfile.TemporaryDirectory() as tmp:
        p = _write(tmp, "a.dat", BASE + "LOSS_COEF_A = 2.0\n" + FENCED_HINGE)
        cfg, issues = load_config([p])
        assert not any(i.is_error for i in issues), [str(i) for i in issues]
        assert "loss_legacy_ignored" in _codes(issues)
        assert isinstance(cfg.algorithm["Loss"], CodeBlock)
        assert cfg.loss_origin == "file"
        lc = LossConfig.from_cfg(cfg)
        assert lc.loss_block is not None and lc.coef_a == 2.0


def test_precedence_legacy_keys_warn_and_stay_native():
    with tempfile.TemporaryDirectory() as tmp:
        p = _write(tmp, "a.dat", BASE + "LOSS_PENALTY_PL = 10\n")
        cfg, issues = load_config([p])
        assert "legacy_loss_keys" in _codes(issues)
        assert "Loss" not in cfg.algorithm and cfg.loss_origin == "legacy-keys"
        assert LossConfig.from_cfg(cfg).loss_block is None


def test_precedence_registry_active_preset_injected():
    with tempfile.TemporaryDirectory() as tmp:
        reg = costfn.default_registry()
        reg["active"]["point"] = "hinge"
        costfn.save_registry(os.path.join(tmp, costfn.REGISTRY_FILENAME), reg)
        p = _write(tmp, "a.dat", BASE)
        cfg, issues = load_config([p])
        assert not any(i.is_error for i in issues), [str(i) for i in issues]
        assert "legacy_loss_keys" not in _codes(issues)
        blk = cfg.algorithm["Loss"]
        assert isinstance(blk, CodeBlock) and blk.origin == "preset:hinge"
        assert "Loss" in cfg.applied_defaults
        assert LossConfig.from_cfg(cfg).loss_block is blk
        # defaulted legacy coefficients still fill in (they are variables)
        assert cfg.algorithm["LOSS_COEF_A"] == 4


def test_precedence_registry_legacy_active_stays_native():
    with tempfile.TemporaryDirectory() as tmp:
        costfn.save_registry(os.path.join(tmp, costfn.REGISTRY_FILENAME),
                             costfn.default_registry())
        p = _write(tmp, "a.dat", BASE)
        cfg, issues = load_config([p])
        assert "Loss" not in cfg.algorithm
        assert "legacy" in cfg.loss_origin
        assert LossConfig.from_cfg(cfg).loss_block is None


def test_no_registry_is_native_and_silent():
    with tempfile.TemporaryDirectory() as tmp:
        p = _write(tmp, "a.dat", BASE)
        cfg, issues = load_config([p])
        assert "Loss" not in cfg.algorithm and cfg.loss_origin == "legacy"
        assert not any(i.code.startswith("loss") or i.code == "bad_loss" for i in issues)


def test_corrupt_registry_is_an_error():
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, costfn.REGISTRY_FILENAME), "w") as fh:
            fh.write("{not json")
        p = _write(tmp, "a.dat", BASE)
        _cfg, issues = load_config([p])
        assert "costfn_registry_bad" in _codes(issues)


def test_validation_errors_and_round_warning():
    cfg, issues = lint_text(BASE + "######\nLoss = chi2_pos + nope\n######\n", "v.dat")
    bad = [i for i in issues if i.code == "bad_loss"]
    assert bad and "nope" in bad[0].message and bad[0].lineno is not None
    cfg, issues = lint_text(BASE + "Loss = 3\n", "v.dat")
    assert any(i.code == "bad_loss" and "reserved since V0.8" in i.message for i in issues)
    cfg, issues = lint_text(BASE + "######\nLoss_2 = chi2_pos\n######\n", "v.dat")
    assert "loss_round_unused" in _codes(issues)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]


# --------------------------------------------------------------------------- #
# fine_tuning round blocks
# --------------------------------------------------------------------------- #

def test_fine_tuning_short_tuple_and_round_blocks():
    from core.optimize.fine_tuning import _apply_round, parse_fine_tuning
    text = (BASE + "fine_tuning = (1, 'DE', 'jSO', 'DE', 0.02)\n"
            + "######\nLoss_2 = 3 * chi2_pos\n######\n" + FENCED_HINGE)
    cfg, issues = lint_text(text, "f.dat", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    spec, errors = parse_fine_tuning(cfg)
    assert not errors and spec.mode == 1 and spec.perturb == 0.02
    assert [r.index for r in spec.rounds] == [1, 2, 3]
    assert [r.algorithm for r in spec.rounds] == ["DE", "JSO", "DE"]
    assert all(r.coef_a is None and r.coef_b is None for r in spec.rounds)
    import copy
    for r in spec.rounds:
        c = copy.deepcopy(cfg)
        _apply_round(c, r)
        assert "Loss_2" not in c.algorithm and "Loss_1" not in c.algorithm
        blk = c.algorithm["Loss"]
        if r.index == 2:
            assert blk.name == "Loss_2" and blk.source == "Loss_2 = 3 * chi2_pos\n"
            lc = LossConfig.from_cfg(c)
            assert lc.loss_block is blk and lc.loss_fn().name == "Loss_2"
        else:
            assert blk.source == HINGE
        assert c.algorithm["LOSS_COEF_A"] == 4          # untouched by the short tuple
    # legacy 11-tuple still writes A/B and an absent Loss stays native
    cfg2, issues2 = lint_text(BASE + "fine_tuning = (1, 'DE', 4, 0, 'DE', 4, 1, 'DE', 0.01, 2, 1)\n", "g.dat",
                              with_defaults=True)
    spec2, errors2 = parse_fine_tuning(cfg2)
    assert not errors2 and spec2.rounds[2].coef_a == 2.0 and spec2.rounds[2].index == 3
    c3 = copy.deepcopy(cfg2)
    _apply_round(c3, spec2.rounds[2])
    assert c3.algorithm["LOSS_COEF_A"] == 2.0 and "Loss" not in c3.algorithm


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #

def test_glade_output_reemits_block():
    from core.optimize import OptProblem
    from core.report import write_glade_output
    text = BASE + "######\nLoss_1 = chi2_pos\n######\n" + FENCED_HINGE
    cfg, issues = lint_text(text, "e.dat", with_defaults=True)
    problem = OptProblem(cfg)

    class _Res:
        pass
    res = _Res()
    res.problem, res.x, res.loss, res.backend, res.algorithm = (
        problem, np.zeros(problem.ndim), 1.0, "cpu", "DE")
    with tempfile.TemporaryDirectory() as tmp:
        path = write_glade_output(res, tmp)
        out = open(path, encoding="utf-8").read()
        assert out.count("######") == 4
        pf = parse_text(out)
        assert pf.scalar("Loss").source == HINGE
        assert pf.scalar("Loss_1").source == "Loss_1 = chi2_pos\n"
        cfg2, issues2 = lint_text(out, "e2.dat")
        assert not any(i.is_error for i in issues2), [str(i) for i in issues2]


def test_verify_to_calcimage_copies_blocks():
    sys.path.insert(0, os.path.join(_ROOT, "tools"))
    from verify_to_calcimage import copy_block
    with tempfile.TemporaryDirectory() as tmp:
        p = _write(tmp, "a.dat", BASE + "LOSS_COEF_A = 2.0\n" + FENCED_HINGE)
        blk = copy_block(p)
        assert blk["LOSS_COEF_A"] == "2.0" and blk["__blocks__"] == [HINGE]


def test_registry_helpers():
    reg = costfn.default_registry()
    assert costfn.active_preset(reg, "point")["name"] == "legacy"
    reg["presets"] = [p for p in reg["presets"] if p["name"] != "legacy"]
    assert costfn.active_preset(reg, "point") is None
    reg = costfn.restore_builtins(reg)
    assert costfn.find_preset(reg, "legacy") is not None
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, costfn.REGISTRY_FILENAME)
        reg["presets"].append({"name": "mine", "mode": "point", "code": HINGE})
        reg["presets"].append({"name": "bad name!", "mode": "point", "code": "x"})
        costfn.save_registry(path, reg)
        back = costfn.load_registry(path)
        names = [p["name"] for p in back["presets"]]
        assert "mine" in names and "bad name!" not in names
        assert json.load(open(path))["format"] == costfn.REGISTRY_FORMAT


# --------------------------------------------------------------------------- #
# whole optimizer run through the sandbox path
# --------------------------------------------------------------------------- #

def test_optimize_end_to_end_with_block():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_optimize import TEST_CFG, FakeBackend
    from core.optimize import build_obs, optimize
    de = {"maxiter": 200, "popsize": 15, "seed": 0, "polish": True,
          "early_stopping": True, "early_stop_patience": 25}
    # a block that is NOT recognised as the legacy formula (extra "+ 0.0") but
    # is numerically identical: the DE trajectory must match the native run
    # bit for bit, proving the sandbox path scores every candidate identically
    twin = ("######\nLoss = (LOSS_COEF_A * chi2_pos + LOSS_COEF_B * chi2_mag"
            " + penalty + mag_trend) + 0.0\n######\n")
    cfg_n, issues_n = lint_text(TEST_CFG, "n.dat", with_defaults=True)
    cfg_b, issues_b = lint_text(TEST_CFG + twin, "b.dat", with_defaults=True)
    assert not any(i.is_error for i in issues_b), [str(i) for i in issues_b]
    assert LossConfig.from_cfg(cfg_b).loss_block is not None
    res_n = optimize(cfg_n, backend=FakeBackend(*(lambda o: (o.positions, o.magnifications))(build_obs(cfg_n))),
                     de_overrides=de, record_population=False)
    res_b = optimize(cfg_b, backend=FakeBackend(*(lambda o: (o.positions, o.magnifications))(build_obs(cfg_b))),
                     de_overrides=de, record_population=False)
    assert res_n.loss == res_b.loss and np.array_equal(res_n.x, res_b.x)
    # a genuinely different cost function still drives the fit to the truth
    hinge = ("######\nw = 4\nLoss = w * chi2_pos + chi2_mag"
             " + 0 * obs_img1_mag + 0 * pred_img2_pos_x\n######\n")
    cfg_h, issues_h = lint_text(TEST_CFG + hinge, "h.dat", with_defaults=True)
    assert not any(i.is_error for i in issues_h), [str(i) for i in issues_h]
    obs = build_obs(cfg_h)
    res_h = optimize(cfg_h, backend=FakeBackend(obs.positions, obs.magnifications),
                     de_overrides=de, record_population=False)
    assert res_h.loss < 1e-3, res_h.loss
    assert abs(res_h.fitted["source_x"] - 0.03) < 5e-3


# --------------------------------------------------------------------------- #
# Python API (glade.set_loss & co.)
# --------------------------------------------------------------------------- #

def _py_loss(chi2_pos, chi2_mag, delta_pos, obs_pos_sigma, matched, n_img, k=10.0):
    # a comment, kept verbatim in the generated block
    pen = 0.0
    for i in range(n_img):
        if matched[i] and delta_pos[i] > obs_pos_sigma[i]:
            pen += k * (delta_pos[i] - obs_pos_sigma[i])
    return chi2_pos + chi2_mag + pen


def Loss(chi2_pos, chi2_mag):        # noqa: N802 — the name a user would reach for
    return chi2_pos + chi2_mag


def _a_loss_whose_generated_call_does_not_fit_on_one_line(
        chi2_pos, chi2_mag, penalty, mag_trend, n_img, n_pred, delta_pos):
    return chi2_pos + chi2_mag + penalty + mag_trend + 0 * (n_img + n_pred)


_long_named_loss = _a_loss_whose_generated_call_does_not_fit_on_one_line


def _star_loss(chi2_pos, *rest):     # a signature the block cannot fill
    return chi2_pos


def test_python_api_block_from_text():
    # a bare expression is sugar for "Loss = <expression>"
    assert costfn.make_block("1 * chi2_mag + 1 * chi2_pos").source == \
        "Loss = 1 * chi2_mag + 1 * chi2_pos\n"
    # fences may be there or not, and the target is rewritten to the one asked for
    b = costfn.make_block("######\nLoss_1 = 2 * chi2_pos\n######\n", target="Loss_3")
    assert b.name == "Loss_3" and b.source == "Loss_3 = 2 * chi2_pos\n"
    # indented source (a triple-quoted string in a script) is dedented
    assert costfn.make_block("    Loss = chi2_pos\n").source == "Loss = chi2_pos\n"
    # a CodeBlock passes straight through
    assert costfn.make_block(CodeBlock(source=HINGE, name="Loss")).source == HINGE
    for bad, frag in [("import os\nLoss = 1\n", "import is not allowed"),
                      ("loss = 1\n", "spelled 'Loss'"),
                      ("Loss = \n", "invalid Python"),
                      ("", "empty")]:
        try:
            costfn.make_block(bad)
            raise AssertionError(f"accepted {bad!r}")
        except costfn.LossEvalError as exc:
            assert frag in str(exc), (bad, str(exc))
    try:
        costfn.make_block(3.5)
        raise AssertionError("accepted a float")
    except TypeError:
        pass


def test_python_api_block_from_function():
    src = costfn.make_block(_py_loss, target="Loss_2").source
    assert src.startswith("def _py_loss(chi2_pos, chi2_mag, delta_pos,")
    assert "# a comment, kept verbatim" in src        # source travels verbatim
    # parameters without a default are filled from the built-in variables,
    # a parameter with one keeps it (k stays 10.0)
    assert src.rstrip().endswith(
        "Loss_2 = _py_loss(chi2_pos, chi2_mag, delta_pos, obs_pos_sigma, "
        "matched, n_img)"), src
    # a call that would not fit is wrapped inside the parentheses
    long_src = costfn.make_block(_long_named_loss).source
    assert "\n                            " in long_src, long_src
    assert costfn.check_loss(_long_named_loss) > 0
    assert costfn.dry_run(CodeBlock(source=src, name="Loss_2"), "point", 4) > 0
    # 'def Loss(...)' would shadow the result variable: the def is renamed
    lsrc = costfn.make_block(Loss).source
    assert lsrc.startswith("def _loss(chi2_pos, chi2_mag):")
    assert lsrc.rstrip().endswith("Loss = _loss(chi2_pos, chi2_mag)")
    assert costfn.check_loss(Loss) > 0


def test_python_api_rejects_unusable_functions():
    for fn, frag in [(lambda chi2_pos: chi2_pos, "a lambda is not"),
                     (len, "cannot read the source")]:
        try:
            costfn.make_block(fn)
            raise AssertionError(f"accepted {fn!r}")
        except costfn.LossEvalError as exc:
            assert frag in str(exc), str(exc)
    ns = {}
    exec("def made_up(chi2_pos):\n    return chi2_pos\n", ns)   # noqa: S102
    try:
        costfn.make_block(ns["made_up"])
        raise AssertionError("accepted a function with no source file")
    except costfn.LossEvalError as exc:
        assert "pass its source text" in str(exc)
    try:
        costfn.make_block(_star_loss)
        raise AssertionError("accepted *args")
    except costfn.LossEvalError as exc:
        assert "*args" in str(exc), str(exc)


def test_python_api_set_get_clear():
    cfg, issues = lint_text(BASE, "p.dat", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    assert costfn.config_mode(cfg) == "point" and costfn.config_n_img(cfg) == 4
    assert costfn.get_config_loss(cfg) is None
    blk = costfn.set_config_loss(cfg, _py_loss)
    assert cfg.algorithm["Loss"] is blk and cfg.loss_origin == "python"
    assert "Loss" not in cfg.applied_defaults and cfg.provenance["Loss"] == "<python>"
    assert costfn.get_config_loss(cfg) == blk.source
    lc = LossConfig.from_cfg(cfg)
    assert lc.loss_block is blk and lc.loss_origin == "python"
    # it really is the loss that runs
    obs = _obs()
    idx, pred_pos, delta, pred_mag = _matched(obs)
    got = ml_loss(delta, pred_mag, obs.magnifications, obs.mag_errors,
                  obs.pos_sigma_mas, lc, pred_pos=pred_pos, obs=obs, obs_idx=idx)
    want = _py_loss(
        float(np.sum((delta / obs.pos_sigma_mas) ** 2)),
        float(np.sum(((np.abs(pred_mag) - np.abs(obs.magnifications))
                      / obs.mag_errors) ** 2)),
        delta, obs.pos_sigma_mas, np.ones(obs.n, bool), obs.n)
    assert abs(got - want) < 1e-9, (got, want)
    assert ml_loss(delta, pred_mag, obs.magnifications, obs.mag_errors,
                   obs.pos_sigma_mas, LossConfig.from_cfg(
                       lint_text(BASE, "q.dat", with_defaults=True)[0])) != got
    assert costfn.clear_config_loss(cfg) is True
    assert "Loss" not in cfg.algorithm and cfg.loss_origin == "legacy"
    assert costfn.clear_config_loss(cfg) is False
    # explicit legacy keys are what it falls back to
    cfg2, _ = lint_text(BASE + "LOSS_COEF_A = 2.0\n", "r.dat", with_defaults=True)
    costfn.set_config_loss(cfg2, "Loss = chi2_pos")
    costfn.clear_config_loss(cfg2)
    assert cfg2.loss_origin == "legacy-keys"


def test_python_api_presets_and_targets():
    with tempfile.TemporaryDirectory() as tmp:
        cfg, _ = lint_text(BASE, "p.dat", with_defaults=True)
        dirs = [tmp]                       # an empty dir -> the built-in presets
        costfn.set_config_loss(cfg, preset="simple", search_dirs=dirs)
        assert cfg.loss_origin == "preset:simple"
        assert costfn.get_config_loss(cfg) == costfn.SIMPLE_POINT_SOURCE
        # the legacy preset is a block too, but it routes to the native path
        costfn.set_config_loss(cfg, preset="legacy", search_dirs=dirs)
        assert LossConfig.from_cfg(cfg).loss_block is None
        for kw, frag in [(dict(preset="nope"), "unknown cost-function preset"),
                         (dict(preset="simple_ext"), "is for mode 'extend'")]:
            try:
                costfn.set_config_loss(cfg, search_dirs=dirs, **kw)
                raise AssertionError(f"accepted {kw}")
            except ValueError as exc:
                assert frag in str(exc), str(exc)
        try:
            costfn.set_config_loss(cfg, "Loss = 1", preset="simple")
            raise AssertionError("accepted both")
        except ValueError as exc:
            assert "exactly one" in str(exc)
        names = [p["name"] for p in costfn.list_presets(dirs)]
        assert names == [b["name"] for b in costfn.BUILTIN_PRESETS]
        assert [p["name"] for p in costfn.list_presets(dirs, "extend")] == \
            ["legacy_ext", "simple_ext"]
        assert [p["active"] for p in costfn.list_presets(dirs, "point")] == [True, False, False]
    # per-round targets feed fine_tuning
    from core.optimize.fine_tuning import _apply_round, parse_fine_tuning
    cfg3, _ = lint_text(BASE + "fine_tuning = (1, 'DE', 'DE', 'DE', 0.01)\n",
                        "f.dat", with_defaults=True)
    costfn.set_config_loss(cfg3, "Loss = 3 * chi2_pos", target="Loss_2")
    assert costfn.get_config_loss(cfg3) is None
    spec, errors = parse_fine_tuning(cfg3)
    assert not errors
    import copy
    c = copy.deepcopy(cfg3)
    _apply_round(c, spec.rounds[1])
    assert c.algorithm["Loss"].source == "Loss_2 = 3 * chi2_pos\n"


def test_python_api_pickles_and_survives_workers():
    cfg, _ = lint_text(BASE, "p.dat", with_defaults=True)
    costfn.set_config_loss(cfg, _py_loss)
    lc = LossConfig.from_cfg(cfg)
    obs = _obs(seed=5)
    idx, pred_pos, delta, pred_mag = _matched(obs, seed=6)
    args = (delta, pred_mag, obs.magnifications, obs.mag_errors, obs.pos_sigma_mas)
    kw = dict(pred_pos=pred_pos, obs=obs, obs_idx=idx)
    before = ml_loss(*args, lc, **kw)
    lc2 = pickle.loads(pickle.dumps(lc))          # what a worker process gets
    assert lc2._fn is None and lc2.loss_block == lc.loss_block
    assert ml_loss(*args, lc2, **kw) == before
    # the config itself round-trips too (fine_tuning deep-copies it)
    import copy
    assert ml_loss(*args, LossConfig.from_cfg(copy.deepcopy(cfg)), **kw) == before


def test_python_api_insert_block():
    text = BASE
    out = costfn.insert_block(text, "1 * chi2_mag + 1 * chi2_pos")
    assert out.startswith(text) and out.count("######") == 2
    cfg, issues = lint_text(out, "i.dat", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    assert costfn.get_config_loss(cfg) == "Loss = 1 * chi2_mag + 1 * chi2_pos\n"
    # a second insert REPLACES the block for that target
    out2 = costfn.insert_block(out, "Loss = 7 * chi2_pos")
    assert out2.count("######") == 2 and "1 * chi2_mag" not in out2
    cfg2, issues2 = lint_text(out2, "i.dat", with_defaults=True)
    assert not any(i.is_error for i in issues2)
    assert costfn.get_config_loss(cfg2) == "Loss = 7 * chi2_pos\n"
    # ... but leaves the other targets alone
    out3 = costfn.insert_block(out2, "Loss_1 = chi2_pos", target="Loss_1")
    assert out3.count("######") == 4
    cfg3, issues3 = lint_text(out3, "i.dat", with_defaults=True)
    assert not any(i.is_error for i in issues3)
    assert costfn.get_config_loss(cfg3, "Loss_1") == "Loss_1 = chi2_pos\n"
    assert costfn.get_config_loss(cfg3) == "Loss = 7 * chi2_pos\n"
    assert costfn.insert_block("", "Loss = chi2_pos") == "######\nLoss = chi2_pos\n######\n"


def test_python_api_extend_mode():
    assert costfn.check_loss("pixel + W_PRIOR * prior_lens", mode="extend") > 0
    try:
        costfn.check_loss("chi2_pos", mode="extend")     # a point-only variable
        raise AssertionError("accepted a point variable in extend mode")
    except costfn.LossEvalError as exc:
        assert "chi2_pos" in str(exc)
    try:
        costfn.check_loss("Loss = 1", mode="nope")
        raise AssertionError("accepted a bad mode")
    except ValueError:
        pass


def test_python_api_round_trips_through_glade_output():
    from core.optimize import OptProblem
    from core.report import write_glade_output
    cfg, _ = lint_text(BASE, "p.dat", with_defaults=True)
    costfn.set_config_loss(cfg, _py_loss)
    costfn.set_config_loss(cfg, "Loss_1 = chi2_pos", target="Loss_1")
    problem = OptProblem(cfg)

    class _Res:
        pass
    res = _Res()
    res.problem, res.x, res.loss, res.backend, res.algorithm = (
        problem, np.zeros(problem.ndim), 1.0, "cpu", "DE")
    with tempfile.TemporaryDirectory() as tmp:
        out = open(write_glade_output(res, tmp), encoding="utf-8").read()
    cfg2, issues2 = lint_text(out, "e2.dat", with_defaults=True)
    assert not any(i.is_error for i in issues2), [str(i) for i in issues2]
    assert costfn.get_config_loss(cfg2) == costfn.get_config_loss(cfg)
    assert costfn.get_config_loss(cfg2, "Loss_1") == "Loss_1 = chi2_pos\n"


def test_glade_facade_exposes_the_cost_function():
    import glade
    assert glade.set_loss is costfn.set_config_loss
    assert glade.get_loss is costfn.get_config_loss
    assert glade.clear_loss is costfn.clear_config_loss
    assert glade.check_loss is costfn.check_loss
    assert glade.insert_loss is costfn.insert_block
    # loss_variables / loss_header wrap the catalogue so a cfg adds its
    # model-parameter names; without one they are the generic catalogue
    assert glade.loss_variables() == costfn.variable_names()
    assert glade.loss_header(lang="zh") == costfn.header_text(lang="zh")
    assert glade.LossEvalError is costfn.LossEvalError
    assert glade.costfn is costfn
    assert not [n for n in glade.__all__ if not hasattr(glade, n)]
    assert glade.loss_text("chi2_pos") == "######\nLoss = chi2_pos\n######\n"
    with tempfile.TemporaryDirectory() as tmp:
        cfg, _ = lint_text(BASE, "p.dat", with_defaults=True)
        cfg.provenance["omega"] = _write(tmp, "p.dat", BASE)
        assert tmp in costfn.config_search_dirs(cfg)
        assert [p["name"] for p in glade.loss_presets(cfg)] == \
            [b["name"] for b in costfn.BUILTIN_PRESETS]


# --------------------------------------------------------------------------- #
# model-parameter variables (anfw1_c, sers1_re, source_x, hubble ...)
# --------------------------------------------------------------------------- #

MODEL_DAT = BASE + """
'anfw1': (2, 'anfw', lens_z, {1e10, 1e12}, 0.01, -0.02, {0.1, 0.5}, 20.0, {5, 80})
'pert1': (3, 'pert', 0.5, 0.5, 0.0, 0.0, 0.02, 45.0, 0.0, 0.0)
"""


def _midpoint_scene(cfg):
    from core.optimize.problem import OptProblem
    from core.optimize.scene import build_obs
    p = OptProblem(cfg)
    return p, build_obs(cfg), p.make_scene(np.array([0.5 * (d.lo + d.hi) for d in p.dims]))


def test_model_variable_names_follow_the_dat():
    cfg, _ = lint_text(MODEL_DAT, "m.dat", with_defaults=True)
    comps, exts = costfn.model_var_names(cfg)
    assert exts == () and [zn for zn, _ in comps] == ["sie1_z", "anfw1_z", "pert1_z"]
    flat = costfn.model_name_set((comps, exts))
    assert {"source_x", "source_y", "hubble", "sie1_sigma", "sie1_rcore",
            "anfw1_mass", "anfw1_c", "pert1_gamma", "pert1_kappa"} <= flat
    assert not any("unused" in n for n in flat)          # glafic placeholder slot
    docs = costfn.model_var_docs(cfg)
    names = [d["name"] for d in docs]
    assert names[:3] == ["source_x", "source_y", "hubble"] and "anfw1_c" in names
    assert all(d["doc_en"] and d["doc_zh"] for d in docs)
    listed = {v["name"] for v in costfn.variable_names("point", 4, model=docs)}
    assert "anfw1_c" in listed and "chi2_pos" in listed
    hdr = costfn.header_text("point", 4, model=docs)
    assert "anfw1_c" in hdr and "Model parameters" in hdr
    assert "anfw1_c" not in costfn.header_text("point", 4)      # generic header unchanged
    m = costfn.config_model(cfg)                                  # search-box midpoint
    assert abs(m["anfw1_c"] - 42.5) < 1e-12 and abs(m["anfw1_mass"] - 1e11) < 1e-3
    assert m["hubble"] == 0.7 and m["sie1_sigma"] == 250.0


def test_model_variables_reach_every_rail():
    cfg, _ = lint_text(MODEL_DAT, "m.dat", with_defaults=True)
    costfn.set_config_loss(cfg, "chi2_pos + chi2_mag + 2 * anfw1_c ** 2 + 0.5 * hubble")
    base_cfg, _ = lint_text(MODEL_DAT, "m.dat", with_defaults=True)
    costfn.set_config_loss(base_cfg, "chi2_pos + chi2_mag")
    lc, base_lc = LossConfig.from_cfg(cfg), LossConfig.from_cfg(base_cfg)
    assert "model_names" not in repr(lc)          # the MCMC checkpoint fingerprint hashes repr
    assert lc.wants_model() and not base_lc.wants_model()
    p, obs, scene = _midpoint_scene(cfg)
    c, h = scene.components[1].params[5], scene.hubble
    assert abs(c - 42.5) < 1e-12
    idx, pred_pos, delta, pred_mag = _matched(obs)
    args = (delta, pred_mag, obs.magnifications[idx], obs.mag_errors[idx], obs.pos_sigma_mas[idx])
    kw = dict(pred_pos=pred_pos, obs=obs, obs_idx=idx)
    want = ml_loss(*args, base_lc, **kw) + 2 * c ** 2 + 0.5 * h
    assert abs(ml_loss(*args, lc, **kw, scene=scene) - want) < 1e-9
    # the objective / MCMC entry point passes the candidate's scene along
    images = [(x, y, m, 0.0) for (x, y), m in zip(pred_pos, pred_mag)]
    want_psl = point_source_loss(images, obs, base_lc, scene=scene) + 2 * c ** 2 + 0.5 * h
    assert abs(point_source_loss(images, obs, lc, scene=scene) - want_psl) < 1e-9
    # no scene: the block cannot see the parameter -> rejected, never a crash
    assert ml_loss(*args, lc, **kw) >= INVALID_LOSS
    # a worker's pickled copy carries the names
    lc2 = pickle.loads(pickle.dumps(lc))
    assert abs(ml_loss(*args, lc2, **kw, scene=scene) - want) < 1e-9
    # a scene that does not line up with the config yields nothing (never mislabels)
    from dataclasses import replace
    assert costfn.model_vars(lc.model_names, replace(scene, components=scene.components[:1])) == {}
    assert costfn.model_vars((), scene) == {} and costfn.model_vars(lc.model_names, None) == {}


def test_model_variable_builtins_win_and_names_are_sanitised():
    dat = BASE + ("'delta': (2, 'point', lens_z, {1e8, 1e9}, 0.1, 0.1)\n"
                  "'sie1': (3, 'sie', lens_z, 200.0, 0.3, 0.3, 0.1, 10.0, 0.0)\n"
                  "'2nd-lens': (4, 'point', lens_z, 1e9, -0.2, 0.2)\n")
    cfg, issues = lint_text(dat, "n.dat", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    flat = costfn.model_name_set(costfn.model_var_names(cfg))
    assert {"delta_mass", "delta_x", "sie1_sigma", "sie1_2_sigma", "c_2nd_lens_mass"} <= flat
    costfn.set_config_loss(cfg, "float(np.nansum(delta_x)) + delta_mass + sie1_2_sigma")
    lc = LossConfig.from_cfg(cfg)
    p, obs, scene = _midpoint_scene(cfg)
    idx, pred_pos, delta, pred_mag = _matched(obs)
    env = costfn.point_env(lc, delta, pred_mag, obs.magnifications[idx], obs.mag_errors[idx],
                           obs.pos_sigma_mas[idx], pred_pos=pred_pos, obs=obs, obs_idx=idx,
                           model=lc.model_vars(scene))
    assert isinstance(env["delta_x"], np.ndarray)             # the built-in array survived
    assert env["delta_mass"] == scene.components[1].params[0]
    assert env["sie1_2_sigma"] == 200.0 and env["c_2nd_lens_mass"] == 1e9


def test_model_variables_validate_against_the_file():
    cfg, issues = lint_text(MODEL_DAT + "######\nLoss = chi2_pos + chi2_mag + 0.01 * anfw1_c\n######\n",
                            "g.dat", with_defaults=True)
    assert not any(i.code == "bad_loss" for i in issues), [str(i) for i in issues]
    cfg, issues = lint_text(MODEL_DAT + "######\nLoss = chi2_pos + anfw1_q\n######\n",
                            "b.dat", with_defaults=True)
    bad = [i for i in issues if i.code == "bad_loss"]
    assert bad and "anfw1_q" in bad[0].message
    # the Python API dry-runs with the file's names too
    cfg, _ = lint_text(MODEL_DAT, "m.dat", with_defaults=True)
    assert costfn.check_loss("chi2_pos + anfw1_c", cfg=cfg) > 0
    try:
        costfn.check_loss("chi2_pos + anfw1_q", cfg=cfg)
        raise AssertionError("accepted an unknown model variable")
    except costfn.LossEvalError as exc:
        assert "anfw1_q" in str(exc)

    def prior_loss(chi2_pos, chi2_mag, anfw1_c, w=2.0):      # a parameter names a model variable
        return chi2_pos + chi2_mag + w * anfw1_c ** 2
    costfn.set_config_loss(cfg, prior_loss)
    assert "anfw1_c" in costfn.get_config_loss(cfg)
    assert LossConfig.from_cfg(cfg).wants_model()
    import glade
    assert "anfw1_c" in {v["name"] for v in glade.loss_variables(cfg)}
    assert "anfw1_c" in glade.loss_header(cfg, lang="zh")
    assert "anfw1_c" not in {v["name"] for v in glade.loss_variables()}


def test_model_variables_on_the_extend_path():
    from core.optimize.problem import OptProblem
    from core.optimize.scene import Scene, SceneComponent
    cfg, _ = lint_text(MODEL_DAT, "m.dat", with_defaults=True)
    costfn.set_config_loss(cfg, "pixel + prior_lens + 3 * anfw1_c", mode="extend")
    lc = ExtendLossConfig.from_cfg(cfg)
    assert lc.wants_model() and "model_names" not in repr(lc)
    p = OptProblem(cfg)
    scene = p.make_scene(np.array([0.5 * (d.lo + d.hi) for d in p.dims]))
    comp = (1.0, 2.0, 0.0, 0.0, 10.0, 0.5, 0.25, 0.0)
    assert abs(lc.combine(comp, scene=scene) - (10.0 + 0.25 + 3 * 42.5)) < 1e-12
    assert abs(lc.combine_missing(comp, 1, scene=scene) - (10.0 + 0.25 + 3 * 42.5)) < 1e-12
    assert lc.combine(comp) >= INVALID_LOSS                    # no scene -> rejected
    plain = ExtendLossConfig.from_cfg(cfg)
    costfn.clear_config_loss(cfg)
    assert not ExtendLossConfig.from_cfg(cfg).wants_model()


def _run_all() -> int:
    funcs = sorted((n, f) for n, f in globals().items()
                   if n.startswith("test_") and callable(f))
    # registry lookup walks ./InputFiles, so run from a scratch cwd: the
    # results must not depend on what the developer has saved in the WebUI
    here = os.getcwd()
    scratch = tempfile.TemporaryDirectory()
    os.chdir(scratch.name)
    try:
        return _run(funcs)
    finally:
        os.chdir(here)
        scratch.cleanup()


def _run(funcs) -> int:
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
