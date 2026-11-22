"""Tests for glafic <-> glade translation.

    python -m pytest core/tests/test_translate.py
    python core/tests/test_translate.py
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.format import has_errors, lint_text, load_config, parse_text, schema  # noqa: E402
from core.format.config import apply_defaults, merge  # noqa: E402
from core.format.validate import is_extend_mode  # noqa: E402
from core.format.values import Bounds, Fixed, SharedBounds  # noqa: E402
from core.translate import (  # noqa: E402
    UNUSED_SIGMA,
    combined_text,
    glade_to_glafic,
    glafic_file_to_glade,
    glafic_to_glade,
    looks_like_glafic_input,
    parse_glafic_input,
    parse_glafic_point_obs,
    parse_glafic_prior,
)
from core.translate import glafic_io  # noqa: E402
from core.translate.ranges import auto_box, clip_box, image_scale, limits  # noqa: E402


SN_BESTFIT = """
lens   sers    0.2160  9.896617e+09  2.656977e-03  2.758473e-02  2.986760e-01  1.124730e+02  3.939718e-01  1.057760e+00
lens   sers    0.2160  2.555580e+10  2.656977e-03  2.758473e-02  4.242340e-01  5.396370e+01  1.538855e+00  1.000000e+00
lens   sie     0.2160  1.183382e+02  2.656977e-03  2.758473e-02  1.571203e-01  2.920348e+01  0.000000e+00  0.000000e+00
point  0.4090  2.685497e-03  2.443616e-02
"""

GLAFIC_INPUT_WITH_STARTUP = """
omega      0.3
lambda     0.7
weos       -1.0
hubble     0.7
prefix     out
xmin       -0.5
ymin       -0.5
xmax        0.5
ymax        0.5
pix_ext     0.01
pix_poi     0.2
maxlev      5
startup 1 0 1
lens   point   0.2160  1.0e6  -0.25  0.0  0.0  0.0  0.0  0.0
point  0.4090  0.0027  0.0244
start_setopt
0 1 1 1 0 0 0 0
0 0 0
end_setopt
"""


def test_parse_glafic_canonical_lens_line():
    m = parse_glafic_input(SN_BESTFIT)
    assert len(m.lenses) == 3
    assert m.lenses[0].type == "sers"
    assert math.isclose(m.lenses[0].z, 0.216)
    assert math.isclose(m.lenses[0].params[0], 9.896617e9)   # sigma/mass
    assert len(m.lenses[0].params) == 7
    assert m.source_z == 0.409 and math.isclose(m.source_x, 2.685497e-03)


def test_parse_glafic_old_id_variant():
    # older 'lens TYPE id z p1..p7' (9 numbers) -> drop the leading id
    old = "lens sers 1 0.2160 9.9e9 0.0 0.0 0.3 112.0 0.39 1.05\npoint 0.409 0.0 0.0\n"
    m = parse_glafic_input(old)
    assert m.lenses[0].type == "sers"
    assert math.isclose(m.lenses[0].z, 0.216)
    assert math.isclose(m.lenses[0].params[0], 9.9e9)


def test_glafic_to_glade_produces_parseable_dat():
    out = glafic_to_glade(SN_BESTFIT)
    model_text = out["model"]
    # the translated model must parse cleanly with the glade parser
    pf = parse_text(model_text, path="translated.dat")
    assert len(pf.components) == 3
    assert pf.components[0].type == "sers"
    # all locked (no opt matrix) -> Fixed params
    assert all(isinstance(p, Fixed) for p in pf.components[0].params)
    # lens_z defined and referenced
    assert any(a.name == "lens_z" for a in pf.assignments)


def test_glafic_optmatrix_becomes_bounds():
    out = glafic_to_glade(GLAFIC_INPUT_WITH_STARTUP)
    pf = parse_text(out["model"], path="t.dat")
    comp = pf.components[0]
    assert comp.type == "point"
    # opt row "0 1 1 1 ..." => z fixed, p1(mass) p2(x) p3(y) optimizable
    assert isinstance(comp.params[0], Bounds)   # mass flagged
    assert isinstance(comp.params[1], Bounds)   # x flagged
    assert isinstance(comp.params[2], Bounds)   # y flagged
    # a flagged value becomes a real search box around it, never {v, v}
    assert comp.params[0].lo < 1.0e6 < comp.params[0].hi
    assert comp.params[1].lo < -0.25 < comp.params[1].hi
    assert all(isinstance(p, Fixed) for p in comp.params[3:])


def test_glade_to_glafic_midpoint_geometric_for_mass():
    glade = """
omega = 0.3
lambda_cosmo = 0.7
weos = -1.0
hubble = 0.7
source_z = 0.409
lens_z = 0.216
source_x = 0.0027
source_y = 0.0244
'point1': (1, 'point', lens_z, {1e5, 1e7}, {-0.30, -0.20}, 0.0)
"""
    cfg, _ = merge([parse_text(glade, path="g.dat")])
    apply_defaults(cfg)
    out = glade_to_glafic(cfg)
    m = parse_glafic_input(out["model"])
    assert len(m.lenses) == 1
    # mass {1e5,1e7} -> geometric mean 1e6
    assert math.isclose(m.lenses[0].params[0], 1.0e6, rel_tol=1e-9)
    # x {-0.30,-0.20} -> arithmetic mean -0.25
    assert math.isclose(m.lenses[0].params[1], -0.25, rel_tol=1e-9)
    assert m.source_z == 0.409


def test_round_trip_glafic_glade_glafic_preserves_model():
    m1 = parse_glafic_input(SN_BESTFIT)
    glade = glafic_to_glade(SN_BESTFIT)["model"]
    cfg, _ = merge([parse_text(glade, path="g.dat")])
    apply_defaults(cfg)
    m2 = parse_glafic_input(glade_to_glafic(cfg)["model"])
    assert len(m1.lenses) == len(m2.lenses) == 3
    for a, b in zip(m1.lenses, m2.lenses):
        assert a.type == b.type
        assert math.isclose(a.z, b.z, rel_tol=1e-6)
        for pa, pb in zip(a.params, b.params):
            assert math.isclose(pa, pb, rel_tol=1e-5, abs_tol=1e-9)
    assert math.isclose(m1.source_x, m2.source_x, rel_tol=1e-6)


def test_glade_to_glafic_obs_mas_to_arcsec():
    glade = """
omega = 0.3
source_z = 0.409
lens_z = 0.216
source_x = 0.0
source_y = 0.0
obs_positions_mas_list = [[-266.0, 0.4], [118.8, -221.9]]
obs_magnifications_list = [-35.6, 15.7]
obs_mag_errors_list = [2.1, 1.3]
obs_pos_sigma_mas_list = [0.41, 0.86]
center_offset_x = 0.0
center_offset_y = 0.0
obs_x_flip = False
'point1': (1, 'point', lens_z, 1e6, 0.1, 0.1)
"""
    cfg, _ = merge([parse_text(glade, path="g.dat")])
    apply_defaults(cfg)
    out = glade_to_glafic(cfg)
    assert out["obs"]
    m = parse_glafic_input(out["obs"])
    assert m.obs is not None and len(m.obs.images) == 2
    # -266 mas -> -0.266 arcsec
    assert math.isclose(m.obs.images[0][0], -0.266, rel_tol=1e-6)


_GLADE_BRACES = """
omega = 0.3
lambda_cosmo = 0.7
weos = -1.0
hubble = 0.7
source_z = 2.0
lens_z = 0.5
source_x = {-0.2, 0.2}
source_y = {-0.2, 0.2}
obs_positions_mas_list = [[-1500.0, 800.0], [1200.0, -900.0], [400.0, 1300.0]]
obs_magnifications_list = [-3.5, 2.1, -1.5]
obs_mag_errors_list = [0.3, 0.2, 0.2]
obs_pos_sigma_mas_list = [5.0, 5.0, 5.0]
center_offset_x = 0.1
center_offset_y = -0.05
obs_x_flip = True
'sie1': (1, 'sie', lens_z, {250, 400}, {-0.1, 0.1}, {-0.1, 0.1}, {0.0, 0.4}, {0, 180}, 0.0)
"""


def test_glade_to_glafic_braces_emit_optimize_and_setopt():
    cfg, _ = merge([parse_text(_GLADE_BRACES, path="g.dat")])
    apply_defaults(cfg)
    out = glade_to_glafic(cfg, base_name="demo")
    assert out["optimize"] is True
    model = out["model"]
    # the matrix + amoeba command + the two referenced files must all be present
    assert "start_setopt" in model and "end_setopt" in model
    assert "\noptimize\n" in model
    assert "readobs_point demo_obs.dat" in model
    assert "parprior demo_prior.dat" in model
    assert "end_startup" in model            # required by glafic, was missing before
    # the setopt flags round-trip through the parser: sie sigma/x/y/e/pa optimizable
    m = parse_glafic_input(model)
    assert m.lenses[0].opt == [0, 1, 1, 1, 1, 1, 0, 0]
    assert m.point_opt == [0, 1, 1]          # source x,y free, zs fixed
    # prior ranges cover the five lens params + the two source coords
    assert out["prior"].count("range lens 1") == 5
    assert out["prior"].count("range point 1") == 2
    # constraint is a readobs_point file (no start_obs wrapper) with the x-flip +
    # center-offset applied: obs x = -(-1500/1000) - (-0.1) = 1.6
    assert "start_obs" not in out["constraint"]
    first = [ln for ln in out["constraint"].splitlines()
             if ln.strip() and not ln.startswith("#")][1].split()
    assert math.isclose(float(first[0]), 1.6, rel_tol=1e-6)
    # the flux column is |mu|; under the default abs_mag = True a sign is
    # not a parity constraint, so the parity column stays 0 (deriving it
    # from the sign made glafic reject every model of all-positive data)
    assert float(first[2]) == 3.5 and int(first[-1]) == 0
    # ... and the model tells glafic the flux column IS the magnification
    assert m.secondary["chi2_usemag"] == -1


def _constraint_rows(out):
    return [ln.split() for ln in out["constraint"].splitlines()
            if ln.strip() and not ln.startswith("#")][1:]


def test_glade_to_glafic_flux_column_follows_mag_type_and_parity():
    def export(extra):
        cfg, _ = merge([parse_text(_GLADE_BRACES + extra, path="g.dat")])
        apply_defaults(cfg)
        return glade_to_glafic(cfg, base_name="demo")

    # flux ratios: glafic's relative-flux chi2 (free normalisation), no parity
    out = export("mag_type = 'ratio'\n")
    assert parse_glafic_input(out["model"]).secondary["chi2_usemag"] == 0
    assert "chi2_usemag" in out["model"].split("startup")[0]
    assert [int(r[-1]) for r in _constraint_rows(out)] == [0, 0, 0]
    assert [float(r[2]) for r in _constraint_rows(out)] == [3.5, 2.1, 1.5]

    # a signed comparison (abs_mag = False) keeps the sign as a parity flag
    out = export("abs_mag = False\n")
    assert parse_glafic_input(out["model"]).secondary["chi2_usemag"] == -1
    assert [int(r[-1]) for r in _constraint_rows(out)] == [-1, 1, -1]

    # a glafic file's own parity column round-trips whatever abs_mag says
    out = export("obs_parity_list = [1, 0, -1]\n")
    assert [int(r[-1]) for r in _constraint_rows(out)] == [1, 0, -1]

    # "not a constraint" (1e30) goes back to glafic's sigma of 0, and a small
    # flux / error keeps its digits (a rounded-to-zero error means "unused")
    text = (_GLADE_BRACES
            .replace("obs_magnifications_list = [-3.5, 2.1, -1.5]",
                     "obs_magnifications_list = [3.5e-7, 2.1e-7, 1.5e-7]")
            .replace("obs_mag_errors_list = [0.3, 0.2, 0.2]",
                     "obs_mag_errors_list = [3.0e-8, 1e30, 2.0e-8]")
            + "mag_type = 'ratio'\n")
    cfg, _ = merge([parse_text(text, path="g.dat")])
    apply_defaults(cfg)
    rows = _constraint_rows(glade_to_glafic(cfg, base_name="demo"))
    assert [float(r[2]) for r in rows] == [3.5e-7, 2.1e-7, 1.5e-7]
    assert [float(r[4]) for r in rows] == [3.0e-8, 0.0, 2.0e-8]

    # a model with nothing to optimise reads no constraint file: no flux key
    cfg, _ = merge([parse_text(_GLADE_BRACES.replace("{-0.2, 0.2}", "0.0")
                               .replace("{250, 400}, {-0.1, 0.1}, {-0.1, 0.1}, "
                                        "{0.0, 0.4}, {0, 180}",
                                        "300, 0.0, 0.0, 0.2, 10.0"), path="g.dat")])
    apply_defaults(cfg)
    out = glade_to_glafic(cfg)
    assert out["optimize"] is False and "chi2_usemag" not in out["model"]


def test_glade_to_glafic_shared_var_emits_match_tie():
    # one shared {lo,hi} variable referenced by TWO lens params must export as a
    # single free dimension + a glafic `match` tie (not two independent dims).
    glade = """
omega = 0.3
source_z = 2.0
lens_z = 0.5
source_x = 0.0
source_y = 0.0
shared_pa = {0.0, 180.0}
'sie1': (1, 'sie', lens_z, {250, 400}, 0.0, 0.0, 0.2, shared_pa, 0.0)
'sie2': (2, 'sie', lens_z, {250, 400}, 0.1, 0.1, 0.2, shared_pa, 0.0)
"""
    cfg, _ = merge([parse_text(glade, path="g.dat")])
    apply_defaults(cfg)
    out = glade_to_glafic(cfg, base_name="sh")
    prior = out["prior"]
    # the shared pa (p5 -> param_no 6) is a free dim on the FIRST lens only...
    assert "range lens 1 6" in prior
    assert "range lens 2 6" not in prior
    # ...and the second reference is hard-tied to it via match (rat 1.0, sig 0.0)
    assert "match lens 2 6 1 6 1.0 0.0" in prior
    # setopt: lens1 pa flag set (free), lens2 pa flag clear (driven by match)
    m = parse_glafic_input(out["model"])
    assert m.lenses[0].opt[5] == 1
    assert m.lenses[1].opt[5] == 0


def test_glade_to_glafic_no_braces_stays_findimg_only():
    glade = """
omega = 0.3
source_z = 0.409
lens_z = 0.216
source_x = 0.0
source_y = 0.0
'point1': (1, 'point', lens_z, 1e6, 0.1, 0.1)
"""
    cfg, _ = merge([parse_text(glade, path="g.dat")])
    apply_defaults(cfg)
    out = glade_to_glafic(cfg)
    assert out["optimize"] is False
    assert "optimize" not in out["model"]
    assert "start_setopt" not in out["model"]
    assert out["prior"] == "" and out["constraint"] == ""


def test_looks_like_glafic_input_discriminates():
    assert looks_like_glafic_input(GLAFIC_INPUT_WITH_STARTUP) is True
    assert looks_like_glafic_input(SN_BESTFIT) is True       # has 'lens' lines
    glade = "omega = 0.3\n'sie1': (1, 'sie', 0.5, 300.0, 0.0, 0.0)\n"
    assert looks_like_glafic_input(glade) is False
    # only real lines count: a glade file may talk about glafic in a comment
    # (load_config relies on this to tell the two apart)
    assert looks_like_glafic_input(
        "# from the start_command block; startup 2 0 1\nomega = 0.3\n") is False
    assert looks_like_glafic_input("DE_MAXITER = 5\n") is False
    assert looks_like_glafic_input(
        "# see glafic.org\nstartup 1 0 1\nlens sie 0.5 300 0 0 0.3 0 0 0\n"
        "point 2 0 0\nend_startup\n") is True
    assert looks_like_glafic_input(
        "from glade import glafic\nglafic.init(0.3, 0.7, -1.0, 0.7, 'o', "
        "-1, -1, 1, 1, 0.01, 0.1, 5)\n") is False       # a python driver


# --------------------------------------------------------------------------- #
# a whole glafic fit: input + observation + prior files -> a config that runs
# --------------------------------------------------------------------------- #

# glafic's own point-source example (glafic2/samples/point.input and the two
# files it loads), kept here so the tests do not depend on the samples folder.
POINT_INPUT = """
## a quad, as written for glafic
omega     0.3
lambda    0.7
weos      -1.0
hubble    0.7
prefix    out
xmin      -5.0
ymin      -5.0
xmax      5.0
ymax      5.0
pix_ext   0.02
pix_poi   0.5
maxlev    5

chi2_splane    0
chi2_checknimg 1
chi2_usemag    0
hvary          1

startup 2 0 1
lens sie   0.5 300.0  0.0 0.0 0.35   0.0 0.0 0.0
lens pert  0.5   2.0  0.0 0.0 0.05  60.0 0.0 0.0
point 2.0 -0.15 0.05
end_startup

start_setopt
0 1 1 1 1 1 0 0
0 0 0 0 1 1 0 0
0 1 1
end_setopt

start_command
readobs_point obs_point.dat
parprior prior_point.dat
optimize
findimg
quit
"""
POINT_OBS = """# id nimg zs zserr
1 4 2.0 0.0
-0.953 -1.742  1.0 0.01 0.1   2.9 0.3    0 #  1
 1.410  1.354  0.9 0.01 0.1   0.0 1.0e-6 0 #  1
-1.279  1.208  0.8 0.01 0.1  30.0 0.3    0 # -1
 1.262 -1.372  1.0 0.01 0.1  18.0 0.3    0 # -1
"""
POINT_PRIOR = """gauss lens 1 3 0.0 0.04
gauss lens 1 4 0.0 0.04
range lens 2 5 0.0 0.4
match lens 2 3 1 3 1.0 0.0
match lens 2 4 1 4 1.0 0.0
#gauss hubble 0.72 0.08
"""


def _load(docs, backend="cpu"):
    return lint_text(combined_text(docs), path="t.input", backend=backend,
                     with_defaults=True)


def _errors(issues):
    return [str(i) for i in issues if i.is_error]


def test_secondary_keys_match_glafic_source():
    # the three tuples mirror init_para2_body(); a glafic upgrade shows up here
    src = os.path.join(_ROOT, "glafic2", "init.c")
    if not os.path.isfile(src):
        print("    (skipped: glafic2/init.c not present)")
        return
    with open(src, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    a = text.index("void init_para2_body")
    body = text[a:text.index("void startup(", a)]
    for letter, keys in (("D", glafic_io.SECONDARY_INT_KEYS),
                         ("E", glafic_io.SECONDARY_FLOAT_KEYS),
                         ("S", glafic_io.SECONDARY_STR_KEYS)):
        found = set(re.findall(r"PAREADX%s\((\w+)," % letter, body))
        assert found == set(keys), (letter, found ^ set(keys))


def test_parse_point_obs_and_prior_files():
    obs = parse_glafic_point_obs(POINT_OBS)
    assert list(obs) == [1]
    o = obs[1]
    assert o.zs == 2.0 and len(o.images) == 4
    assert o.images[0] == (-0.953, -1.742, 1.0, 0.01, 0.1, 0.0)
    assert o.td[0] == (2.9, 0.3) and o.td[1] == (0.0, 1.0e-6)
    # two sources; a header may leave the redshift out (glafic keeps the model's)
    multi = parse_glafic_point_obs(
        "1 1\n0.1 0.2 0 0.01 0 0 0 0\n2 2\n0.3 0.4 0 0.01 0 0 0 1\n"
        "0.5 0.6 0 0.01 0 0 0 -1\n")
    assert sorted(multi) == [1, 2] and multi[1].zs is None
    assert [im[5] for im in multi[2].images] == [1.0, -1.0]
    for bad in ("1 3 2.0\n0 0 0 0 0 0 0 0\n", "not an obs file\n"):
        try:
            parse_glafic_point_obs(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)

    pri = parse_glafic_prior(
        POINT_PRIOR + "relrange lens 1 2 2 2 0.5 2.0\nrange hubble 0.5 0.9\n"
        "match poilens 2 1 2 1 1.0 0.0\nrange psf 2 0.0 0.1\nnonsense line\n")
    assert [(p.kind, p.target) for p in pri] == [
        ("gauss", "lens"), ("gauss", "lens"), ("range", "lens"), ("match", "lens"),
        ("match", "lens"), ("relrange", "lens"), ("range", "hubble"),
        ("match", "poilens"), ("range", "psf")]
    assert (pri[0].i, pri[0].j, pri[0].a, pri[0].b) == (1, 3, 0.0, 0.04)
    m = pri[3]
    assert (m.i, m.j, m.ii, m.jj, m.a, m.b) == (2, 3, 1, 3, 1.0, 0.0)
    assert (pri[6].a, pri[6].b) == (0.5, 0.9)


def test_setopt_rows_follow_startup_order():
    # glafic hands the flag rows out in the order the lens / extend / point /
    # psf lines appear (order_opt in init.c), not "lenses first"
    text = """
startup 1 1 1
point 2.0 0.1 0.2
extend sersic 2.0 10.0 0.0 0.0 0.2 30.0 0.3 1.0
lens sie 0.5 300.0 0.0 0.0 0.3 0.0 0.0 0.0
psf 0.8 0.02 60.0 5.0 1.2 0.02 -30.0 3.0 1.0
end_startup
start_setopt
0 1 1
0 1 0 0 0 0 0 0
0 1 1 1 0 0 0 0
0 0 0 0 0 0 0 0 0
end_setopt
start_command
readobs_extend obs.fits mask.fits
readnoise_extend noise.fits
readpsf psf.fits
mapprior map.dat
reset_par chi2_usemag 1
quit
optimize
"""
    m = parse_glafic_input(text)
    assert m.points[0].opt == [0, 1, 1] and m.point_opt == [0, 1, 1]
    assert (m.source_z, m.source_x, m.source_y) == (2.0, 0.1, 0.2)
    assert m.extends[0].opt == [0, 1, 0, 0, 0, 0, 0, 0]
    assert m.lenses[0].opt == [0, 1, 1, 1, 0, 0, 0, 0]
    assert m.psf is not None and len(m.psf) == 9
    assert (m.extended_file, m.mask_file, m.noise_file, m.psf_file,
            m.map_prior_file) == ("obs.fits", "mask.fits", "noise.fits",
                                  "psf.fits", "map.dat")
    # the command block is recorded, and ends at quit
    assert [c[0] for c in m.commands] == ["readobs_extend", "readnoise_extend",
                                          "readpsf", "mapprior", "reset_par"]


def test_glafic_fit_translates_into_a_runnable_config():
    docs = glafic_to_glade(POINT_INPUT, obs_text=POINT_OBS, prior_text=POINT_PRIOR,
                           source="quad.input")
    for backend in ("cpu", "gpu", "glafic"):
        cfg, issues = _load(docs, backend)
        assert not _errors(issues), (backend, _errors(issues))
    sie, pert = cfg.components
    # a free glafic parameter is a real box around its value -- never {v, v}
    assert isinstance(sie.params[0], Bounds)
    assert (sie.params[0].lo, sie.params[0].hi) == (150.0, 600.0)
    # a gauss prior gives mean +/- 5 sigma, on the dimension `match` shares
    assert isinstance(sie.params[1], SharedBounds)
    assert sie.params[1].name == pert.params[1].name
    assert (sie.params[1].lo, sie.params[1].hi) == (-0.2, 0.2)
    assert sie.params[2].name == pert.params[2].name != sie.params[1].name
    # the user's range prior; its 0 is lifted (a shear is searched in log10)
    assert pert.params[3].hi == 0.4 and 0.0 < pert.params[3].lo < 0.05
    # what glafic keeps fixed stays locked
    assert isinstance(sie.params[5], Fixed) and isinstance(pert.params[0], Fixed)
    assert cfg.cosmology["hubble"] == 0.7
    # the source box is centred on the glafic start
    sx, sy = cfg.source["source_x"], cfg.source["source_y"]
    assert sx.lo < -0.15 < sx.hi and math.isclose(0.5 * (sx.lo + sx.hi), -0.15)
    assert sy.lo < 0.05 < sy.hi
    # a free main-lens model is still a lens, not a sub-halo marker
    assert sie.category_override == "lens"
    # glafic's chi2 as the cost function, its image-count rule as GLADE keys
    block = cfg.algorithm["Loss"].source
    # chi2_usemag 0 (relative fluxes, one free normalisation) is GLADE's own
    # mag_type = 'ratio': the block uses the built-in chi2_mag
    assert "chi2_mag" in block and "chi2_flux" not in block
    assert "sie1_x" in block and "Loss = chi2_pos" in block
    assert cfg.obs["mag_type"] == "ratio" and cfg.algorithm["abs_mag"] is True
    from core.optimize.loss import LossConfig
    assert LossConfig.from_cfg(cfg).mag_type == "ratio"
    assert cfg.algorithm["center_image_ignore"] is True
    assert cfg.algorithm["ignore_center_mag"] == 0.0
    # observations: arcsec -> mas, in glafic's own frame
    assert cfg.obs["obs_positions_mas_list"][0] == [-953.0, -1742.0]
    assert cfg.obs["obs_pos_sigma_mas_list"] == [10.0] * 4
    assert cfg.obs["obs_magnifications_list"] == [1.0, 0.9, 0.8, 1.0]
    assert cfg.obs["obs_td_list"] == [2.9, 0.0, 30.0, 18.0]
    assert cfg.obs["center_offset_x"] == 0.0 and cfg.obs["obs_x_flip"] is False
    notes = " | ".join(docs["notes"])
    assert "time delays" in notes and "hvary 1" in notes


def test_free_lock_writes_values_not_boxes():
    docs = glafic_to_glade(POINT_INPUT, obs_text=POINT_OBS, prior_text=POINT_PRIOR,
                           free="lock")
    cfg, issues = _load(docs)
    assert not _errors(issues), _errors(issues)
    assert all(isinstance(p, Fixed) for c in cfg.components for p in c.params)
    assert not cfg.user_vars
    assert cfg.source["source_x"] == -0.15
    assert "Loss = chi2_pos + chi2_mag" in cfg.algorithm["Loss"].source
    try:
        glafic_to_glade(POINT_INPUT, free="maybe")
    except ValueError:
        pass
    else:
        raise AssertionError("free='maybe' accepted")
    try:
        glafic_to_glade("omega 0.3\nstartup 0 0 0\nend_startup\n")
    except ValueError:
        pass
    else:
        raise AssertionError("a model without a lens accepted")


def test_unused_errors_and_position_only_loss():
    # sigma = 0 is glafic for "not a constraint": no flux anywhere, and no
    # position for the second image
    obs = "1 2 2.0\n0.5 0.6 0.0 0.01 0.0 0 0 0\n-0.4 -0.5 0.0 0.0 0.0 0 0 0\n"
    text = ("startup 1 0 1\nlens sie 0.5 200.0 0.0 0.0 0.2 10.0 0.0 0.0\n"
            "point 2.0 0.01 0.02\nend_startup\n"
            "start_setopt\n0 1 0 0 1 1 0 0\n0 1 1\nend_setopt\n")
    docs = glafic_to_glade(text, obs_text=obs)
    cfg, issues = _load(docs)
    assert not _errors(issues), _errors(issues)
    assert cfg.obs["obs_mag_errors_list"] == [UNUSED_SIGMA, UNUSED_SIGMA]
    assert cfg.obs["obs_pos_sigma_mas_list"] == [10.0, UNUSED_SIGMA]
    block = cfg.algorithm["Loss"].source
    assert "Loss = chi2_pos\n" in block and "chi2_flux" not in block
    assert "mag_type" not in cfg.obs            # no flux is used: nothing to say
    assert any("sigma_pos is 0" in n for n in docs["notes"])


def test_notes_say_what_glade_cannot_express():
    text = (POINT_INPUT
            .replace("chi2_splane    0", "chi2_splane    1")
            .replace("chi2_checknimg 1", "chi2_checknimg 0\nnfw_users 1")
            .replace("startup 2 0 1", "startup 2 0 2")
            .replace("point 2.0 -0.15 0.05", "point 2.0 -0.15 0.05\npoint 1.2 0.0 0.0")
            .replace("0 1 1\nend_setopt", "0 1 1\n1 1 1\nend_setopt")
            .replace("optimize\n", "mapprior map.dat\nreset_lens 1 2 310.0\noptimize\n"))
    obs = POINT_OBS.replace("0 #  1", "1 #  1").replace("0 # -1", "-1 # -1") \
        + "2 1 1.2\n0.2 0.1 0.0 0.01 0.0 0 0 0\n"
    prior = (POINT_PRIOR + "relrange lens 1 2 2 5 100.0 100000.0\n"
             "match lens 2 6 1 6 2.0 0.0\nmatch lens 1 5 1 5 1.0 0.0\n")
    docs = glafic_to_glade(text, obs_text=obs, prior_text=prior)
    cfg, issues = _load(docs)
    assert not _errors(issues), _errors(issues)
    notes = " | ".join(docs["notes"])
    for word in ("chi2_splane 1", "chi2_checknimg 0", "nfw_users 1",
                 "2 point sources", "mapprior", "parity", "ratio of 2.0",
                 "reset_lens"):
        assert word in notes, (word, notes)
    assert cfg.algorithm["center_image_ignore"] is False
    block = cfg.algorithm["Loss"].source
    assert block.count("Loss = INVALID") == 2          # parity + relrange
    assert "100.0 * pert1_gamma <= sie1_sigma <= 100000.0 * pert1_gamma" in block
    # the tie with a ratio is not a shared variable: pert's angle is locked at
    # twice the sie's start value, and a self-reference is no tie at all
    pert = cfg.components[1]
    assert isinstance(pert.params[4], Fixed) and pert.params[4].value == 0.0
    assert cfg.obs["obs_parity_list"] == [1, 1, -1, -1]


def test_load_config_takes_a_glafic_input():
    with tempfile.TemporaryDirectory() as d:
        inp = os.path.join(d, "quad.input")
        for name, text in (("quad.input", POINT_INPUT), ("obs_point.dat", POINT_OBS),
                           ("prior_point.dat", POINT_PRIOR),
                           ("de.dat", "DE_MAXITER = 5\n")):
            with open(os.path.join(d, name), "w", encoding="utf-8") as fh:
                fh.write(text)
        cfg, issues = load_config([inp], backend="cpu")
        assert not _errors(issues), _errors(issues)
        codes = [i.code for i in issues]
        assert "glafic_input" in codes and "glafic_input_note" in codes
        assert len(cfg.components) == 2 and len(cfg.obs["obs_positions_mas_list"]) == 4
        # the same result as the files written out by the translator
        docs = glafic_file_to_glade(inp)
        assert docs["files"] == ["obs_point.dat", "prior_point.dat"]
        cfg2, _issues2 = _load(docs)
        assert ([(c.name, c.type, c.z, c.params) for c in cfg2.components]
                == [(c.name, c.type, c.z, c.params) for c in cfg.components])
        # a glafic input and glade .dat files mix in one selection
        cfg, issues = load_config([inp, os.path.join(d, "de.dat")], backend="cpu")
        assert not _errors(issues) and cfg.algorithm["DE_MAXITER"] == 5
        # without its observation file it is a model only: the usual error
        os.remove(os.path.join(d, "obs_point.dat"))
        cfg, issues = load_config([inp], backend="cpu")
        assert any(i.code == "missing_obs" for i in issues)
        assert any("was not found" in i.message for i in issues)
        # an input with no lens is a clean error, not a crash
        with open(inp, "w", encoding="utf-8") as fh:
            fh.write("omega 0.3\nstartup 0 0 0\nend_startup\n")
        cfg, issues = load_config([inp], backend="cpu")
        assert any(i.code == "syntax" and "no lens" in i.message for i in issues)


def test_python_driver_through_the_glade_alias_is_recognised():
    script = (
        "import glade\n"
        "glade.glafic.init(0.3, 0.7, -1.0, 0.7, 'out', -2.0, -2.0, 2.0, 2.0, 0.04, 0.2, 5)\n"
        "glade.glafic.startup_setnum(1, 0, 1)\n"
        "glade.glafic.set_lens(1, 'sie', 0.5, 300.0, 0.0, 0.0, 0.3, 10.0, 0.0, 0.0)\n"
        "glade.glafic.set_point(1, 2.0, 0.05, 0.02)\n"
        "glade.glafic.setopt_lens(1, 0, 1, 0, 0, 1, 1, 0, 0)\n"
        "glade.glafic.setopt_point(1, 0, 1, 1)\n")
    assert glafic_io.looks_like_python(script)
    assert glafic_io.looks_like_python("from glade import glafic\n")
    assert not glafic_io.looks_like_python("# see glafic.org for the manual\n")
    pf = parse_text(glafic_to_glade(script)["model"], path="t.dat")
    comp = pf.components[0]
    assert comp.type == "sie" and isinstance(comp.params[0], Bounds)
    assert isinstance(comp.params[1], Fixed) and isinstance(comp.params[3], Bounds)


def test_default_boxes_stay_inside_model_limits():
    # windows centred on the glafic start value
    assert auto_box("sie", "x", False, 0.3, 2.0) == (-0.2, 0.8)
    assert auto_box("", "x", False, -0.15, 2.0, source=True) == (-1.15, 0.85)
    assert auto_box("sie", "pa", False, 60.0, 2.0) == (-30.0, 150.0)
    assert auto_box("sie", "sigma", True, 300.0, 2.0) == (150.0, 600.0)
    assert auto_box("nfw", "mass", True, 1.0e12, 2.0) == (1.0e11, 1.0e13)
    # ... and never beyond what glafic's models accept (it exits on that)
    for model, pname, v in (("pow", "gamma", 2.9), ("sers", "n", 15.0),
                            ("gnfw", "alpha", 1.9), ("ein", "alpha", 0.05),
                            ("sie", "e", 0.9), ("acnfw", "b", 80.0),
                            ("pow", "gamma", 1.1), ("sers", "n", 0.1)):
        lo, hi = auto_box(model, pname, False, v, 2.0)
        lo, hi, _changed = clip_box(model, pname, False, lo, hi, v)
        pl, ph, _open = limits(model, pname)
        assert pl <= lo < hi <= ph, (model, pname, lo, hi)
    # a log-searched parameter cannot start at 0: two decades below the start
    assert clip_box("pert", "gamma", True, 0.0, 0.4, 0.05) == (0.0005, 0.4, True)
    assert clip_box("sie", "pa", False, -90.0, 90.0, 0.0) == (-90.0, 90.0, False)
    # a start value of 0 says nothing about the scale: still a usable box
    for model, pname, is_mass in (("pert", "kappa", True), ("sie", "sigma", True),
                                  ("point", "mass", True), ("sie", "rcore", False),
                                  ("king", "c", False), ("jaffe", "rco", False)):
        lo, hi = auto_box(model, pname, is_mass, 0.0, 2.0)
        lo, hi, _changed = clip_box(model, pname, is_mass, lo, hi, 0.0)
        assert 0.0 <= lo < hi and (lo > 0.0 or not is_mass), (model, pname, lo, hi)
    assert image_scale([(0.0, 0.0, 1.0), (3.0, 4.0, 1.0)], {}) == 2.5
    assert image_scale(None, {"xmin": -4, "xmax": 4, "ymin": -2, "ymax": 2}) == 0.5


_TYPICAL = {"mass": 1.0e11, "sigma": 200.0, "x": 0.1, "y": -0.1, "e": 0.2,
            "pa": 30.0, "rcore": 0.01, "a": 1.0, "rco": 0.05, "re": 0.5,
            "n": 2.0, "c": 6.0, "alpha": 0.5, "t": 5.0, "b": 1.0, "rc": 0.1,
            "rb": 0.5, "zs_fid": 2.0, "gamma": 0.05, "theta_gamma": 20.0,
            "kappa": 0.02, "kappa0": 0.5, "m": 3.0, "epsilon": 0.1}
# parameters for which 0 is a legitimate glafic start value
_ZERO_OK = ("x", "y", "e", "pa", "theta_gamma", "rcore", "rco", "kappa",
            "kappa0", "mass", "sigma")


def test_every_lens_model_translates_with_all_flags_free():
    obs = "1 2 2.0\n0.9 0.8 3.0 0.01 0.3 0 0 0\n-0.7 -0.6 2.0 0.01 0.2 0 0 0\n"
    for key, spec in schema.MODELS.items():
        if spec.category == "extend":
            continue
        for zero in (False, True):
            vals = []
            for ps in spec.params:
                v = 0.0 if ps.name.startswith("_") else _TYPICAL[ps.name]
                if ps.name == "gamma" and key in ("pow", "powpot"):
                    v = 2.0                         # a density slope, not a shear
                if zero and ps.name in _ZERO_OK:
                    v = 0.0
                vals.append(v)
            vals = (vals + [0.0] * 7)[:7]
            text = ("startup 1 0 1\nlens %s 0.5 %s\npoint 2.0 0.01 0.02\n"
                    "end_startup\nstart_setopt\n0 1 1 1 1 1 1 1\n0 1 1\n"
                    "end_setopt\n" % (key, " ".join(repr(v) for v in vals)))
            docs = glafic_to_glade(text, obs_text=obs)
            cfg, issues = _load(docs)
            assert not _errors(issues), (key, zero, _errors(issues))
            boxes = [p for c in cfg.components for p in c.params
                     if isinstance(p, Bounds)]
            assert boxes and all(b.lo < b.hi for b in boxes), (key, zero)
            for b, ps in zip(cfg.components[0].params, spec.params):
                if isinstance(b, Bounds) and ps.is_mass:
                    assert b.lo > 0.0, (key, ps.name)


EXTEND_INPUT = """
omega     0.3
lambda    0.7
weos      -1.0
hubble    0.7
prefix    out
xmin      -40.0
ymin      -40.0
xmax      40.0
ymax      40.0
pix_ext   0.2
pix_poi   3.0
maxlev    5
obs_gain  3.0

startup 1 2 0
lens nfwpot 0.3 1.2e15 0.0 0.0 0.3 0.0 6.0  0.0
extend sersic 1.5 100.0 -1.0  2.0 0.2  45.0 0.5 1.0
extend sersic 2.5 100.0  4.0  5.0 0.2 -20.0 0.4 1.0
end_startup

start_setopt
0 1 0 0 1 1 0 0
0 1 1 1 0 0 0 0
0 1 1 1 0 0 0 0
end_setopt

start_command
readobs_extend obs_extend.fits mask_extend.fits
parprior prior_extend.dat
optextend
quit
"""


def test_extend_input_file_translates():
    docs = glafic_to_glade(EXTEND_INPUT, prior_text="range lens 1 2 1.0e14 1.0e16\n")
    cfg, issues = _load(docs)
    assert not _errors(issues), _errors(issues)
    assert is_extend_mode(cfg)
    ext = [c for c in cfg.components if c.type == "extsersic"]
    # each extended source keeps its own redshift
    assert [c.z.value for c in ext] == [1.5, 2.5]
    assert cfg.get("extended_file") == "obs_extend.fits"
    assert cfg.get("extend_mask_file") == "mask_extend.fits"
    assert cfg.get("prior_file") == "prior_extend.dat"     # glafic reads it itself
    # the range row is the search box; the flagged extend parameters get one too
    nfw = cfg.components[0]
    assert (nfw.params[0].lo, nfw.params[0].hi) == (1.0e14, 1.0e16)
    assert isinstance(ext[0].params[0], Bounds) and isinstance(ext[0].params[3], Fixed)
    # glafic's own c2calc as an explicit block, not the legacy W_* keys
    assert "pixel" in cfg.algorithm["Loss"].source
    assert not any(i.code == "legacy_loss_keys" for i in issues)


def test_amoeba_result_splice_carries_varied_cosmology():
    from webui.runjob import _extract_optresult_cosmology, _splice_glafic_model
    opt = ("omega = 0.3000  lambda = 0.7000  weos = -1.0000  hubble = 0.7100\n"
           "lens   sie  0.5 310.0 0.0 0.0 0.33 10.0 0.0 0.0\n"
           "------\n"
           "omega = 0.3000  lambda = 0.7000  weos = -1.0000  hubble = 0.7382\n"
           "lens   sie     0.5000  3.213068e+02  6.6e-03 -1.4e-03  3.09e-01  2.31e+01  0.0  0.0\n"
           "lens   pert    0.5000  2.0  6.6e-03 -1.4e-03  9.56e-02  9.31e+01  0.0  0.0\n"
           "point  2.0000  4.76e-02 -2.09e-02\n")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "out_optresult.dat")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(opt)
        cosmo = _extract_optresult_cosmology(path)
        assert cosmo == {"omega": 0.3, "lambda": 0.7, "weos": -1.0, "hubble": 0.7382}
        assert _extract_optresult_cosmology(os.path.join(d, "missing.dat")) == {}
    lines = [ln for ln in opt.splitlines()[4:]]
    m = parse_glafic_input(_splice_glafic_model(POINT_INPUT, lines, cosmo))
    assert math.isclose(m.lenses[0].params[0], 321.3068)
    assert m.primary["hubble"] == 0.7382 and m.primary["omega"] == 0.3
    # a parameter glafic did not vary keeps the template's own value
    fixed = POINT_INPUT.replace("hvary          1", "hvary          0")
    m = parse_glafic_input(_splice_glafic_model(fixed, lines, cosmo))
    assert m.primary["hubble"] == 0.7 and math.isclose(m.source_x, 0.0476)


# --------------------------------------------------------------------------- #
# live: the translated loss IS glafic's chi2 (a child interpreter, because a
# glafic error ends the process it happens in)
# --------------------------------------------------------------------------- #

_LIVE_CHI2 = r"""
import math, os, sys, tempfile
import numpy as np
sys.path.insert(0, sys.argv[1])
try:
    import glade                                        # noqa: F401  (paths)
    import glafic
    if not hasattr(glafic, "c2calc_each"):
        raise ImportError("no c2calc_each")
except Exception as exc:
    print("SKIP", exc)
    raise SystemExit(0)
from core.tests.test_translate import POINT_INPUT, POINT_OBS, POINT_PRIOR
from core.format import lint_text
from core.optimize.loss import LossConfig
from core.optimize.objective import Objective
from core.optimize.problem import OptProblem
from core.optimize.scene import build_obs
from core.translate import combined_text, glafic_to_glade

work = tempfile.mkdtemp()
for name, text in (("obs.dat", POINT_OBS), ("prior.dat", POINT_PRIOR)):
    with open(os.path.join(work, name), "w") as fh:
        fh.write(text)
# a model off the best fit, so that every chi2 term is non-zero
LENS = [("sie", 0.5, [320.0, 0.013, -0.021, 0.30, 20.0, 0.0, 0.0]),
        ("pert", 0.5, [2.0, 0.013, -0.021, 0.10, 90.0, 0.0, 0.0])]
SRC = (2.0, 0.045, -0.018)
WANT = {"source_x": SRC[1], "source_y": SRC[2], "tie1_x": 0.013, "tie2_y": -0.021,
        "sie1.sigma": 320.0, "sie1.e": 0.30, "sie1.pa": 20.0,
        "pert1.gamma": 0.10, "pert1.theta_gamma": 90.0}
for usemag in (0, -1, 1):
    glafic.init(0.3, 0.7, -1.0, 0.7, os.path.join(work, "o"), -5.0, -5.0, 5.0, 5.0,
                0.02, 0.5, 5, verb=0)
    glafic.set_secondary("chi2_usemag %d" % usemag, verb=0)
    glafic.startup_setnum(2, 0, 1)
    for i, (t, z, p) in enumerate(LENS, 1):
        glafic.set_lens(i, t, z, *p)
    glafic.set_point(1, *SRC)
    glafic.setopt_point(1, 0, 0, 0)                     # score the model as it is
    glafic.model_init(verb=0)
    glafic.readobs_point(os.path.join(work, "obs.dat"), verb=0)
    glafic.parprior(os.path.join(work, "prior.dat"), verb=0)
    pos, flux, td, prior_pt, _pix, _pe, prior_lens, _pen = glafic.c2calc_each()
    glafic.quit()

    text = POINT_INPUT.replace("chi2_usemag    0", "chi2_usemag    %d" % usemag)
    docs = glafic_to_glade(text, obs_text=POINT_OBS, prior_text=POINT_PRIOR)
    cfg, issues = lint_text(combined_text(docs), backend="cpu", with_defaults=True)
    assert not [i for i in issues if i.is_error]
    prob = OptProblem(cfg)
    x = [math.log10(WANT[d.label]) if d.log else WANT[d.label] for d in prob.dims]
    loss = Objective(prob, build_obs(cfg), LossConfig.from_cfg(cfg), backend="cpu",
                     auto_check=False).evaluate_one(np.array(x))
    print("CHI2", usemag, repr(pos + flux + prior_pt + prior_lens), repr(loss),
          repr(td))
"""


def test_translated_loss_is_glafic_chi2():
    env = dict(os.environ)
    env["PYTHONPATH"] = _ROOT + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, "-c", _LIVE_CHI2, _ROOT], env=env,
                          capture_output=True, text=True, timeout=600)
    if "SKIP" in proc.stdout:
        print("    (skipped: glafic bindings unavailable)")
        return
    assert proc.returncode == 0, proc.stderr[-2000:]
    rows = [ln.split() for ln in proc.stdout.splitlines() if ln.startswith("CHI2")]
    assert [r[1] for r in rows] == ["0", "-1", "1"], proc.stdout
    for _tag, usemag, ref, got, td in rows:
        ref, got = float(ref), float(got)
        assert ref > 100.0                              # a real, non-trivial value
        assert math.isclose(got, ref, rel_tol=1e-9), (usemag, ref, got)
        assert float(td) > 0.0                          # the one term GLADE lacks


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
