"""Tests for the legacy glafic interface of the ``glade`` facade.

    python -m pytest core/tests/test_glafic_legacy.py
    python core/tests/test_glafic_legacy.py

``glade.glafic`` must BE the ``glafic`` module (same object, every import
spelling, still lazy), and ``glade.glafic_command`` / ``glade.glafic_run``
must reach the rest of the glafic program. glafic keeps one global model per
process, so everything that touches it runs in a child interpreter; the live
tests self-skip where the glafic extension / executable is not built.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import textwrap

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_GLAFIC_SRC = os.path.join(_ROOT, "glafic2")

# A quad: SIE at z = 0.5, source at z = 2 inside the caustic. A ``#MODEL``
# line in a child script is replaced by this block (``g`` is the module).
_MODEL = """\
g.init(0.3, 0.7, -1.0, 0.7, "t", -5.0, -5.0, 5.0, 5.0, 0.2, 0.2, 5, verb=0)
g.startup_setnum(1, 0, 1)
g.set_lens(1, "sie", 0.5, 300.0, 0.0, 0.0, 0.3, 30.0, 0.0, 0.0)
g.set_point(1, 2.0, 0.1, 0.05)
g.model_init(verb=0)
"""

# the same model as a classic input file (no closing ``quit``)
_INPUT = """\
omega      0.3
lambda     0.7
weos       -1.0
hubble     0.7
prefix     t
xmin       -5.0
ymin       -5.0
xmax       5.0
ymax       5.0
pix_ext    0.2
pix_poi    0.2
maxlev     5

startup    1 0 1
lens       sie      0.5  300.0  0.0  0.0  0.3  30.0  0.0  0.0
point      2.0  0.1  0.05
end_startup

start_command

findimg
"""


def _py(code: str, cwd=None) -> subprocess.CompletedProcess:
    """Run *code* in a fresh interpreter that can ``import glade``."""
    env = dict(os.environ)
    env["PYTHONPATH"] = _ROOT + os.pathsep + env.get("PYTHONPATH", "")
    script = textwrap.dedent(code).replace("#MODEL\n", _MODEL)
    return subprocess.run([sys.executable, "-c", script], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=180)


def _ok(code: str, cwd=None) -> str:
    proc = _py(code, cwd=cwd)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return proc.stdout


_have = {}


def _have_glafic() -> bool:
    if "ext" not in _have:
        _have["ext"] = _py("import glade, glafic").returncode == 0
    if not _have["ext"]:
        print("    (skipped: glafic extension not built)")
    return _have["ext"]


def _have_binary() -> bool:
    if "bin" not in _have:
        from core.verify import find_glafic_bin
        _have["bin"] = bool(find_glafic_bin())
    if not _have["bin"]:
        print("    (skipped: glafic executable not found)")
    return _have["bin"]


# ── glade.glafic: the module itself ──────────────────────────────────────────

def test_alias_is_the_glafic_module_and_lazy():
    if not _have_glafic():
        return
    _ok("""
        import sys
        import glade
        assert "glafic" not in sys.modules, "import glade must stay lazy"
        assert "glafic.glafic" not in sys.modules
        g = glade.glafic
        import glafic
        assert g is glafic
        assert sys.modules["glade.glafic"] is glafic
        assert vars(glade)["glafic"] is glafic          # bound, no 2nd lookup
        assert glafic.__name__ == "glafic"              # untouched by the alias
        assert glafic.__spec__.name == "glafic"
        assert "glafic" in dir(glade)
    """)


def test_alias_every_import_spelling():
    if not _have_glafic():
        return
    for stmt in ("import glade.glafic as g",
                 "from glade import glafic as g",
                 "import glade.glafic; g = glade.glafic",
                 "import importlib; g = importlib.import_module('glade.glafic')",
                 "import glade; g = glade.engine('cpu')",
                 "import glafic; import glade.glafic as g",      # glafic first
                 ):
        proc = _py(f"{stmt}\nimport glafic\nassert g is glafic\n")
        assert proc.returncode == 0, (stmt, proc.stderr[-2000:])
    _ok("""
        from glade.glafic import init, set_lens, point_solve, c2calc_each
        import glafic
        assert init is glafic.init and point_solve is glafic.point_solve
        import glade.glafic.glafic as ext                # the C extension
        import sys
        assert ext is sys.modules["glafic.glafic"]
        ns = {}
        exec("from glade.glafic import *", ns)
        assert ns["set_point"] is glafic.set_point
    """)


def test_alias_exposes_the_whole_python_api():
    if not _have_glafic():
        return
    with open(os.path.join(_GLAFIC_SRC, "python.c"), encoding="utf-8") as fh:
        src = fh.read()
    table = src[src.index("static PyMethodDef methods[]"):]
    names = re.findall(r'\{"(\w+)",', table)
    assert len(names) > 50 and "init" in names and "c2calc_each" in names
    out = _ok(f"""
        import glade, glafic
        missing = [n for n in {names!r}
                   if getattr(glade.glafic, n, None) is not getattr(glafic, n)]
        print("MISSING", missing)
    """)
    assert "MISSING []" in out, out


def test_alias_drives_the_same_model():
    if not _have_glafic():
        return
    with tempfile.TemporaryDirectory(prefix="glade_legacy_") as tmp:
        out = _ok("""
            import glade
            import glafic
            g = glade.glafic
            #MODEL
            # set through one name, read through the other
            assert glafic.getpar_lens(1, 2) == 300.0
            a = g.point_solve(2.0, 0.1, 0.05, verb=0)
            b = glafic.point_solve(2.0, 0.1, 0.05, verb=0)
            assert a == b and len(a) == 4
            print("MU", sum(abs(im[2]) for im in a))
            g.quit()
        """, cwd=tmp)
    mu = float(out.split("MU")[1])
    assert abs(mu - 18.7412) < 1e-3, mu          # the quad's total magnification


def test_alias_without_glafic_fails_cleanly():
    # hide the real module: glade must still import, and say what is wrong
    out = _ok("""
        import sys

        class Hide:
            @staticmethod
            def find_spec(name, path=None, target=None):
                if name == "glafic" or name.startswith("glafic."):
                    raise ModuleNotFoundError(f"No module named {name!r}", name=name)

        sys.meta_path.insert(0, Hide)
        import glade
        assert not hasattr(glade, "glafic")
        try:
            glade.glafic
        except AttributeError as exc:
            assert "bootstrap" in str(exc), exc
        for stmt in ("import glade.glafic", "from glade import glafic",
                     "from glade.glafic import init"):
            try:
                exec(stmt)
            except ImportError as exc:
                assert "bootstrap" in str(exc) and "glade.glafic" in str(exc), exc
            else:
                raise AssertionError(stmt + " did not fail")
        assert "glafic" not in glade.__all__          # star-import stays usable
        assert "glade.glafic" not in sys.modules      # no half-made module left
        cfg, issues = glade.lint_text("omega = 0.3\\n")   # the rest still works
        print("CLEAN")
    """)
    assert "CLEAN" in out


# ── glade.glafic_command: every prompt command, in-process ───────────────────

def test_command_table_matches_glafic_source():
    from core.glafic_cli import _INPUT_MAXCHAR, GLAFIC_COMMANDS
    with open(os.path.join(_GLAFIC_SRC, "commands.c"), encoding="utf-8") as fh:
        src = fh.read()
    body = src[src.index("int do_command"):src.index("int command_srcflag")]
    # top-level keywords sit at the dispatcher's own indentation; the deeper
    # ones are reset_par's parameter names
    top = re.findall(r'^      if\(strcmp\(keyword, "(\w+)"\) == 0\)', body, flags=re.M)
    assert len(top) == len(set(top)) > 70
    assert set(top) == set(GLAFIC_COMMANDS), (
        sorted(set(top) ^ set(GLAFIC_COMMANDS)))
    with open(os.path.join(_GLAFIC_SRC, "glafic.h"), encoding="utf-8") as fh:
        m = re.search(r"#define\s+INPUT_MAXCHAR\s+(\d+)", fh.read())
    assert m and int(m.group(1)) == _INPUT_MAXCHAR


def test_command_rejects_bad_lines_before_touching_glafic():
    if not _have_glafic():
        return
    with tempfile.TemporaryDirectory(prefix="glade_legacy_") as tmp:
        out = _ok("""
            import os
            import glade
            g = glade.glafic

            def fails(exc_type, *a):
                try:
                    glade.glafic_command(*a)
                except exc_type as exc:
                    return str(exc)
                raise AssertionError(f"{a} did not raise {exc_type.__name__}")

            # never initialised: glafic would print numbers for an empty cosmology
            assert "not initialised" in fails(RuntimeError, "critdens 0.5 2.0")
            #MODEL
            assert "findimg" in fails(ValueError, "findmig")       # typo -> hint
            assert "249" in fails(ValueError, "mock1 " + "1 " * 200)
            # a bad line anywhere in a block stops the whole block
            fails(ValueError, "findimg\\nnosuchcommand\\n")
            assert not os.path.exists("t_point.dat")
            glade.glafic_command("  \\n# only a comment\\n")       # nothing to run
            print("REJECTED")
        """, cwd=tmp)
    assert "REJECTED" in out


def test_command_runs_on_the_python_side_model():
    if not _have_glafic():
        return
    with tempfile.TemporaryDirectory(prefix="glade_legacy_") as tmp:
        out = _ok("""
            import os
            import numpy as np
            import glade
            g = glade.glafic
            #MODEL
            glade.glafic_command("findimg")
            rows = np.loadtxt("t_point.dat")
            imgs = np.array(g.point_solve(2.0, 0.1, 0.05, verb=0))
            assert int(rows[0, 0]) == len(imgs) == 4
            assert np.allclose(rows[1:, :3], imgs[:, :3], atol=6e-5)   # %.4f file

            # commands with no Python function upstream
            glade.glafic_command("writetd_point")
            glade.glafic_command("mock1", 5, np.float64(2.0), -1, 1, -1, 1)
            glade.glafic_command('''
                # a block, as after start_command in an input file
                kapparad 2.0 0.0 0.0 0.1 5.0 10
                writecrit 2.0
            ''')
            for f in ("t_td_point.fits", "t_mock.dat", "t_kaprad.dat", "t_crit.dat"):
                assert os.path.getsize(f) > 0, f

            # a change made at the prompt is the Python module's model too
            glade.glafic_command("reset_lens", 1, 2, 350.0)
            assert g.getpar_lens(1, 2) == 350.0
            g.model_init(verb=0)
            assert len(g.point_solve(2.0, 0.1, 0.05, verb=0)) == 4
            glade.glafic_command("quit")
            print("RAN")
        """, cwd=tmp)
    assert "RAN" in out
    # what glafic printf()s (the mock1 table) stays in order with Python's
    # own output even though this stdout is a pipe
    assert 0 <= out.find("Nevent") < out.find("RAN"), out


# ── glade.glafic_run: the executable on a classic input file ─────────────────

def test_run_input_file_matches_in_process():
    if not (_have_glafic() and _have_binary()):
        return
    with tempfile.TemporaryDirectory(prefix="glade_legacy_") as tmp:
        for sub in ("bin", "lib"):
            os.mkdir(os.path.join(tmp, sub))
            with open(os.path.join(tmp, sub, "m.input"), "w") as fh:
                fh.write(_INPUT + "\nquit\n")
        out = _ok("""
            import os
            import glade
            exe = glade.glafic_bin()
            assert exe and os.access(exe, os.X_OK)
            proc = glade.glafic_run("m.input", cwd="bin", capture=True)
            assert proc.returncode == 0, proc.stderr[-500:]
            assert "n_img = 4" in proc.stderr + proc.stdout

            os.chdir("lib")                       # the same file, in-process
            glade.glafic.init_file("m.input")
            glade.glafic_command("findimg")
            a = open("../bin/t_point.dat").read()
            b = open("t_point.dat").read()
            assert a == b and a.split()[0] == "4", (a, b)
            print("SAME")
        """, cwd=tmp)
    assert "SAME" in out


def test_run_handles_missing_quit_example_and_errors():
    if not _have_binary():
        return
    import glade
    with tempfile.TemporaryDirectory(prefix="glade_legacy_") as tmp:
        with open(os.path.join(tmp, "noquit.input"), "w") as fh:
            fh.write(_INPUT)                      # glafic would wait at its prompt
        proc = glade.glafic_run("noquit.input", cwd=tmp, capture=True, timeout=120)
        assert proc.returncode == 0
        assert os.path.getsize(os.path.join(tmp, "t_point.dat")) > 0
        assert len(proc.stderr) < 100_000         # no runaway prompt loop

        example = glade.glafic_run("-d", capture=True)        # glafic -d
        assert example.returncode == 0 and "start_command" in example.stdout

        try:
            glade.glafic_run("nope.input", cwd=tmp)
        except FileNotFoundError as exc:
            assert "nope.input" in str(exc)
        else:
            raise AssertionError("missing input file did not raise")

        with open(os.path.join(tmp, "bad.input"), "w") as fh:
            fh.write(_INPUT.replace("sie ", "nosuchmodel ") + "\nquit\n")
        bad = glade.glafic_run("bad.input", cwd=tmp, capture=True, timeout=120)
        assert bad.returncode != 0                # glafic's own error, reported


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
