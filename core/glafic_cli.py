"""glafic's command interface, from Python.

The glafic *program* understands 81 commands, typed at its ``glafic>`` prompt
or listed after ``start_command`` in an input file. glafic's Python module
wraps about half of them; the rest (mock catalogues, glafic's own MCMC, the
chi2 scans, time-delay surfaces, ...) have no Python function upstream. This
module reaches all of them without touching the glafic sources:

``glafic_command("writetd_point")``
    one command, run *in this process* on the model the ``glafic`` module
    currently holds. Build a model with ``glafic.set_lens(...)`` or
    ``glafic.init_file(...)`` and every command of the program applies to it.

``glafic_run("model.input")``
    a classic input file, run by the bundled ``glafic`` executable exactly as
    ``glafic model.input`` in a shell.

Both are re-exported by the ``glade`` facade, next to ``glade.glafic`` (the
legacy Python module itself) and ``glade.glafic_bin()``.
"""
from __future__ import annotations

import numbers
import os
import subprocess
import sys

# Every keyword ``do_command()`` in glafic2/commands.c dispatches on (glafic
# 2.1.14). glafic ignores an unknown command without a word, so the table is
# what turns a typo into an error; core/tests/test_glafic_legacy.py checks it
# against the C source, which is where a glafic upgrade shows up.
GLAFIC_COMMANDS = frozenset((
    # lens properties
    "calcimage", "calcein", "calcein2", "calcmr", "writelens", "kapparad",
    "kappacum", "lenscenter",
    # extended sources
    "writeimage", "writeimage_ori", "calcextend", "calcextend_ori",
    "writetd_extend", "writepsf", "readpsf",
    # point sources
    "findimg", "findsrcimg", "writecrit", "writemesh", "writetd_point",
    "writelens_splane", "point_flux",
    # composite sources
    "writeimageall", "writeimageall_ori",
    # mocks
    "mock1", "mock2", "mock3", "mockline", "mockext1", "mockext2", "mockext3",
    # observations and priors
    "readobs_extend", "readnoise_extend", "writenoise", "addnoise",
    "readobs_point", "parprior", "mapprior",
    # optimization
    "optpoint", "optextend", "optimize", "c2calc", "varyone", "varytwo",
    "varyzs_extend", "varyzs_point", "varycosmo", "randomize", "opt_explore",
    # MCMC
    "mcmc_sigma", "mcmc", "mcmc_kaprad", "mcmc_kapcum", "mcmc_ein",
    "mcmc_ein2", "mcmc_calcim", "mcmc_findimg",
    # changing the model
    "reset_par", "reset_lens", "reset_extend", "reset_point", "reset_psf",
    "resetopt_lens", "resetopt_extend", "resetopt_point", "resetopt_psf",
    "mv_lens", "mv_extend", "mv_point", "reset_obs_point",
    # utilities
    "printmodel", "printopt", "printlensplane", "arcsec2mpc", "mpc2arcsec",
    "critdens", "dismod", "xy2coord", "coord2xy", "debug", "quit",
))

# INPUT_MAXCHAR in glafic2/glafic.h: do_command() sscanf()s the line into
# buffers of this size, so a longer line would overflow them.
_INPUT_MAXCHAR = 250

_lib = None


def _bind():
    """The already-loaded glafic extension, with ``do_command`` typed.

    The Python extension is linked from the same objects as the program, so
    the dispatcher is in it; opening the file again hands back the library the
    ``glafic`` module is using, model state and all.
    """
    global _lib
    if _lib is None:
        import ctypes
        import importlib

        ext = importlib.import_module("glafic.glafic")     # the C extension
        # PyDLL keeps the GIL during the call, like glafic's own functions
        lib = ctypes.PyDLL(ext.__file__)
        try:
            lib.do_command.argtypes = [ctypes.c_char_p]
        except AttributeError:
            raise RuntimeError(
                f"{ext.__file__} does not export do_command; rebuild glafic "
                f"with `bash update.sh`") from None
        lib.do_command.restype = ctypes.c_int
        lib.fflush.argtypes = [ctypes.c_void_p]            # libc's, via the extension
        lib.fflush.restype = ctypes.c_int
        _lib = lib
    return _lib


def _word(value) -> str:
    """One command-line word for *value*, as it would be typed at the prompt."""
    if isinstance(value, str):
        return value
    if isinstance(value, numbers.Integral):     # an int stays an int: glafic
        return str(int(value))                  # reads counts and ids with %d
    if isinstance(value, numbers.Real):
        return repr(float(value))
    return os.fspath(value) if isinstance(value, os.PathLike) else str(value)


def glafic_command(command, *args) -> None:
    """Run a glafic command in this process, as typed at the ``glafic>`` prompt.

    ``glafic_command("mock1 1000 2.0 -5 5 -5 5")`` and
    ``glafic_command("mock1", 1000, 2.0, -5, 5, -5, 5)`` are the same call;
    the arguments are those of the glafic manual. A multi-line string runs
    line by line (blank and ``#`` lines skipped), stopping at ``quit``.

    The command acts on the model held by the ``glafic`` module, so one has to
    be set up first (``glafic.init`` + ``set_lens`` ... + ``model_init``, or
    ``glafic.init_file``) and changes made here (``reset_lens``, ``mv_lens``,
    ...) are seen by the Python functions afterwards. Results appear where
    the program puts them: printed to the terminal and written to
    ``<prefix>_*.dat`` / ``.fits`` in the working directory. ``quit`` maps to
    ``glafic.quit()``.

    Raises ``ValueError`` for a command glafic does not have (glafic itself
    would skip it silently) and for a line glafic's buffers cannot hold, and
    ``RuntimeError`` when glafic was never initialised in this process (it
    would answer with numbers for an empty cosmology, or crash). Nothing runs
    unless every line passes. As with the ``glafic`` module, an error *inside*
    glafic (a bad index, a missing file) ends the whole Python process.
    """
    import ctypes
    import difflib

    import glafic

    text = " ".join([_word(command), *(_word(a) for a in args)])
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        keyword = line.split()[0]
        if keyword not in GLAFIC_COMMANDS:
            near = difflib.get_close_matches(keyword, GLAFIC_COMMANDS, n=3)
            hint = f" (did you mean {', '.join(near)}?)" if near else ""
            raise ValueError(f"glafic has no command {keyword[:40]!r}{hint}")
        data = os.fsencode(line)
        if len(data) >= _INPUT_MAXCHAR:
            raise ValueError(
                f"glafic command lines are limited to {_INPUT_MAXCHAR - 1} "
                f"bytes; this one has {len(data)}: {line[:60]}...")
        lines.append((keyword, data))
        if keyword == "quit":
            break

    # the extended-source grid gets its size when the primary parameters are
    # set (init / init_file); still empty = glafic was never set up here
    if any(k != "quit" for k, _ in lines) and glafic.get_nxy_ext() == (0, 0):
        raise RuntimeError(
            "glafic is not initialised: call glafic.init(...) or "
            "glafic.init_file(...) before running a command")

    if not lines:
        return
    lib = _bind()
    # glafic printf()s part of its answers. C's stdout is block-buffered once
    # redirected, so without the two flushes a log would show them after
    # everything Python printed, at exit.
    if sys.stdout is not None:
        sys.stdout.flush()
    try:
        for keyword, data in lines:
            if keyword == "quit":
                glafic.quit()
                return
            lib.do_command(ctypes.create_string_buffer(data, _INPUT_MAXCHAR))
    finally:
        lib.fflush(None)


def glafic_run(input_file, *, cwd=None, interactive: bool = False,
               capture: bool = False, timeout=None) -> subprocess.CompletedProcess:
    """Run a classic glafic input file with the bundled ``glafic`` executable.

    ``glafic_run("model.input")`` is ``glafic model.input`` in a shell and
    ``glafic_run("model.input", cwd="models")`` is ``cd models && glafic
    model.input``: the file names inside the input file and the output prefix
    are relative to that directory. ``glafic_run("-d", capture=True).stdout``
    is the example input file glafic prints.

    An input file with no closing ``quit`` drops into the ``glafic>`` prompt;
    here it just ends, unless ``interactive=True`` hands the prompt to the
    terminal. ``capture=True`` collects stdout/stderr on the returned
    ``CompletedProcess`` instead of printing them; check its ``returncode``
    (glafic exits 1 on an error). ``timeout`` is in seconds
    (``subprocess.TimeoutExpired``).
    """
    # The prompt is answered with "quit" rather than closed: on end-of-file
    # glafic's prompt loop re-runs its stale buffer forever (51 MB of
    # "glafic>" in 3 s, measured), so /dev/null would hang the call.
    from .verify import find_glafic_bin

    exe = find_glafic_bin()
    if not exe:
        raise FileNotFoundError(
            "glafic executable not found (looked in glafic2/ and on PATH); "
            "build it with the bootstrap script or `bash update.sh`")
    arg = os.fspath(input_file)
    if arg != "-d" and not os.path.isfile(os.path.join(cwd or os.curdir, arg)):
        raise FileNotFoundError(
            f"glafic input file not found: {os.path.join(cwd or os.curdir, arg)}")
    return subprocess.run(
        [exe, arg], cwd=cwd, text=True, capture_output=capture, timeout=timeout,
        input=None if interactive else "quit\n")
