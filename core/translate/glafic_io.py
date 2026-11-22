"""Read and write glafic input / observation files.

Canonical glafic2 grammar (from ``glafic2/init.c``):

    omega <v> / lambda <v> / weos <v> / hubble <v> / prefix <s>
    xmin <v> ... maxlev <v>
    startup <nlens> <next> <npoint>
    lens  <type> <z> <p1> ... <p7>      # exactly 8 numbers after the type
    point <zs> <xs> <ys>
    start_command ... quit

We also tolerate the older ``lens <type> <id> <z> <p1..p7>`` variant (9 numbers
after the type) by dropping the leading id. Optimization flags are read from an
optional ``start_setopt ... end_setopt`` block (one row of 0/1 flags per
``lens`` / ``extend`` / ``point`` / ``psf`` line, in the order those lines
appear in the startup block -- glafic's ``order_opt``).

A glafic fit is spread over up to three files, and all three are read here:

* the input file (:func:`parse_glafic_input`): primary and secondary
  parameters, the model, the flags and the command block, from which the
  names of the other two are taken (``readobs_point`` / ``parprior``);
* the point-source observation file (:func:`parse_glafic_point_obs`):
  ``id nimg zs [zserr]`` then ``nimg`` rows
  ``x y flux sigma_pos sigma_flux td sigma_td parity`` (arcsec, days);
* the prior file (:func:`parse_glafic_prior`): ``range`` / ``gauss`` /
  ``match`` / ``relrange`` rows.

``start_obs ... end_obs`` is GLADE's own round-trip wrapper around the same
observation rows (glafic itself does not read it).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

NPAR = 7  # p1..p7

PRIMARY_FLOAT_KEYS = (
    "omega", "lambda", "weos", "hubble",
    "xmin", "ymin", "xmax", "ymax", "pix_ext", "pix_poi",
)
PRIMARY_INT_KEYS = ("maxlev",)

# Secondary parameters, spelled as in an input file: init_para2_body() in
# glafic2/init.c (core/tests/test_translate.py checks the three tuples against
# that source, which is where a glafic upgrade shows up).
SECONDARY_INT_KEYS = (
    "ovary", "lvary", "wvary", "hvary", "ran_seed", "flag_hodensity",
    "gnfw_usetab", "ein_usetab", "nfw_users", "nmax_poi_ite", "ang_step",
    "outformat_exp", "flatfix", "flag_outpot", "nmax_amoeba",
    "nmax_amoeba_point", "chi2_splane", "chi2_checknimg", "chi2_usemag",
    "chi2_restart", "chi2_restart_max", "obs_ncomb", "skyfix", "seeing_sub",
    "flag_extref", "num_pixint", "flag_srcsbin", "flag_extnorm", "nmax_srcs",
    "nmax_fft", "addwcs", "flag_mcmcall", "flag_pow_tm15",
)
SECONDARY_FLOAT_KEYS = (
    "hodensity", "max_poi_tol", "poi_imag_max", "poi_imag_min", "imag_ceil",
    "smallcore", "amoeba_tol1", "amoeba_tol2", "amoeba_dp_mass",
    "amoeba_dp_xy", "amoeba_dp_e", "amoeba_dp_ang", "amoeba_dp_r",
    "amoeba_dp_n", "amoeba_dp_z", "amoeba_dp_cos", "amoeba_delmin",
    "amoeba_delmax", "amoeba_dp_psfw", "amoeba_dp_psfe", "amoeba_dp_psfpa",
    "amoeba_dp_psfb", "amoeba_dp_psff", "chi2pen_range", "chi2pen_nimg",
    "chi2pen_parity", "obs_gain", "obs_readnoise", "noise_clip",
    "skyfix_value", "psfconv_size", "bicub_a", "source_calcr0",
    "source_refr0", "srcsbinsize", "wcs_ra0", "wcs_dec0", "dr_lens_center",
    "tol_pow_tm15",
)
SECONDARY_STR_KEYS = ("galfile", "srcfile")


@dataclass
class GlaficLens:
    type: str
    z: float
    params: list[float]              # length 7 (p1..p7)
    opt: Optional[list[int]] = None  # length 8 flags (z + p1..p7), 1 = optimize


@dataclass
class GlaficExtend:
    """An extended-source component (glafic set_extend)."""
    type: str                        # glafic name: 'sersic' | 'gauss' | ...
    z: float
    params: list[float]              # length 7 (norm, x, y, e, pa, r0, n)
    opt: Optional[list[int]] = None  # length 8 flags (z + p1..p7)


@dataclass
class GlaficPoint:
    """One ``point`` line: a point source and its 3 flags (zs, xs, ys)."""
    zs: float
    x: float
    y: float
    opt: Optional[list[int]] = None


@dataclass
class GlaficObs:
    zs: Optional[float]
    # each image: (x_arcsec, y_arcsec, flux, sigma_pos_arcsec, sigma_flux, parity)
    # -- "flux" is whatever the file holds: a flux in arbitrary units, a
    # magnitude or a magnification, depending on glafic's chi2_usemag.
    images: list[tuple] = field(default_factory=list)
    # (time_delay_days, sigma_td) per image, aligned with ``images``; empty
    # when the source format carries none.
    td: list[tuple] = field(default_factory=list)
    source_id: int = 1               # the `point` this block belongs to
    zs_err: float = 0.0


@dataclass
class GlaficPrior:
    """One row of a ``parprior`` file.

    ``kind``: ``range`` (hard ``a <= p <= b``), ``gauss`` (mean ``a``, sigma
    ``b``; ``b < 0`` = on log10), ``match`` (``p = a * ref``, sigma ``b``:
    ``0`` = exact tie, ``< 0`` = on log10), ``relrange``
    (``a * ref <= p <= b * ref``). ``target`` is ``lens`` / ``extend`` /
    ``point`` / ``psf`` / ``omega`` / ``lambda`` / ``weos`` / ``hubble``, or
    ``extlens`` / ``poilens`` for a tie to a lens parameter. ``i`` / ``j`` are
    glafic's 1-based object and parameter numbers (parameter 1 = the
    redshift); ``ii`` / ``jj`` the referenced ones.
    """
    kind: str
    target: str
    i: int = 0
    j: int = 0
    a: float = 0.0
    b: float = 0.0
    ii: int = 0
    jj: int = 0


@dataclass
class GlaficModel:
    primary: dict = field(default_factory=dict)   # keys use 'lambda' (glafic spelling)
    prefix: str = "out"
    lenses: list[GlaficLens] = field(default_factory=list)
    # the FIRST point source (kept for the single-source callers); every
    # `point` line is in ``points``
    source_z: Optional[float] = None
    source_x: Optional[float] = None
    source_y: Optional[float] = None
    point_opt: Optional[list[int]] = None          # 3 flags (zs, xs, ys)
    points: list[GlaficPoint] = field(default_factory=list)
    obs: Optional[GlaficObs] = None
    # the readobs_point file, by source id (filled by the converter)
    obs_all: dict = field(default_factory=dict)
    priors: list = field(default_factory=list)     # GlaficPrior rows (parprior file)
    psf: Optional[list[float]] = None              # the `psf` line (9 numbers)
    # startup order of the model lines, ('lens' | 'extend' | 'point' | 'psf',
    # index) -- the order start_setopt rows are read in
    order: list = field(default_factory=list)
    commands: list = field(default_factory=list)   # start_command lines, tokenised
    map_prior_file: Optional[str] = None           # mapprior file
    psf_file: Optional[str] = None                 # readpsf FITS
    # extended-source additions (populated by the python-script parser)
    extends: list[GlaficExtend] = field(default_factory=list)
    secondary: dict = field(default_factory=dict)  # set_secondary key -> value
    extended_file: Optional[str] = None            # readobs_extend FITS
    mask_file: Optional[str] = None                # readobs_extend mask
    noise_file: Optional[str] = None               # readnoise_extend FITS
    constraint_file: Optional[str] = None          # readobs_point file
    prior_file: Optional[str] = None               # parprior file
    # --- amoeba (glafic `optimize`) emission, used by glade -> glafic export ---
    optimize: bool = False                         # emit `optimize` in start_command
    hvary: int = 0                                 # 1 => optimise the Hubble constant
    # parprior `range` rows: (kind, id, param_no, lo, hi); param_no 1 = z/zs.
    ranges: list = field(default_factory=list)
    # parprior `match` rows: (kind, i, j, ii, jj) ties param (i,j) = 1.0*(ii,jj),
    # used to reproduce a shared user-variable's single search dimension.
    matches: list = field(default_factory=list)
    hubble_range: Optional[tuple] = None           # (lo, hi) when hvary
    # basenames the rendered start_command references (None = omit the line)
    point_constraint_file: Optional[str] = None    # -> readobs_point <file>
    prior_file_name: Optional[str] = None          # -> parprior <file>


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #

def _tokens(line: str) -> list[str]:
    return line.split()


def _note_command(model: GlaficModel, tok: list[str]) -> None:
    """Record the files a command-block line loads (the names glafic reads
    with ``sscanf("%s %s")``: one word, relative to its working directory)."""
    key = tok[0]
    if len(tok) < 2:
        return
    if key == "readobs_point":
        model.constraint_file = tok[1]
    elif key == "parprior":
        model.prior_file = tok[1]
    elif key == "mapprior":
        model.map_prior_file = tok[1]
    elif key == "readobs_extend":
        model.extended_file = tok[1]
        if len(tok) >= 3:
            model.mask_file = tok[2]
    elif key == "readnoise_extend":
        model.noise_file = tok[1]
    elif key == "readpsf":
        model.psf_file = tok[1]


def parse_glafic_input(text: str) -> GlaficModel:
    """Parse a glafic input file (see the module docstring for the grammar).

    Lenient where glafic is strict: bare ``lens`` / ``point`` lines without a
    ``startup`` block (the model block of an ``_optresult.dat``) are accepted.
    The command block is not executed, only recorded (``model.commands``) and
    scanned for the files it loads; it ends at ``quit``.
    """
    model = GlaficModel()
    lines = text.splitlines()
    i = 0
    n = len(lines)
    in_command = False
    while i < n:
        raw = lines[i]
        line = raw.split("#")[0].strip()
        i += 1
        if not line:
            continue
        tok = _tokens(line)
        key = tok[0]

        if in_command:
            if key == "quit":
                break
            model.commands.append(tok)
            _note_command(model, tok)
            continue

        if key in PRIMARY_FLOAT_KEYS and len(tok) >= 2:
            model.primary[key] = float(tok[1])
        elif key in PRIMARY_INT_KEYS and len(tok) >= 2:
            model.primary[key] = int(float(tok[1]))
        elif key == "prefix" and len(tok) >= 2:
            model.prefix = tok[1]
        elif key in SECONDARY_INT_KEYS and len(tok) >= 2:
            model.secondary[key] = int(float(tok[1]))
        elif key in SECONDARY_FLOAT_KEYS and len(tok) >= 2:
            model.secondary[key] = float(tok[1])
        elif key in SECONDARY_STR_KEYS and len(tok) >= 2:
            model.secondary[key] = tok[1]
        elif key == "startup":
            pass  # counts recomputed from the actual lines
        elif key == "lens":
            model.order.append(("lens", len(model.lenses)))
            model.lenses.append(_parse_lens(tok))
        elif key == "extend" and len(tok) >= 3:
            model.order.append(("extend", len(model.extends)))
            nums = [float(t) for t in tok[2:]]
            model.extends.append(GlaficExtend(
                type=tok[1], z=nums[0] if nums else 0.0,
                params=(nums[1:] + [0.0] * NPAR)[:NPAR]))
        elif key == "point" and len(tok) >= 4:
            model.order.append(("point", len(model.points)))
            model.points.append(GlaficPoint(float(tok[1]), float(tok[2]),
                                            float(tok[3])))
        elif key == "psf" and len(tok) >= 2:
            model.order.append(("psf", 0))
            model.psf = [float(t) for t in tok[1:]]
        elif key == "start_setopt":
            i = _parse_setopt(lines, i, model)
        elif key in ("start_obs", "startobs"):
            i = _parse_obs(lines, i, model)
        elif key == "start_command":
            in_command = True
        # any other keyword is ignored
    _sync_first_point(model)
    return model


def _sync_first_point(model: GlaficModel) -> None:
    """Mirror ``points[0]`` into the single-source attributes."""
    if model.points:
        p = model.points[0]
        model.source_z, model.source_x, model.source_y = p.zs, p.x, p.y
        model.point_opt = p.opt


def _parse_lens(tok: list[str]) -> GlaficLens:
    ltype = tok[1]
    nums = [float(t) for t in tok[2:]]
    # canonical: z + 7 params = 8 numbers. older variant: id + z + 7 = 9.
    if len(nums) == NPAR + 2:
        nums = nums[1:]  # drop leading id
    z = nums[0] if nums else 0.0
    params = (nums[1:] + [0.0] * NPAR)[:NPAR]
    return GlaficLens(type=ltype, z=z, params=params)


def _parse_setopt(lines: list[str], i: int, model: GlaficModel) -> int:
    """Read flag rows until end_setopt and hand them out in startup order
    (one row per ``lens`` / ``extend`` / ``point`` / ``psf`` line, as glafic's
    ``setopt()`` does with ``order_opt``)."""
    rows: list[list[int]] = []
    n = len(lines)
    while i < n:
        line = lines[i].split("#")[0].strip()
        i += 1
        if not line:
            continue
        if line.startswith("end_setopt"):
            break
        # rows may contain '[lower,upper]' placeholders (glade-authored) or ints
        flags = [0 if t.startswith("[") else int(float(t))
                 for t in line.replace(",", " ").split()
                 if t not in ("", "]")]
        rows.append(flags)
    for row, (kind, k) in zip(rows, model.order):
        if kind == "lens":
            model.lenses[k].opt = (row + [0] * (NPAR + 1))[: NPAR + 1]
        elif kind == "extend":
            model.extends[k].opt = (row + [0] * (NPAR + 1))[: NPAR + 1]
        elif kind == "point":
            model.points[k].opt = (row + [0, 0, 0])[:3]
        # a psf row carries the 9 PSF flags; GLADE has no PSF parameters
    return i


def _obs_row(vals: list[float]) -> tuple:
    """``(image 6-tuple, (td, sigma_td))`` from one observation row
    ``x y flux [sigma_pos] [sigma_flux] [td] [sigma_td] [parity]``."""
    v = vals + [0.0] * (8 - len(vals))
    # with 6 or 7 columns the last one is the parity flag (the pre-V0.8.3
    # reader took the last column, whatever the count)
    parity = vals[-1] if 5 < len(vals) < 8 else v[7]
    td = (v[5], v[6]) if len(vals) >= 8 else (0.0, 0.0)
    return (v[0], v[1], v[2], v[3], v[4], parity), td


def _parse_obs(lines: list[str], i: int, model: GlaficModel) -> int:
    n = len(lines)
    header = None
    images: list[tuple] = []
    tds: list[tuple] = []
    while i < n:
        line = lines[i].split("#")[0].strip()
        i += 1
        if not line:
            continue
        if line.startswith("end_obs"):
            break
        vals = [float(t) for t in line.split()]
        if header is None:
            # header: <point_id> <n_images> <z_source> <zs_err>
            header = vals
            continue
        img, td = _obs_row(vals)
        images.append(img)
        tds.append(td)
    zs = header[2] if header and len(header) > 2 else (model.source_z or 0.0)
    model.obs = GlaficObs(zs=zs, images=images, td=tds)
    return i


def parse_glafic_point_obs(text: str) -> dict:
    """Parse a ``readobs_point`` file into ``{source_id: GlaficObs}``.

    Each source is a header ``id nimg [zs [zserr]]`` followed by ``nimg`` rows
    ``x y flux sigma_pos sigma_flux td sigma_td parity`` (arcsec; time delays
    in days). A sigma of 0 means glafic does not use that quantity; ``zs`` is
    None when the header leaves it out (glafic then keeps the model's).
    Blank lines and ``#`` comments are skipped, also between the rows (glafic
    itself wants the rows consecutive).
    """
    out: dict = {}
    rows = [ln.split("#")[0].split() for ln in text.splitlines()]
    rows = [r for r in rows if r]
    k = 0
    while k < len(rows):
        head = rows[k]
        k += 1
        try:
            sid, nimg = int(head[0]), int(head[1])
        except (ValueError, IndexError):
            raise ValueError(
                f"not a glafic point-observation file: expected a header "
                f"'id nimg zs', got {' '.join(head)!r}") from None
        zs = float(head[2]) if len(head) > 2 else None
        if zs is not None and zs < 0.0:
            zs = None
        obs = GlaficObs(zs=zs, source_id=sid,
                        zs_err=float(head[3]) if len(head) > 3 else 0.0)
        if len(rows) - k < nimg:
            raise ValueError(
                f"glafic point-observation file: source {sid} announces "
                f"{nimg} image(s) but only {len(rows) - k} row(s) follow")
        for r in rows[k:k + nimg]:
            img, td = _obs_row([float(t) for t in r[:8]])
            obs.images.append(img)
            obs.td.append(td)
        k += nimg
        out[sid] = obs
    return out


_PRIOR_COSMO = ("omega", "lambda", "weos", "hubble")


def parse_glafic_prior(text: str) -> list:
    """Parse a ``parprior`` file into :class:`GlaficPrior` rows, in file order
    (glafic keeps the last row given for a parameter). Malformed and unknown
    rows are skipped, as an input that glafic itself would refuse is not this
    reader's to diagnose."""
    out: list = []
    for raw in text.splitlines():
        tok = raw.split("#")[0].split()
        if len(tok) < 2:
            continue
        kind, target = tok[0], tok[1]
        try:
            if kind in ("range", "gauss"):
                if target in ("lens", "extend", "point") and len(tok) >= 6:
                    out.append(GlaficPrior(kind, target, int(tok[2]), int(tok[3]),
                                           float(tok[4]), float(tok[5])))
                elif target == "psf" and len(tok) >= 5:
                    out.append(GlaficPrior(kind, target, 0, int(tok[2]),
                                           float(tok[3]), float(tok[4])))
                elif target in _PRIOR_COSMO and len(tok) >= 4:
                    out.append(GlaficPrior(kind, target, 0, 0,
                                           float(tok[2]), float(tok[3])))
            elif kind in ("match", "relrange"):
                if target == "psf" and len(tok) >= 6:
                    out.append(GlaficPrior(kind, target, 0, int(tok[2]),
                                           float(tok[4]), float(tok[5]),
                                           0, int(tok[3])))
                elif (target in ("lens", "extend", "point", "extlens", "poilens")
                      and len(tok) >= 8):
                    out.append(GlaficPrior(kind, target, int(tok[2]), int(tok[3]),
                                           float(tok[6]), float(tok[7]),
                                           int(tok[4]), int(tok[5])))
            elif kind == "obsext" and len(tok) >= 4:
                out.append(GlaficPrior(kind, "extend", int(tok[1]), 0,
                                       float(tok[2]), float(tok[3])))
        except ValueError:
            continue
    return out


# --------------------------------------------------------------------------- #
# python-driver-script parsing (import a `import glafic; glafic.*(...)` script)
# --------------------------------------------------------------------------- #

def looks_like_python(text: str) -> bool:
    """Heuristic: is this a python glafic driver script rather than an input
    file? An ``import`` of glafic, or a call ``glafic.<function>(`` (which is
    also what a script using ``glade.glafic`` contains); the word "glafic."
    in a comment does not count."""
    import re
    return (re.search(r"(?m)^\s*(import\s+glafic|from\s+glafic\b|"
                      r"from\s+glade\s+import\s+.*\bglafic\b)", text) is not None
            or re.search(r"\bglafic\.\w+\s*\(", text) is not None)


def _const_eval(node, variables: dict):
    """Evaluate a literal / simple expression node from a glafic call argument."""
    import ast
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _const_eval(node.operand, variables)
        if isinstance(v, (int, float)):
            return -v if isinstance(node.op, ast.USub) else +v
    if isinstance(node, ast.Name):
        return variables.get(node.id)
    return None


def parse_glafic_python(text: str) -> GlaficModel:
    """Parse a python glafic driver script (the colleague's workflow) via AST.

    Recognises init / set_secondary / startup_setnum / set_lens / set_extend /
    set_point / setopt_* / readobs_extend / readnoise_extend / readobs_point /
    parprior. Module-level string/number assignments are resolved so file-path
    variables (``extended_file = '...'``) flow into the call arguments.
    """
    import ast

    model = GlaficModel()
    variables: dict = {}
    lens_opt: dict[int, list[int]] = {}
    ext_opt: dict[int, list[int]] = {}
    points: dict[int, GlaficPoint] = {}
    point_opt: dict[int, list[int]] = {}

    tree = ast.parse(text)

    # 1) collect simple module-level assignments (Name = literal)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            val = _const_eval(node.value, variables)
            if val is not None:
                variables[node.targets[0].id] = val

    # 2) walk every glafic.<fn>(...) call
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        fn = call.func
        if not isinstance(fn, ast.Attribute):
            continue
        owner = fn.value                      # glafic.<fn>  or  glade.glafic.<fn>
        if not ((isinstance(owner, ast.Name) and owner.id == "glafic")
                or (isinstance(owner, ast.Attribute) and owner.attr == "glafic")):
            continue
        name = fn.attr
        args = [_const_eval(a, variables) for a in call.args]

        if name in ("init", "set_primary") and len(args) >= 12:
            keys = ["omega", "lambda", "weos", "hubble", "prefix",
                    "xmin", "ymin", "xmax", "ymax", "pix_ext", "pix_poi", "maxlev"]
            for k, v in zip(keys, args[:12]):
                if k == "prefix":
                    model.prefix = str(v)
                elif k == "maxlev":
                    model.primary[k] = int(v)
                else:
                    model.primary[k] = float(v)
        elif name == "set_secondary" and args and isinstance(args[0], str):
            parts = args[0].split()
            if len(parts) >= 2:
                try:
                    model.secondary[parts[0]] = float(parts[1])
                except ValueError:
                    model.secondary[parts[0]] = parts[1]
        elif name == "set_lens" and len(args) >= 3:
            nums = [float(a) for a in args[2:]]
            z = nums[0] if nums else 0.0
            params = (nums[1:] + [0.0] * NPAR)[:NPAR]
            model.lenses.append(GlaficLens(type=str(args[1]), z=z, params=params))
        elif name == "set_extend" and len(args) >= 3:
            nums = [float(a) for a in args[2:]]
            z = nums[0] if nums else 0.0
            params = (nums[1:] + [0.0] * NPAR)[:NPAR]
            model.extends.append(GlaficExtend(type=str(args[1]), z=z, params=params))
        elif name == "set_point" and len(args) >= 4:
            points[int(args[0])] = GlaficPoint(float(args[1]), float(args[2]),
                                               float(args[3]))
        elif name == "setopt_lens" and len(args) >= 2:
            lens_opt[int(args[0])] = [int(a) for a in args[1:]]
        elif name == "setopt_extend" and len(args) >= 2:
            ext_opt[int(args[0])] = [int(a) for a in args[1:]]
        elif name == "setopt_point" and len(args) >= 2:
            point_opt[int(args[0])] = ([int(a) for a in args[1:]] + [0, 0, 0])[:3]
        elif name == "mapprior" and args:
            model.map_prior_file = str(args[0])
        elif name == "readpsf" and args:
            model.psf_file = str(args[0])
        elif name == "readobs_extend" and args:
            model.extended_file = str(args[0])
            if len(args) >= 2 and isinstance(args[1], str):
                model.mask_file = str(args[1])
        elif name == "readnoise_extend" and args:
            model.noise_file = str(args[0])
        elif name == "readobs_point" and args:
            model.constraint_file = str(args[0])
        elif name == "parprior" and args:
            model.prior_file = str(args[0])

    # attach opt flags (z + p1..p7) by 1-based id
    for k, lens in enumerate(model.lenses, start=1):
        if k in lens_opt:
            lens.opt = (lens_opt[k] + [0] * (NPAR + 1))[: NPAR + 1]
    for k, ext in enumerate(model.extends, start=1):
        if k in ext_opt:
            ext.opt = (ext_opt[k] + [0] * (NPAR + 1))[: NPAR + 1]
    for k in sorted(points):
        points[k].opt = point_opt.get(k)
        model.points.append(points[k])
    _sync_first_point(model)
    return model


def parse_glafic_any(text: str) -> GlaficModel:
    """Parse either a glafic python driver script or a glafic input file."""
    if looks_like_python(text):
        return parse_glafic_python(text)
    return parse_glafic_input(text)


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #

def _fmt(v: float) -> str:
    return f"{v:.6e}"


def _setopt_rows(model: GlaficModel) -> Optional[list[str]]:
    """The ``start_setopt`` flag rows, or ``None`` when nothing is optimizable.

    One row of 8 flags (z, p1..p7) per lens, then one row of 3 flags (zs, xs, ys)
    for the point source -- exactly glafic's ``start_setopt`` matrix layout.
    """
    lens_rows = [(list(ll.opt) + [0] * (NPAR + 1))[: NPAR + 1] if ll.opt
                 else [0] * (NPAR + 1) for ll in model.lenses]
    point_row = ((list(model.point_opt) + [0, 0, 0])[:3] if model.point_opt
                 else [0, 0, 0])
    if not any(any(r) for r in lens_rows) and not any(point_row):
        return None
    rows = [" ".join(str(int(f)) for f in r) for r in lens_rows]
    if model.source_z is not None:
        rows.append(" ".join(str(int(f)) for f in point_row))
    return rows


def render_glafic_input(model: GlaficModel, command: bool = True) -> str:
    out: list[str] = ["## glafic input file generated by GLADE translate", ""]
    p = model.primary
    for k in ("omega", "lambda", "weos", "hubble"):
        if k in p:
            out.append(f"{k:<10}{p[k]}")
    out.append("")
    out.append(f"prefix     {model.prefix}")
    out.append("")
    for k in ("xmin", "ymin", "xmax", "ymax", "pix_ext", "pix_poi", "maxlev"):
        if k in p:
            out.append(f"{k:<10}{p[k]}")
    if model.hvary:
        out.append(f"{'hvary':<10}{int(model.hvary)}")
    # secondary parameters (chi2_usemag, ...): glafic reads them as plain
    # `key value` lines ahead of `startup`
    for k, v in model.secondary.items():
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        out.append(f"{k:<14} {v}")
    out.append("")

    npoint = 1 if model.source_z is not None else 0
    out.append(f"startup {len(model.lenses)} 0 {npoint}")
    for lens in model.lenses:
        nums = "  ".join(_fmt(v) for v in [lens.z, *lens.params])
        out.append(f"lens   {lens.type:<6} {nums}")
    if model.source_z is not None:
        out.append(f"point  {_fmt(model.source_z)}  {_fmt(model.source_x)}  "
                   f"{_fmt(model.source_y)}")
    out.append("end_startup")
    out.append("")

    # optimization matrix: glafic needs the start_setopt block to know which
    # parameters amoeba may vary (each {lo, hi} in the glade .dat -> a 1 flag).
    rows = _setopt_rows(model)
    if rows is not None:
        out.append("start_setopt")
        out += rows
        out.append("end_setopt")
        out.append("")

    if command:
        out.append("start_command")
        out.append("")
        if model.optimize and not model.point_constraint_file:
            out.append("# NOTE: no point-source observations were provided; add a")
            out.append("#       'readobs_point <file>' line so optimize has constraints.")
        if model.point_constraint_file:
            out.append(f"readobs_point {model.point_constraint_file}")
        if model.prior_file_name:
            out.append(f"parprior {model.prior_file_name}")
        if model.optimize:
            out.append("optimize")
        out.append("findimg")
        out.append(f"writecrit  {_fmt(model.source_z) if model.source_z is not None else '0.0'}")
        if model.optimize:
            out.append("printmodel")
        out.append("")
        out.append("quit")
        out.append("")
    return "\n".join(out) + "\n"


def render_glafic_obs(obs: GlaficObs) -> str:
    out = ["## observation file generated by GLADE translate",
           "start_obs",
           f"1 {len(obs.images)} {obs.zs:.4f} 0.0"]
    for (x, y, mag, spos, smag, flag) in obs.images:
        out.append(f"  {x:12.6f} {y:12.6f} {mag:12.5f} {spos:10.6f} "
                   f"{smag:8.5f} 0.000000 0.000000 {int(flag)}")
    out.append("end_obs")
    return "\n".join(out) + "\n"


def render_glafic_point_constraint(obs: GlaficObs,
                                   center_offset: tuple = (0.0, 0.0)) -> str:
    """Render observed images as a glafic ``readobs_point`` constraint file.

    Unlike :func:`render_glafic_obs` (a GLADE round-trip artifact wrapped in
    ``start_obs``/``end_obs``, which the glafic binary cannot read), this is the
    standalone file glafic loads with ``readobs_point`` for ``optimize``: a
    header ``id n zs zserr`` then one row of exactly eight columns per image
    (``x y flux sigma_pos sigma_flux td sigma_td parity``). Positions are shifted
    by ``-center_offset`` into glafic's lens frame and the flux column is
    ``|value|``. The parity column is the image's own flag (the sixth entry of
    its tuple; ``0`` = any parity): the caller decides whether a sign is a
    parity constraint -- deriving it from the sign here made glafic reject
    every model (chi2 1e30) for data that are simply all positive. Flux and
    its error are written with full precision: under ``chi2_usemag 0`` they
    may be on any scale, and a rounded-to-zero error means "unused" to glafic.
    """
    cox, coy = center_offset
    out = ["# GLADE point-source constraints for glafic optimize (readobs_point)",
           "# columns: x  y  flux  sigma_pos  sigma_flux  td  sigma_td  parity",
           f"1 {len(obs.images)} {obs.zs:.6f} 0.0"]
    for (x, y, mag, spos, smag, flag) in obs.images:
        out.append(f"  {x - cox:12.6f} {y - coy:12.6f} {abs(mag):.10g} "
                   f"{spos:10.6f} {abs(smag):.10g} 0.000000 0.000000 {int(flag)}")
    return "\n".join(out) + "\n"


def render_glafic_prior(ranges: list, hubble_range: Optional[tuple] = None,
                        matches: Optional[list] = None) -> str:
    """Render parprior ``range`` (+ ``match``) rows.

    ``range``: param_no 1 = z/zs, 2.. = p1..p7. ``match <kind> i j ii jj 1.0 0.0``
    hard-ties param (i,j) to (ii,jj) (sig 0 -> glafic copies the value each step,
    no chi2 term), reproducing a shared user-variable's single search dimension.
    """
    out = ["# GLADE parameter ranges for glafic optimize (parprior format)",
           "# range <lens|point> <id> <param_no> <min> <max>   (param 1 = z/zs)"]
    for (kind, idx, j, lo, hi) in ranges:
        out.append(f"range {kind} {int(idx)} {int(j)} {float(lo):.8e} {float(hi):.8e}")
    if hubble_range is not None:
        out.append(f"range hubble {float(hubble_range[0]):.8e} "
                   f"{float(hubble_range[1]):.8e}")
    if matches:
        out.append("# match <lens> <i> <j> <ii> <jj> 1.0 0.0 = tie (i,j) to (ii,jj)"
                   " (shared variable)")
        for (kind, i, j, ii, jj) in matches:
            out.append(f"match {kind} {int(i)} {int(j)} {int(ii)} {int(jj)} 1.0 0.0")
    return "\n".join(out) + "\n"


def looks_like_glafic_input(text: str) -> bool:
    """Is *text* a native glafic input file (not a glade ``.dat``)?

    glade ``.dat`` files carry ``'name': (...)`` component tuples and ``=``
    scalar assignments; a glafic input has neither, and has ``startup`` /
    ``lens`` lines or a ``start_command`` block. Only real lines count: a
    glade file whose comments mention those words stays a glade file (it is
    this test that lets ``load_config`` take a glafic input directly).
    """
    import re
    if looks_like_python(text):
        return False
    if re.search(r"'[^']+'\s*:\s*\(", text):    # glade component tuple
        return False
    found = False
    for raw in text.splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if re.match(r"[A-Za-z_]\w*\s*=", line):  # glade scalar assignment
            return False
        tok = line.split()
        if tok[0] in ("startup", "start_command", "end_startup", "start_setopt"):
            found = True
        elif tok[0] == "lens" and len(tok) >= 3:
            found = True
    return found
