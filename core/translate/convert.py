"""glafic <-> glade conversion logic."""
from __future__ import annotations

import math
from collections import Counter
from typing import Optional

from ..format import schema
from ..format.config import GladeConfig
from ..format.values import Bounds, Fixed, SharedBounds, Unfilled
import os

from .glafic_io import (
    NPAR,
    GlaficLens,
    GlaficModel,
    GlaficObs,
    parse_glafic_any,
    parse_glafic_input,
    parse_glafic_point_obs,
    parse_glafic_prior,
    render_glafic_input,
    render_glafic_obs,
    render_glafic_point_constraint,
    render_glafic_prior,
)
from .ranges import DEFAULTS_TEXT, GAUSS_NSIGMA, auto_box, clip_box, image_scale


def _num(v: float) -> str:
    """Round-trip-exact number formatting for glade .dat output.

    ``repr`` of a float is the shortest string that parses back to the same
    value, so glafic -> glade -> glafic preserves parameters faithfully.
    """
    v = float(v)
    if v == 0:
        return "0.0"
    return repr(v)


def _midpoint(pv, is_mass: bool) -> float:
    if isinstance(pv, Fixed):
        return pv.value
    if isinstance(pv, Bounds):
        if is_mass and pv.lo > 0 and pv.hi > 0:
            return math.sqrt(pv.lo * pv.hi)          # geometric mean for masses
        return 0.5 * (pv.lo + pv.hi)                  # arithmetic mean otherwise
    if isinstance(pv, Unfilled):
        return 0.0
    if isinstance(pv, (int, float)):
        return float(pv)
    return 0.0


# --------------------------------------------------------------------------- #
# glafic -> glade
# --------------------------------------------------------------------------- #

#: glafic reads an observational error of 0 as "do not use this quantity".
#: GLADE needs a positive number, so such an entry is written as this
#: place-holder: its chi2 term vanishes in any loss, and the result figure
#: draws no error bar for it.
UNUSED_SIGMA = 1.0e30

# glafic settings that change what a model MEANS, or which images are found,
# and that a GLADE .dat cannot set: key -> (glafic default, what it does). A
# non-default value is reported, never dropped in silence.
_NO_EQUIVALENT = {
    "nfw_users": (0, "the NFW family takes a scale radius, not a concentration"),
    "flag_hodensity": (0, "halo masses use another overdensity definition"),
    "hodensity": (200.0, "halo overdensity"),
    "smallcore": (1.0e-10, "softening core of the singular models"),
    "imag_ceil": (1.0e-10, "magnification ceiling"),
    "poi_imag_max": (5.0, "image-finder threshold"),
    "poi_imag_min": (0.001, "image-finder threshold"),
}
# commands that change the model inside the command block
_MODEL_COMMANDS = ("reset_par", "reset_lens", "reset_extend", "reset_point",
                   "reset_psf", "resetopt_lens", "resetopt_extend",
                   "resetopt_point", "resetopt_psf", "mv_lens", "mv_extend",
                   "mv_point", "reset_obs_point")


def glafic_to_glade(glafic_text: str, obs_text: Optional[str] = None,
                    prior_text: Optional[str] = None,
                    base_dir: Optional[str] = None, free: str = "box",
                    source: Optional[str] = None) -> dict:
    """Translate a glafic input file *or* python driver script into glade ``.dat``.

    A glafic fit lives in up to three files; *glafic_text* is the input file
    and names the other two (``readobs_point`` / ``parprior``). They are read
    from *base_dir* (the input file's directory) unless their text is passed
    as *obs_text* / *prior_text*. Without them only the model is translated.

    Returns ``{"model", "obs", "notes", "files"}``: the two ``.dat`` documents
    (``obs`` is ``""`` when there are no observations), ``notes`` -- one line
    for everything that could not be carried over or that changes meaning --
    and ``files``, the companion files that were read. The result loads and
    runs as it is:

    * a parameter glafic flags free becomes a real ``{lo, hi}`` search box --
      the glafic ``range`` prior, a ``gauss`` prior's mean +/- 5 sigma, or a
      default window around the glafic value (:mod:`core.translate.ranges`).
      ``free="lock"`` writes the bare value instead (a fitted model);
    * ``match`` ties become shared variables, ``gauss`` priors terms of the
      cost function;
    * the cost function is glafic's own chi2, written as a ``Loss`` block:
      image positions, the fluxes as glafic compares them (``chi2_usemag``)
      and the priors.

    Extended-source models (``extend`` lines / ``set_extend`` /
    ``readobs_extend``) produce an extend-mode config, which hands the glafic
    observation and prior files to glafic itself. *source* is the input's
    name, for the header comment. Raises ``ValueError`` when the text holds
    no lens, i.e. is not a glafic model at all.
    """
    if free not in ("box", "lock"):
        raise ValueError("free must be 'box' or 'lock'")
    model = parse_glafic_any(glafic_text)
    if not model.lenses:
        # glafic itself refuses a model without a lens ("need at least one lens")
        raise ValueError("no lens found: this is not a glafic input file or "
                         "driver script")
    tr = _Translation(model, free=free, source=source)
    if obs_text is None:
        obs_text = tr.companion(model.constraint_file, base_dir,
                                "observation", "readobs_point")
    if prior_text is None:
        prior_text = tr.companion(model.prior_file, base_dir,
                                  "prior", "parprior")
    if obs_text:
        try:
            model.obs_all = parse_glafic_point_obs(obs_text)
        except ValueError as exc:
            tr.note(f"the observation file could not be read ({exc})")
    if prior_text:
        model.priors = parse_glafic_prior(prior_text)
    tr.prepare()
    if model.extends or model.extended_file:
        docs = tr.render_extend()
    else:
        obs_doc = tr.render_point_obs()        # first: its notes go in the header
        docs = {"model": tr.render_point_model(), "obs": obs_doc}
    docs["notes"] = list(tr.notes)
    docs["files"] = list(tr.files)
    return docs


def glafic_file_to_glade(path: str, free: str = "box") -> dict:
    """:func:`glafic_to_glade` for a file on disk: reads *path* and the
    observation / prior files it names, from its own directory."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    return glafic_to_glade(text, base_dir=os.path.dirname(os.path.abspath(path)),
                           free=free, source=os.path.basename(path))


def combined_text(docs: dict) -> str:
    """The model and observation documents of :func:`glafic_to_glade` as one
    ``.dat`` text."""
    return docs["model"] + ("\n" + docs["obs"] if docs.get("obs") else "")


def _path(p: str) -> str:
    """Render a file path as a quoted basename (place files next to the .dat)."""
    return repr(os.path.basename(str(p)))


def _bnum(v: float) -> str:
    """A bound (or a start value) for a translated file: binary noise from
    the arithmetic removed (0.82 - 0.2 is not 0.6199999999999999) and a very
    large or small value in exponent form (1.2e+14, not 120000000000000.0)."""
    v = float(f"{float(v):.12g}")
    if v != 0.0 and not (1.0e-4 <= abs(v) < 1.0e7):
        text = f"{v:.12g}"
        if float(text) == v:
            return text
    return _num(v)


def _box_text(lo: float, hi: float) -> str:
    return "{%s, %s}" % (_bnum(lo), _bnum(hi))


class _Translation:
    """One glafic model on its way to glade ``.dat`` text."""

    def __init__(self, model: GlaficModel, free: str = "box",
                 source: Optional[str] = None):
        self.m = model
        self.free = free
        self.source = source
        self.notes: list[str] = []
        self.files: list[str] = []
        self.table: list[tuple] = []          # (label, box, origin, start, members)
        self.scale = 1.0
        self.sid = 1                          # the point source that is converted
        self.obs: Optional[GlaficObs] = None
        self.names: list[str] = []            # component name per lens
        self.ranges: dict = {}                # (target, i, j) -> (lo, hi)
        self.gauss: dict = {}                 # (target, i, j) -> (mean, sigma)
        self.ties: dict = {}                  # (i, j) -> (ii, jj, ratio)  [lens]
        self.soft: list = []                  # soft `match` rows  [lens]
        self.relrange: list = []              # `relrange` rows    [lens]
        self.var_of: dict = {}                # (i, j) -> shared-variable name
        self.var_lines: list[str] = []
        self.fixed_at: dict = {}              # (i, j) -> value forced by a tie
        self.missing: dict = {}               # 'observation' | 'prior' -> why
        self.extend = False                   # extended-source model

    # -- bookkeeping ---------------------------------------------------------
    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def companion(self, name: Optional[str], base_dir: Optional[str],
                  what: str, command: str) -> Optional[str]:
        """Text of a file the input loads with *command*, or None (+ a note)."""
        if not name:
            return None
        if base_dir is None and not os.path.isabs(name):
            self.missing[what] = (f"'{name}' ({command}) was not read: no "
                                  f"directory to look for it in")
            return None
        path = name if os.path.isabs(name) else os.path.join(base_dir, name)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            self.missing[what] = f"'{name}' ({command}) was not found"
            return None
        self.files.append(os.path.basename(name))
        return text

    def _sec(self, key: str, default: float) -> float:
        """A numeric secondary parameter (a driver script may hold any text)."""
        try:
            return float(self.m.secondary.get(key, default))
        except (TypeError, ValueError):
            return float(default)

    # -- model access (glafic numbering: object i from 1, parameter 1 = z) ----
    def _spec(self, i: int):
        return schema.model(self.m.lenses[i - 1].type)

    def _pname(self, i: int, j: int) -> tuple:
        """``(schema name or None, is_mass)`` of lens *i* parameter *j*."""
        if j == 1:
            return "z", False
        spec = self._spec(i)
        k = j - 2
        if spec is None or k >= len(spec.params):
            return None, False
        ps = spec.params[k]
        return (None if ps.name.startswith("_") else ps.name), ps.is_mass

    def _value(self, i: int, j: int) -> float:
        lens = self.m.lenses[i - 1]
        return lens.z if j == 1 else lens.params[j - 2]

    def _flag(self, i: int, j: int) -> bool:
        opt = self.m.lenses[i - 1].opt
        return bool(opt and j - 1 < len(opt) and opt[j - 1] == 1)

    def _valid(self, i: int, j: int) -> bool:
        return 1 <= i <= len(self.m.lenses) and 1 <= j <= NPAR + 1

    def _label(self, i: int, j: int) -> str:
        return f"{self.names[i - 1]}.{self._pname(i, j)[0] or f'p{j - 1}'}"

    def _var(self, i: int, j: int) -> Optional[str]:
        """The Loss-block variable holding lens *i* parameter *j*
        (``core.optimize.costfn.model_var_names``); None for an unused slot."""
        pname = self._pname(i, j)[0]
        return None if pname is None else f"{self.names[i - 1]}_{pname}"

    def _root(self, slot: tuple) -> tuple:
        """Follow hard ties from *slot* to the parameter that drives it."""
        ratio, seen = 1.0, {slot}
        while slot in self.ties:
            ii, jj, r = self.ties[slot]
            nxt = (ii, jj)
            if nxt in seen:
                break
            ratio *= r
            slot = nxt
            seen.add(slot)
        return slot, ratio

    def _varies(self, i: int, j: int) -> bool:
        """Whether lens *i* parameter *j* moves during the fit."""
        if (i, j) in self.var_of:
            return True
        if (i, j) in self.fixed_at or self.free == "lock":
            return False
        return self._flag(i, j) and self._pname(i, j)[0] is not None

    # -- preparation ---------------------------------------------------------
    def prepare(self) -> None:
        m = self.m
        # an extend-mode config hands the prior file to glafic, which applies
        # every row itself; only the search boxes are taken from it here
        self.extend = bool(m.extends or m.extended_file)
        counts: Counter = Counter()
        for lens in m.lenses:
            counts[lens.type] += 1
            self.names.append(f"{lens.type}{counts[lens.type]}")

        # the point source GLADE will fit: the first one that has observations
        if m.obs_all:
            have = [k for k in sorted(m.obs_all) if 1 <= k <= max(1, len(m.points))]
            self.sid = have[0] if have else 1
            self.obs = m.obs_all.get(self.sid)
        elif m.obs is not None:               # GLADE's start_obs round trip
            self.obs = m.obs
        self.scale = image_scale(self.obs.images if self.obs else None, m.primary)

        for pr in m.priors:
            key = (pr.target, pr.i, pr.j)
            if pr.kind == "range":
                self.ranges[key] = (pr.a, pr.b)
            elif pr.kind == "gauss":
                self.gauss[key] = (pr.a, pr.b)
            elif pr.kind == "match" and pr.target == "lens":
                if not (self._valid(pr.i, pr.j) and self._valid(pr.ii, pr.jj)):
                    continue
                if (pr.i, pr.j) == (pr.ii, pr.jj):
                    continue                  # glafic: a self-reference is no tie
                if pr.b == 0.0:
                    self.ties[(pr.i, pr.j)] = (pr.ii, pr.jj, pr.a)
                else:
                    self.soft.append(pr)
            elif pr.kind == "relrange" and pr.target == "lens":
                if self._valid(pr.i, pr.j) and self._valid(pr.ii, pr.jj):
                    self.relrange.append(pr)
            elif pr.kind in ("match", "relrange") and not self.extend:
                what = {"point": "two source redshifts",
                        "poilens": "a point source to a lens parameter",
                        "extlens": "an extended source to a lens parameter",
                        }.get(pr.target, f"{pr.target} parameters")
                self.note(f"prior '{pr.kind} {pr.target} ...' ties {what}; "
                          f"GLADE's point path has no equivalent")
        self._resolve_ties()
        self._general_notes()

    def _resolve_ties(self) -> None:
        """Hard ``match`` rows: a parameter driven by a FREE one shares its
        search dimension (a user variable); one driven by a fixed parameter is
        simply that value times the ratio."""
        groups: dict = {}
        for slot in sorted(self.ties):
            root, ratio = self._root(slot)
            rv = self._value(*root)
            if not self._flag(*root) or self.free == "lock":
                self.fixed_at[slot] = ratio * rv
                continue
            pn_s, mass_s = self._pname(*slot)
            pn_r, mass_r = self._pname(*root)
            if ratio == 1.0 and pn_s and pn_r and mass_s == mass_r:
                groups.setdefault(root, []).append(slot)
            else:
                self.fixed_at[slot] = ratio * rv
                why = (f"a ratio of {_num(ratio)}" if ratio != 1.0
                       else "a mass-like and a linear parameter")
                self.note(f"prior 'match lens {slot[0]} {slot[1]} {root[0]} "
                          f"{root[1]}' ties {self._label(*slot)} to the free "
                          f"{self._label(*root)} with {why}: a shared GLADE "
                          f"variable cannot express that, so "
                          f"{self._label(*slot)} is locked at "
                          f"{_num(ratio * rv)}")
        for n, root in enumerate(sorted(groups), start=1):
            pname, is_mass = self._pname(*root)
            name = f"tie{n}_{pname}"
            members = [root] + groups[root]
            box = None
            for slot in members:              # the root's own priors first
                box = self._box("lens", slot[0], slot[1],
                                self.m.lenses[root[0] - 1].type, pname, is_mass,
                                self._value(*root), explicit_only=True)
                if box:
                    break
            if box is None:
                box = self._box("lens", root[0], root[1],
                                self.m.lenses[root[0] - 1].type, pname, is_mass,
                                self._value(*root))
            if box is None:                   # no usable box: keep the values
                for slot in groups[root]:
                    self.fixed_at[slot] = self._value(*root)
                continue
            lo, hi, origin = box
            for slot in members:
                self.var_of[slot] = name
            self.var_lines.append(f"{name} = {_box_text(lo, hi)}")
            self.table.append((name, _box_text(lo, hi), origin, self._value(*root),
                               ", ".join(self._label(*s) for s in members)))

    def _general_notes(self) -> None:
        m, sec = self.m, self.m.secondary
        extend = self.extend
        if "observation" in self.missing and not extend:
            # (an extend-mode config hands the file to glafic by name instead)
            self.note(f"the observation file {self.missing['observation']}: "
                      f"only the model is translated, with no observations "
                      f"and no cost function")
        if "prior" in self.missing:
            tail = "" if extend else " and its priors are not in the cost function"
            self.note(f"the prior file {self.missing['prior']}: the search "
                      f"boxes are the defaults{tail}")
        for key, (default, what) in _NO_EQUIVALENT.items():
            if key in sec and self._sec(key, default) != float(default):
                self.note(f"{key} {_num(self._sec(key, default))} ({what}): GLADE's engines "
                          f"run glafic's default ({_num(default)}), so the "
                          f"model is not the same")
        for key in ("galfile", "srcfile"):
            default = "galfile.dat" if key == "galfile" else "srcfile.dat"
            if key in sec and sec[key] != default:
                self.note(f"{key} {sec[key]}: GLADE reads the catalogue under "
                          f"its default name ({default}) in the working directory")
        changed = sorted({c[0] for c in m.commands if c and c[0] in _MODEL_COMMANDS})
        if changed:
            self.note(f"the command block changes the model before it is used "
                      f"({', '.join(changed)}); those commands are not applied")
        if m.map_prior_file:
            self.note(f"mapprior file '{m.map_prior_file}': priors on kappa / "
                      f"shear / magnification at a position have no GLADE "
                      f"equivalent")
        for key, name in (("ovary", "omega"), ("lvary", "lambda"), ("wvary", "weos")):
            if int(self._sec(key, 0)):
                self.note(f"{key} 1: GLADE does not vary {name}; it stays at "
                          f"its input value")

    # -- search boxes --------------------------------------------------------
    def _box(self, target: str, i: int, j: int, model_key: str, pname: str,
             is_mass: bool, value: float, source: bool = False,
             explicit_only: bool = False) -> Optional[tuple]:
        """``(lo, hi, origin)`` for a free parameter, or None when no box with
        a positive width fits (the caller then locks it)."""
        rng = self.ranges.get((target, i, j))
        gau = self.gauss.get((target, i, j))
        if rng is not None:
            lo, hi = min(rng), max(rng)
            origin = "glafic range"
        elif gau is not None and gau[1] > 0:
            lo = gau[0] - GAUSS_NSIGMA * gau[1]
            hi = gau[0] + GAUSS_NSIGMA * gau[1]
            origin = (f"gauss prior {_num(gau[0])} +/- {_num(gau[1])}, "
                      f"{GAUSS_NSIGMA:g} sigma")
        elif gau is not None and gau[1] < 0 and gau[0] > 0:
            f = 10.0 ** (GAUSS_NSIGMA * abs(gau[1]))
            lo, hi = gau[0] / f, gau[0] * f
            origin = (f"log-normal prior {_num(gau[0])}, {_num(abs(gau[1]))} "
                      f"dex, {GAUSS_NSIGMA:g} sigma")
        elif explicit_only:
            return None
        else:
            lo, hi = auto_box(model_key, pname, is_mass, value, self.scale,
                              source=source)
            origin = "default"
        asked = _box_text(lo, hi)
        lo, hi, changed = clip_box(model_key, pname, is_mass, lo, hi, value)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return None
        lo, hi = float(_bnum(lo)), float(_bnum(hi))
        if not lo < hi:
            return None
        if changed and origin != "default":
            origin += f" {asked}, cut to what the model accepts"
        return lo, hi, origin

    def _lens_param(self, i: int, j: int) -> str:
        """The text of lens *i* parameter *j* in its component tuple."""
        slot = (i, j)
        v = self._value(i, j)
        if slot in self.var_of:
            return self.var_of[slot]
        if slot in self.fixed_at:
            return _num(self.fixed_at[slot])
        if not self._flag(i, j) or self.free == "lock":
            return _num(v)
        pname, is_mass = self._pname(i, j)
        if pname is None:
            self.note(f"{self._label(i, j)} is flagged free but the "
                      f"{self.m.lenses[i - 1].type} model does not use that "
                      f"slot; it is locked")
            return _num(v)
        box = self._box("lens", i, j, self.m.lenses[i - 1].type, pname, is_mass, v)
        if box is not None and pname in ("z", "zs_fid"):
            box = self._redshift_box(i, pname, box)
        if box is None:
            self.note(f"{self._label(i, j)} is flagged free but no search box "
                      f"with a positive width fits its priors and the model's "
                      f"valid range; it is locked at {_num(v)}")
            return _num(v)
        lo, hi, origin = box
        self.table.append((self._label(i, j), _box_text(lo, hi), origin, v, ""))
        return _box_text(lo, hi)

    def _redshift_box(self, i: int, pname: str, box: tuple) -> Optional[tuple]:
        """Keep a lens redshift below the source and a fiducial source
        redshift above its lens: glafic exits on ``zl >= zs_fid``."""
        lo, hi, origin = box
        zl = self.m.lenses[i - 1].z
        zs = self.m.points[self.sid - 1].zs if self.m.points else self.m.source_z
        if pname == "z" and zs is not None and hi >= zs:
            hi = float(f"{0.99 * zs:.6g}")
        if pname == "zs_fid" and lo <= zl:
            lo = float(f"{1.01 * zl:.6g}")
        return (lo, hi, origin) if lo < hi else None

    def _source_param(self, axis: str) -> str:
        """``source_x`` / ``source_y`` of the converted point source."""
        pt = self.m.points[self.sid - 1] if self.m.points else None
        if pt is None:
            v = self.m.source_x if axis == "x" else self.m.source_y
            return _num(v or 0.0)
        j = 2 if axis == "x" else 3
        v = pt.x if axis == "x" else pt.y
        free = bool(pt.opt and len(pt.opt) >= j and pt.opt[j - 1] == 1)
        if not free or self.free == "lock":
            return _num(v)
        box = self._box("point", self.sid, j, "", axis, False, v, source=True)
        if box is None:
            return _num(v)
        lo, hi, origin = box
        self.table.append((f"source_{axis}", _box_text(lo, hi), origin, v, ""))
        return _box_text(lo, hi)

    # -- shared pieces of the two documents ------------------------------------
    def _header(self, title: str) -> list[str]:
        src = self.source or "a glafic model"
        if self.files:
            src += "  (+ " + ", ".join(self.files) + ")"
        return [f"# {title}: {src}"]

    def _notes_block(self) -> list[str]:
        if not self.notes:
            return []
        out = ["#", "# Not carried over, or different in GLADE:"]
        for text in self.notes:
            out += _wrap_comment(text, first="#   * ", rest="#     ")
        return out

    def _constants(self, hubble_text: str, lens_z_val: Optional[float],
                   source_z: Optional[float]) -> list[str]:
        p = self.m.primary
        out = ["# --- constants ---",
               f"omega = {p.get('omega', 0.3)}",
               f"lambda_cosmo = {p.get('lambda', 0.7)}",
               f"weos = {p.get('weos', -1.0)}",
               f"hubble = {hubble_text}"]
        for k in ("xmin", "ymin", "xmax", "ymax", "pix_ext", "pix_poi", "maxlev"):
            if k in p:
                out.append(f"{k} = {p[k]}")
        if lens_z_val is not None:
            out.append(f"lens_z = {_num(lens_z_val)}")
        if source_z is not None:
            out.append(f"source_z = {_num(source_z)}")
        return out

    def _lens_z(self) -> Optional[float]:
        """The most common lens redshift, written once as ``lens_z``."""
        if not self.m.lenses:
            return None
        return Counter(round(ll.z, 9) for ll in self.m.lenses).most_common(1)[0][0]

    def _component_lines(self, lens_z_val: Optional[float]) -> list[str]:
        out = []
        for i, lens in enumerate(self.m.lenses, start=1):
            spec = schema.model(lens.type)
            if (i, 1) in self.var_of or (i, 1) in self.fixed_at or (
                    self._flag(i, 1) and self.free != "lock"):
                z_tok = self._lens_param(i, 1)
            elif lens_z_val is not None and round(lens.z, 9) == lens_z_val:
                z_tok = "lens_z"
            else:
                z_tok = _num(lens.z)
            params = [self._lens_param(i, j) for j in range(2, NPAR + 2)]
            moves = any(self._varies(i, j) for j in range(1, NPAR + 2))
            # a free main-lens model is still the lens, not a sub-halo (GLADE's
            # default reads "optimizable" as "sub-structure" when drawing)
            idx = f"{i}l" if (moves and spec is not None
                              and spec.category == "lens") else str(i)
            parts = [idx, repr(lens.type), z_tok] + params
            out.append(f"'{self.names[i - 1]}': ({', '.join(parts)})")
        return out

    def _box_table(self) -> list[str]:
        if not self.table:
            return []
        rows = [(lab, box, origin + (f"  [{mem}]" if mem else ""), _bnum(start))
                for (lab, box, origin, start, mem) in self.table]
        w0 = max(len(r[0]) for r in rows)
        w1 = max(len(r[1]) for r in rows)
        w3 = max(len(r[3]) for r in rows)
        out = ["", "# search boxes: parameter, box, glafic start value, where "
               "the box comes from"]
        for lab, box, origin, start in rows:
            out.append(f"#   {lab:<{w0}}  {box:<{w1}}  {start:<{w3}}  {origin}")
        if any(r[2].startswith("default") for r in rows):
            out += _wrap_comment("default = " + DEFAULTS_TEXT + ".",
                                 first="#   ", rest="#     ")
        return out

    # -- the point path --------------------------------------------------------
    def render_point_model(self) -> str:
        m = self.m
        pt = m.points[self.sid - 1] if m.points else None
        if len(m.points) > 1:
            others = ", ".join(str(k) for k in range(1, len(m.points) + 1)
                               if k != self.sid)
            self.note(f"{len(m.points)} point sources: GLADE's point path fits "
                      f"one. Source {self.sid} is converted; source(s) {others} "
                      f"and their images are not constraints here")
        if pt is not None and pt.opt and pt.opt[0] == 1 and self.free != "lock":
            self.note("the source redshift is flagged free; GLADE keeps "
                      "source_z fixed")
        hub = float(m.primary.get("hubble", 0.7))
        if int(self._sec("hvary", 0)):
            self.note(f"hvary 1: hubble stays locked at {_num(hub)} -- in a "
                      f"point-source fit only time delays constrain it, and "
                      f"GLADE's point path does not fit those")

        if self.obs is None and "observation" not in self.missing:
            self.note("the input reads no point-source observations "
                      "(no readobs_point): this is a model only. A GLADE fit "
                      "needs the four obs_*_list arrays; to run the input "
                      "unchanged use glade.glafic_run() or the Glafic rail")
        lens_z_val = self._lens_z()
        source_z = pt.zs if pt is not None else m.source_z
        body: list[str] = self._constants(_num(hub), lens_z_val, source_z)
        if pt is not None or m.source_x is not None:
            body += ["", "# --- source (point) ---",
                     f"source_x = {self._source_param('x')}",
                     f"source_y = {self._source_param('y')}"]
        comp_lines = self._component_lines(lens_z_val)
        if self.var_lines:
            body += ["", "# --- tied by glafic `match`: one shared search "
                     "dimension each ---"] + self.var_lines
        body += ["", "# --- lens / sub-structure components ---"] + comp_lines
        body += self._box_table()
        body += self._count_rule()
        body += self._loss_block()

        head = self._header("Translated from glafic by GLADE")
        if self.table:
            head += ["#",
                     "# glafic leaves a free parameter unbounded; GLADE searches a box. Every",
                     "# {lo, hi} below is the glafic `range` prior where there is one, else a",
                     "# `gauss` prior's mean +/- 5 sigma, else a default window around the",
                     "# glafic value -- the list under the components says which. Edit freely."]
        head += self._notes_block()
        return "\n".join(head + [""] + body + [""])

    def _count_rule(self) -> list[str]:
        """glafic's image-count check, as GLADE's central-image keys."""
        if self.obs is None:
            return []
        check = int(self._sec("chi2_checknimg", 1))
        if check == 1:
            return ["", "# --- image count: exactly the observed number "
                    "(glafic chi2_checknimg 1) ---",
                    "center_image_ignore = True",
                    "ignore_center_mag = 0.0"]
        self.note("chi2_checknimg 0: glafic accepts any number of extra "
                  "images; GLADE accepts one (the faintest is dropped)")
        return ["", "# --- image count: one extra image allowed, the faintest "
                "is dropped ---",
                "# (glafic chi2_checknimg 0 allows any number of extra images)",
                "center_image_ignore = False"]

    def _prior_terms(self) -> tuple:
        """``(expressions, constant, guards)`` for the Loss block: glafic's
        chi2prior_lens / chi2prior_point for the parameters that move, the
        summed value of the terms on locked ones, and hard conditions."""
        m = self.m
        terms: list[str] = []
        const = 0.0
        guards: list[str] = []

        def gauss_term(expr: Optional[str], value: float, mean: float,
                       sig: float) -> None:
            nonlocal const
            if sig == 0.0:
                return
            if expr is None:                  # a locked parameter: a constant
                if sig > 0:
                    const += ((value - mean) / sig) ** 2
                elif value > 0 and mean > 0:
                    const += (math.log10(value / mean) / sig) ** 2
                return
            if sig > 0:
                terms.append(f"(({expr} - {_num(mean)}) / {_num(sig)}) ** 2")
            else:
                terms.append(f"(np.log10({expr} / {_num(mean)}) / {_num(sig)}) ** 2")

        for (target, i, j), (mean, sig) in self.gauss.items():
            if target == "lens" and self._valid(i, j):
                expr = self._var(i, j) if self._varies(i, j) else None
                value = self.fixed_at.get((i, j), self._value(i, j))
                gauss_term(expr, value, mean, sig)
            elif target == "point" and i == self.sid and j in (2, 3) and sig > 0:
                pt = m.points[i - 1] if 1 <= i <= len(m.points) else None
                if pt is None:
                    continue
                axis = "x" if j == 2 else "y"
                moves = any(lab == f"source_{axis}" for lab, *_ in self.table)
                gauss_term(f"source_{axis}" if moves else None,
                           pt.x if j == 2 else pt.y, mean, sig)
            elif target == "hubble":
                gauss_term(None, float(m.primary.get("hubble", 0.7)), mean, sig)
            elif target in ("omega", "lambda", "weos"):
                dflt = {"omega": 0.3, "lambda": 0.7, "weos": -1.0}[target]
                gauss_term(None, float(m.primary.get(target, dflt)), mean, sig)

        def operand(i: int, j: int) -> tuple:
            """(expression, moves) for lens *i* parameter *j*."""
            if self._varies(i, j) and self._var(i, j):
                return self._var(i, j), True
            return _num(self.fixed_at.get((i, j), self._value(i, j))), False

        for pr in self.soft:
            a, a_moves = operand(pr.i, pr.j)
            b, b_moves = operand(pr.ii, pr.jj)
            if not (a_moves or b_moves):
                va, vb = float(a), float(b)
                if pr.b > 0:
                    const += ((va - pr.a * vb) / pr.b) ** 2
                elif va > 0 and pr.a * vb > 0:
                    const += (math.log10(va / (pr.a * vb)) / pr.b) ** 2
            elif pr.b > 0:
                terms.append(f"(({a} - {_num(pr.a)} * {b}) / {_num(pr.b)}) ** 2")
            else:
                terms.append(f"(np.log10({a} / ({_num(pr.a)} * {b})) / "
                             f"{_num(pr.b)}) ** 2")
        for pr in self.relrange:
            a, a_moves = operand(pr.i, pr.j)
            b, b_moves = operand(pr.ii, pr.jj)
            if a_moves or b_moves:
                guards.append(f"{_num(pr.a)} * {b} <= {a} <= {_num(pr.b)} * {b}")
        return terms, const, guards

    def _loss_block(self) -> list[str]:
        """glafic's chi2 (image plane) for the converted source, as a block."""
        obs = self.obs
        if obs is None or not obs.images:
            return []
        usemag = int(self._sec("chi2_usemag", 0))
        if int(self._sec("chi2_splane", 0)):
            self.note("chi2_splane 1: glafic scored this model in the source "
                      "plane (an approximation); GLADE always uses the image "
                      "plane")
        body: list[str] = []
        keys: list[str] = []                  # plain .dat keys the block relies on
        total = ["chi2_pos"]
        flux_used = [im[4] > 0 for im in obs.images]
        if any(flux_used):
            if usemag == -1:
                total.append("chi2_mag")
                # glafic compares |flux| with |mu|: chi2_mag does that only
                # under abs_mag, which another selected file could switch off
                keys.append("abs_mag = True")
                kind = ("the flux column is the magnification itself "
                        "(chi2_usemag -1)")
            elif usemag == 0:
                # relative fluxes with one free normalisation is GLADE's own
                # mag_type = 'ratio' (render_point_obs writes the key next to
                # the arrays): chi2_mag is then sum(w (|f| - N |mu|)^2) with
                # N = sum(w |f| |mu|) / sum(w mu^2), glafic's formula
                total.append("chi2_mag")
                keys.append("abs_mag = True")
                kind = ("the flux column holds relative fluxes with a free "
                        "normalisation (chi2_usemag 0 -> mag_type = 'ratio')")
                self.note("fluxes are in the observation file's own units "
                          "and are fitted with a free normalisation, as in "
                          "glafic (mag_type = 'ratio' in the observations)")
            else:
                body += [
                    "# magnitudes: glafic fits one free zero point to all images",
                    "use = matched & (obs_mag_err < 1e29)",
                    "w = 1.0 / obs_mag_err[use] ** 2",
                    "mag = obs_mag[use] + 2.5 * np.log10(np.abs(pred_mag[use]))",
                    "zero = np.sum(w * mag) / np.sum(w) if np.sum(w) > 0 else 0.0",
                    "chi2_flux = np.sum(w * (mag - zero) ** 2)"]
                total.append("chi2_flux")
                kind = ("the flux column holds magnitudes with a free zero "
                        f"point (chi2_usemag {usemag})")
                self.note("the flux column holds magnitudes (chi2_usemag "
                          f"{usemag}); obs_magnifications_list keeps them as "
                          "they are and the Loss block compares them as "
                          "glafic does")
        else:
            kind = "no flux is used (every sigma_flux is 0)"

        terms, const, guards = self._prior_terms()
        if terms or const:
            body.append("# priors of the glafic parprior file")
            pieces = list(terms)
            if const:
                pieces.append(f"{_num(const)}")
            if len(pieces) == 1:
                body.append(f"prior = {pieces[0]}")
            else:
                body.append("prior = (" + pieces[0])
                body += [f"         + {p}" for p in pieces[1:-1]]
                body.append(f"         + {pieces[-1]})")
            total.append("prior")
        body.append("Loss = " + " + ".join(total))

        parity = [int(im[5]) for im in obs.images]
        if any(parity):
            body += [f"parity = np.array({parity})      # glafic's parity column, 0 = any",
                     "if np.any(matched & (parity * np.nan_to_num(pred_mag) < 0)):",
                     "    Loss = INVALID"]
            self.note("parity flags are enforced by rejecting a model whose "
                      "matched image has the wrong parity; glafic additionally "
                      "restricts the matching to images of the flagged parity")
        for cond in guards:
            body += [f"if not ({cond}):          # glafic relrange",
                     "    Loss = INVALID"]
        return (["", "# --- cost function: glafic's chi2 (image plane) ---",
                 f"# image positions; {kind}"] + keys
                + ["######"] + body + ["######"])

    def render_point_obs(self) -> str:
        obs = self.obs
        if obs is None or not obs.images:
            return ""
        # glafic observation positions are arcsec; glade lists are milliarcsec.
        pos = [[round(im[0] * 1000.0, 6), round(im[1] * 1000.0, 6)]
               for im in obs.images]
        flux = [im[2] for im in obs.images]
        spos = [round(im[3] * 1000.0, 6) if im[3] > 0 else UNUSED_SIGMA
                for im in obs.images]
        sflux = [im[4] if im[4] > 0 else UNUSED_SIGMA for im in obs.images]
        unused = [str(k) for k, im in enumerate(obs.images, start=1) if im[3] <= 0]
        if unused:
            self.note(f"image(s) {', '.join(unused)}: sigma_pos is 0, so glafic "
                      f"does not use the position; it is written as "
                      f"{UNUSED_SIGMA:g} (no weight)")
        pt = self.m.points[self.sid - 1] if self.m.points else None
        if (obs.zs is not None and pt is not None
                and abs(obs.zs - pt.zs) > 1e-6):
            self.note(f"the observation file gives the source redshift "
                      f"{_num(obs.zs)} (+/- {_num(obs.zs_err)}), the model "
                      f"{_num(pt.zs)}; GLADE uses the model's")

        out = self._header("Observations translated from glafic by GLADE")
        if any(im[4] <= 0 for im in obs.images) or unused:
            out.append(f"# an error of {UNUSED_SIGMA:g} = not a constraint "
                       f"(glafic writes that as a sigma of 0)")
        out += ["",
                f"obs_positions_mas_list = {pos}",
                f"obs_magnifications_list = {flux}",
                f"obs_mag_errors_list = {sflux}"]
        if (int(self._sec("chi2_usemag", 0)) == 0
                and any(im[4] > 0 for im in obs.images)):
            # glafic's chi2_usemag 0: the flux column is relative fluxes
            out.append("mag_type = 'ratio'        # relative fluxes, one free "
                       "normalisation (glafic chi2_usemag 0)")
        out += [f"obs_pos_sigma_mas_list = {spos}"]
        td = obs.td if len(obs.td) == len(obs.images) else []
        n_td = sum(1 for t in td if t[1] > 0)
        if n_td:
            self.note(f"time delays ({n_td} image(s) with sigma_td > 0): "
                      f"GLADE's point path does not fit time delays; they are "
                      f"kept as obs_td_list / obs_td_err_list")
            out += ["# time delays [days]: not fitted by GLADE's point path",
                    f"obs_td_list = {[t[0] for t in td]}",
                    f"obs_td_err_list = {[t[1] for t in td]}"]
        if any(int(im[5]) for im in obs.images):
            out.append(f"obs_parity_list = {[int(im[5]) for im in obs.images]}")
        out += ["center_offset_x = 0.0",
                "center_offset_y = 0.0",
                "obs_x_flip = False",
                ""]
        return "\n".join(out)

    # -- the extended-source path ----------------------------------------------
    def _extend_param(self, key: str, k: int, j: int, value: float,
                      free: bool) -> str:
        """Extended-source component *k* parameter *j* (2..8)."""
        if not free or self.free == "lock":
            return _num(value)
        spec = schema.model(key)
        idx = j - 2
        pname = (spec.params[idx].name if spec and idx < len(spec.params)
                 else f"p{idx + 1}")
        if pname.startswith("_"):
            return _num(value)
        if pname == "norm":                   # a surface brightness: any scale
            box = self._box("extend", k, j, key, "mass", True, value)
        else:                                 # x, y are source-plane positions
            box = self._box("extend", k, j, key, pname, False, value,
                            source=pname in ("x", "y"))
        if box is None:
            return _num(value)
        lo, hi, origin = box
        self.table.append((f"{key}{k}.{pname}", _box_text(lo, hi), origin,
                           value, ""))
        return _box_text(lo, hi)

    def render_extend(self) -> dict:
        """Extended-source glafic model -> glade model + obs documents. The
        glafic observation / prior files are passed on by name: in extend mode
        GLADE's loss is glafic's own c2calc, which reads them itself."""
        m = self.m
        sec = dict(m.secondary)
        hvary = int(self._sec("hvary", 0))             # -> optimizable hubble
        sec.pop("hvary", None)
        # ran_seed/hvary aside, forward only the chi2/noise engine settings glade uses
        forward = ("chi2_splane", "chi2_checknimg", "chi2_restart", "chi2_usemag",
                   "ran_seed", "obs_gain", "obs_ncomb", "obs_readnoise", "flag_extnorm")
        if m.psf is not None or m.psf_file:
            self.note("the PSF (psf line / readpsf): GLADE's extend path has "
                      "no PSF keys, so the model image is not convolved")
        # source_z: the point source's redshift, else the first extended one's
        src_z = (m.source_z if m.source_z is not None
                 else (m.extends[0].z if m.extends else 1.0))
        lens_z_val = self._lens_z()

        hub = float(m.primary.get("hubble", 0.7))
        hub_text = _num(hub)
        if hvary and self.free != "lock":
            rng = self.ranges.get(("hubble", 0, 0))
            gau = self.gauss.get(("hubble", 0, 0))
            if rng is not None:
                lo, hi, origin = min(rng), max(rng), "glafic range"
            elif gau is not None and gau[1] > 0:
                lo = max(0.05, gau[0] - GAUSS_NSIGMA * gau[1])
                hi = gau[0] + GAUSS_NSIGMA * gau[1]
                origin = f"gauss prior {_num(gau[0])} +/- {_num(gau[1])}, 5 sigma"
            else:
                lo, hi, origin = max(0.05, round(hub - 0.2, 6)), round(hub + 0.2, 6), "default"
            if lo < hi:
                hub_text = _box_text(lo, hi)
                self.table.append(("hubble", hub_text, origin, hub, ""))

        body = self._constants(hub_text, lens_z_val, src_z)
        if m.points:
            # the point source (e.g. a SN): its position is glafic's inner
            # parameter in extend mode, so a box only marks it free
            body += ["", "# --- point source; a {lo, hi} here = solved by glafic ---",
                     f"source_x = {self._source_param('x')}",
                     f"source_y = {self._source_param('y')}"]
        comp_lines = self._component_lines(lens_z_val)
        if self.var_lines:
            body += ["", "# --- tied by glafic `match`: one shared search "
                     "dimension each ---"] + self.var_lines
        body += ["", "# --- lens / sub-structure components ---"] + comp_lines

        body += ["", "# --- extended-source components (host galaxy) ---"]
        ecounts: Counter = Counter()
        idx = len(m.lenses)
        for k, ext in enumerate(m.extends, start=1):
            idx += 1
            key = f"ext{ext.type}"                      # e.g. 'extsersic'
            if schema.model(key) is None:
                key = ext.type                          # fall back to raw name
                self.note(f"extended-source model '{ext.type}' is not "
                          f"available in GLADE (sersic, gauss, tophat, moffat "
                          f"and jaffe are)")
            ecounts[key] += 1
            z_tok = ("source_z" if round(ext.z, 9) == round(src_z, 9)
                     else _num(ext.z))
            parts = [str(idx), repr(key), z_tok]
            for j, val in enumerate(ext.params):
                opt = bool(ext.opt and j + 1 < len(ext.opt) and ext.opt[j + 1] == 1)
                parts.append(self._extend_param(key, k, j + 2, val, opt))
            body.append(f"'{key}{ecounts[key]}': ({', '.join(parts)})")
        body += self._box_table()
        if m.extended_file or any(schema.model(f"ext{e.type}") for e in m.extends):
            # (not for a model GLADE cannot run as an extended-source fit at all)
            body += ["", "# --- cost function: glafic's own c2calc, every "
                     "component with unit weight ---",
                     "######",
                     "Loss = pos + flux + td + pixel + prior_pt + prior_ext + prior_lens + penalty",
                     "######"]
        body += ["# per-missing-image penalty (0 = glafic's flat wrong-count reject)",
                 "missing_img_penalty = 0.0", ""]

        # ---- obs document ---------------------------------------------------
        o: list[str] = ["# Extended-source observation data translated by GLADE.",
                        "# File paths are basenames; place the files next to this .dat.", ""]
        if m.extended_file:
            o.append(f"extended_file = {_path(m.extended_file)}")
        if m.mask_file:
            o.append(f"extend_mask_file = {_path(m.mask_file)}")
        if m.noise_file:
            o.append(f"noise_file = {_path(m.noise_file)}")
        if m.constraint_file:
            o.append(f"constraint_file = {_path(m.constraint_file)}")
        if m.prior_file:
            o.append(f"prior_file = {_path(m.prior_file)}")
        o.append("")
        o.append("# --- glafic chi2 / noise engine settings ---")
        for k in forward:
            if k in sec:
                v = sec[k]
                o.append(f"{k} = {int(v) if float(v).is_integer() else v}")
        o.append("")

        head = self._header("Translated from a glafic extended-source model by GLADE")
        if self.table:
            head += ["#",
                     "# glafic leaves a free parameter unbounded; GLADE searches a box. Every",
                     "# {lo, hi} below is the glafic `range` prior where there is one, else a",
                     "# `gauss` prior's mean +/- 5 sigma, else a default window around the",
                     "# glafic value -- the list under the components says which. Edit freely."]
        head += self._notes_block()
        return {"model": "\n".join(head + [""] + body), "obs": "\n".join(o)}


def _wrap_comment(text: str, first: str, rest: str, width: int = 79) -> list[str]:
    """*text* as comment lines no wider than *width*."""
    import textwrap
    return textwrap.wrap(text, width=width, initial_indent=first,
                         subsequent_indent=rest, break_long_words=False,
                         break_on_hyphens=False) or [first.rstrip()]


# --------------------------------------------------------------------------- #
# glade -> glafic
# --------------------------------------------------------------------------- #

def glade_to_glafic(cfg: GladeConfig, command: bool = True,
                    base_name: str = "glade_export") -> dict:
    """Translate a merged glade config into a runnable glafic input bundle.

    Returns ``{"model", "obs", "constraint", "prior", "optimize"}``:

    * ``model``      -- the glafic ``.input`` text. ``{lo, hi}`` parameters
      collapse to a representative starting value (geometric mean for mass-like,
      arithmetic otherwise); when ANY ``{lo, hi}`` is present the model also gets
      a ``start_setopt`` matrix and an ``optimize`` command, plus
      ``readobs_point``/``parprior`` lines referencing the files below.
    * ``obs``        -- legacy ``start_obs`` round-trip artifact (always emitted
      when observations exist; glafic itself reads ``constraint`` instead).
    * ``constraint`` -- ``readobs_point`` file (only when optimizing + obs given).
    * ``prior``      -- ``parprior`` ``range`` rows (only when optimizing).
    * ``optimize``   -- whether the model fits via glafic's amoeba.

    The ``base_name`` ties the in-model filenames to what the caller writes:
    ``readobs_point <base_name>_obs.dat`` and ``parprior <base_name>_prior.dat``.

    An optimizing model also states how glafic must read the flux column, so
    that its chi2 is GLADE's own: ``chi2_usemag 0`` (relative fluxes, one free
    normalisation) for ``mag_type = 'ratio'``, ``chi2_usemag -1`` (the column
    is the magnification) for the default ``'abs'``. Left unset, glafic's
    default 0 would score magnifications as relative fluxes.
    """
    model = _glade_to_model(cfg)
    has_obs = "obs_positions_mas_list" in cfg.obs
    do_opt = bool(model.ranges) or bool(model.hvary)

    # the legacy start_obs artifact keeps its historical flag column (0)
    obs_text = (render_glafic_obs(_glade_to_obs(cfg, parity=False))
                if has_obs else "")
    constraint_text = ""
    prior_text = ""
    if do_opt:
        model.optimize = True
        if model.ranges or model.hubble_range:
            prior_text = render_glafic_prior(model.ranges, model.hubble_range,
                                             model.matches)
            model.prior_file_name = f"{base_name}_prior.dat"
        if has_obs:
            constraint_text = render_glafic_point_constraint(
                _glade_to_obs(cfg), center_offset=_center_offset(cfg))
            model.point_constraint_file = f"{base_name}_obs.dat"
            ratio = schema.normalize_mag_type(cfg.obs.get("mag_type")) == "ratio"
            model.secondary["chi2_usemag"] = 0 if ratio else -1

    return {"model": render_glafic_input(model, command=command),
            "obs": obs_text, "constraint": constraint_text,
            "prior": prior_text, "optimize": do_opt}


def _center_offset(cfg: GladeConfig) -> tuple:
    """Observation-frame center offset (x-flip applied), matching scene.build_obs."""
    obs = cfg.obs
    x_sign = -1.0 if obs.get("obs_x_flip", False) else 1.0
    return (x_sign * _scalar(obs, "center_offset_x", 0.0),
            _scalar(obs, "center_offset_y", 0.0))


def _scalar(section: dict, name: str, default: float) -> float:
    v = section.get(name, default)
    return float(v) if isinstance(v, (int, float)) else float(default)


def _glade_to_model(cfg: GladeConfig) -> GlaficModel:
    cos, grid, rs = cfg.cosmology, cfg.grid, cfg.redshifts
    hub = cos.get("hubble")
    primary = {
        "omega": _scalar(cos, "omega", 0.3),
        "lambda": _scalar(cos, "lambda_cosmo", 0.7),
        "weos": _scalar(cos, "weos", -1.0),
        "hubble": _midpoint(hub, False) if isinstance(hub, Bounds)
        else _scalar(cos, "hubble", 0.7),
        "xmin": _scalar(grid, "xmin", -0.5),
        "ymin": _scalar(grid, "ymin", -0.5),
        "xmax": _scalar(grid, "xmax", 0.5),
        "ymax": _scalar(grid, "ymax", 0.5),
        "pix_ext": _scalar(grid, "pix_ext", 0.01),
        "pix_poi": _scalar(grid, "pix_poi", 0.2),
        "maxlev": int(_scalar(grid, "maxlev", 5)),
    }

    # ranges: parprior `range` rows for every {lo, hi}. param_no 1 = z, 2.. = p1..
    # matches: parprior `match` rows tying every extra reference of a shared
    # user-variable to its first occurrence (glafic has no shared-dimension
    # concept, but `match lens i j ii jj 1.0 0.0` is a hard 1:1 tie -> the GLADE
    # "one shared search dimension" semantics are preserved exactly).
    ranges: list = []
    matches: list = []
    var_primary: dict = {}                            # var name -> (lens_id, param_no)

    def _classify(pv, ci, opt, opt_index, scale=1.0):
        """Flag an optimizable value: free dim + range, a tied match, or nothing.

        ``scale`` is the shared-variable unit factor of this slot (non-default
        UnitSetting): the exported glafic range is in engine units. NB: a
        shared variable referenced from slots with DIFFERENT unit factors
        cannot be expressed by glafic's equal-value matching — the tie is then
        only approximate (glade-side runs handle it exactly)."""
        param_no = opt_index + 1                       # glafic param numbering (z=1)
        if isinstance(pv, SharedBounds):
            if pv.name in var_primary:                 # tie to the first occurrence
                pi, pj = var_primary[pv.name]
                matches.append(("lens", ci, param_no, pi, pj))
            else:                                      # first occurrence is the free dim
                var_primary[pv.name] = (ci, param_no)
                opt[opt_index] = 1
                ranges.append(("lens", ci, param_no,
                               pv.lo * scale, pv.hi * scale))
        elif isinstance(pv, Bounds):
            opt[opt_index] = 1
            ranges.append(("lens", ci, param_no, pv.lo, pv.hi))

    lenses: list[GlaficLens] = []
    for ci, comp in enumerate(cfg.components, start=1):
        spec = schema.model(comp.type)
        gtype = spec.glafic_key if spec else comp.type
        opt = [0] * 8                                 # [z, p1..p7]
        _classify(comp.z, ci, opt, 0)
        z = comp.z.value if isinstance(comp.z, Fixed) else _midpoint(comp.z, False)
        scales = getattr(comp, "unit_scales", None)
        params: list[float] = []
        for j, pv in enumerate(comp.params):
            is_mass = bool(spec and j < len(spec.params) and spec.params[j].is_mass)
            sc = (scales[j] if scales is not None
                  and isinstance(pv, SharedBounds) else 1.0)
            params.append(_midpoint(pv, is_mass) * sc)
            if j < 7:
                _classify(pv, ci, opt, j + 1, sc)
        params = (params + [0.0] * 7)[:7]
        lenses.append(GlaficLens(type=gtype, z=z, params=params, opt=opt))

    src_x = cfg.source.get("source_x")
    src_y = cfg.source.get("source_y")
    point_opt = [0, 0, 0]                             # [zs, xs, ys]
    if isinstance(src_x, Bounds):
        point_opt[1] = 1
        ranges.append(("point", 1, 2, src_x.lo, src_x.hi))
    if isinstance(src_y, Bounds):
        point_opt[2] = 1
        ranges.append(("point", 1, 3, src_y.lo, src_y.hi))

    hvary = 1 if isinstance(hub, Bounds) else 0
    hubble_range = (hub.lo, hub.hi) if isinstance(hub, Bounds) else None

    return GlaficModel(
        primary=primary,
        prefix=str(cfg.algorithm.get("OUTPUT_PREFIX", "out")),
        lenses=lenses,
        source_z=_scalar(rs, "source_z", 0.409),
        source_x=_midpoint(src_x, False) if src_x is not None else 0.0,
        source_y=_midpoint(src_y, False) if src_y is not None else 0.0,
        point_opt=point_opt,
        ranges=ranges,
        matches=matches,
        hvary=hvary,
        hubble_range=hubble_range,
    )


def _glade_to_obs(cfg: GladeConfig, parity: bool = True) -> GlaficObs:
    """The observed images as glafic rows.

    With ``parity`` (the readobs_point constraint file) the flag of a row is
    ``obs_parity_list`` when the config has one (a glafic file's own column,
    round-tripped), else the sign of the value when the loss compares signs
    (``abs_mag = False``), else ``0``: under the default ``abs_mag = True``
    -- and for flux ratios -- a sign carries no parity constraint. Without
    it every flag is 0. A GLADE "not a constraint" error (``>= 1e29``) goes
    back to glafic's spelling of it, a sigma of 0.
    """
    obs = cfg.obs
    positions_mas = obs["obs_positions_mas_list"]
    mags = obs.get("obs_magnifications_list", [0.0] * len(positions_mas))
    merr = obs.get("obs_mag_errors_list", [0.0] * len(positions_mas))
    spos = obs.get("obs_pos_sigma_mas_list", [0.0] * len(positions_mas))
    flags = obs.get("obs_parity_list") if parity else None
    signed = parity and not bool(cfg.algorithm.get("abs_mag", True))
    x_sign = -1.0 if obs.get("obs_x_flip", False) else 1.0

    def sigma(values, i, scale=1.0) -> float:
        v = float(values[i]) if i < len(values) else 0.0
        return 0.0 if v >= 0.1 * UNUSED_SIGMA else v * scale

    images = []
    for i, (xm, ym) in enumerate(positions_mas):
        mag = float(mags[i]) if i < len(mags) else 0.0
        if isinstance(flags, list) and i < len(flags):
            flag = int(flags[i])
        elif signed:
            flag = -1 if mag < 0 else (1 if mag > 0 else 0)
        else:
            flag = 0
        images.append((
            x_sign * float(xm) / 1000.0,   # arcsec
            float(ym) / 1000.0,
            mag,
            sigma(spos, i, 1.0 / 1000.0),  # arcsec
            sigma(merr, i),
            flag,
        ))
    return GlaficObs(zs=_scalar(cfg.redshifts, "source_z", 0.409), images=images)
