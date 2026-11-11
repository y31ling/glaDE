"""Search boxes for glafic parameters that are free but unbounded.

glafic's ``optimize`` is a downhill simplex: a flag of 1 says "vary this,
starting here" and nothing about how far. GLADE's optimizers (DE, BIPOP-CMA-ES,
jSO, and the MCMC prior) search a box, so a free glafic parameter needs one to
become a GLADE ``{lo, hi}``. The converter takes, in this order,

1. the ``range`` row of the glafic prior file -- the user's own hard bounds;
2. a ``gauss`` prior: its mean +/- :data:`GAUSS_NSIGMA` sigma;
3. :func:`auto_box`, a default window around the glafic start value.

The default windows are generous on purpose -- the search they replace has no
bounds at all -- and every box, whatever its origin, is cut back by
:func:`clip_box` to what the lens model accepts: glafic *exits the process* on
an out-of-range model parameter (``checkmodelpar_*`` in ``glafic2/mass.c``).
"""
from __future__ import annotations

import math

GAUSS_NSIGMA = 5.0

_INF = float("inf")

# what auto_box() does, for the comment block of a translated file
DEFAULTS_TEXT = (
    "positions: start +/- 0.25 R (the source: +/- 0.5 R), R being half the "
    "largest image separation; angles: start +/- 90 deg; ellipticity: 0 to "
    "0.8; masses, shear and convergence: a factor of 10 either side of the "
    "start; velocity dispersions and Einstein radii: a factor of 2; radii, "
    "concentrations and indices: a factor of 3; redshifts: +/- 20%"
)

_ANGLES = ("pa", "theta_gamma")
_POSITIONS = ("x", "y")
# log-searched amplitudes whose natural window is a factor of 2, not a decade
_NARROW_MASS = ("sigma", "re")
# strictly positive lengths / shape parameters (mass.c: checkmodelpar_min(p, 0))
_POSITIVE = ("re", "rb", "a", "rc", "t", "sigma", "radius", "rd", "beta", "n")
_NONNEGATIVE = ("rco", "rcore")


def limits(model: str, pname: str, is_mass: bool = False) -> tuple:
    """``(lo, hi, open_lo)``: the interval lens model *model* accepts for its
    parameter *pname*; ``open_lo`` means the lower end itself is excluded.

    *model* is the GLADE keyword (``'sie'``, ``'extsersic'``, ...), *pname* the
    schema parameter name; ``'z'`` is a redshift.
    """
    if pname == "e":
        return (0.0, 0.95, False)                 # mass.c: 0 <= e < 1
    if pname in ("z", "zs_fid"):
        return (0.0, _INF, True)
    if is_mass:
        return (0.0, _INF, True)                  # searched in log10
    if pname == "gamma" and model in ("pow", "powpot"):
        return (1.02, 2.98, False)                # 3D slope, 1 < gamma < 3
    if pname == "n" and model in ("sers", "serspot"):
        return (0.06, 20.0, False)                # SERSIC_N_MIN / _MAX
    if pname == "alpha" and model in ("gnfw", "gnfwpot"):
        return (0.0, 2.0, False)
    if pname == "alpha" and model in ("ein", "einpot"):
        return (0.02, 1.0, False)
    if pname == "b" and model == "acnfw":
        return (0.0, 99.0, False)                 # 0 <= b < 100
    if pname == "c":
        return (0.0, _INF, model != "king")       # king: c >= 0
    if model == "mpole":
        return (-_INF, _INF, False)               # order / exponent: any sign
    if pname in _POSITIVE:
        return (0.0, _INF, True)
    if pname in _NONNEGATIVE:
        return (0.0, _INF, False)
    return (-_INF, _INF, False)


def _round(x: float) -> float:
    """Six significant digits: a default bound is not a measurement."""
    return float(f"{x:.6g}") if math.isfinite(x) else x


def _around(v: float, w: float) -> tuple:
    """``v -/+ w`` with the half-width at three significant digits and the
    sums free of binary noise, so the box stays centred on the start value
    (the glade -> glafic export starts glafic from the box centre)."""
    w = float(f"{w:.3g}")
    return (float(f"{v - w:.12g}"), float(f"{v + w:.12g}"))


def auto_box(model: str, pname: str, is_mass: bool, value: float,
             scale: float, source: bool = False) -> tuple:
    """The default ``(lo, hi)`` for a free parameter starting at *value*.

    *scale* is the angular size of the system in arcsec (half the largest
    image separation, see :func:`image_scale`); ``source=True`` is the
    point-source position, which roams the caustic region rather than sitting
    near a light centroid. The result still has to go through
    :func:`clip_box`.
    """
    v = float(value)
    scale = float(scale) if scale and scale > 0 else 1.0
    if source or pname in _POSITIONS:
        return _around(v, (0.5 if source else 0.25) * scale)
    if pname in _ANGLES:
        return _around(v, 90.0)
    if pname == "e":
        return (0.0, _round(max(0.8, min(0.95, v + 0.1))))
    if pname in ("z", "zs_fid"):
        return (_round(0.8 * v), _round(1.2 * v)) if v > 0 else (0.0, 1.0)
    if pname == "gamma" and model in ("pow", "powpot"):
        return _around(v, 0.5)
    if pname == "alpha" and model in ("gnfw", "gnfwpot", "ein", "einpot"):
        return _around(v, 0.5)
    if is_mass:
        if v > 0:
            f = 2.0 if pname in _NARROW_MASS else 10.0
            return (_round(v / f), _round(v * f))
        # a log-searched amplitude starting at 0 says nothing about its scale
        if pname in ("gamma", "kappa", "kappa0"):
            return (1.0e-4, 0.5)
        if pname == "sigma" and model != "gaupot":
            return (10.0, 1000.0)                 # km/s
        if pname == "mass":
            return (1.0e6, 1.0e13)                # h^-1 Msun
        return (_round(0.01 * scale), _round(3.0 * scale))
    if v > 0:
        f = 2.0 if pname == "n" else 3.0
        return (_round(v / f), _round(v * f))
    if pname in _POSITIVE or pname in _NONNEGATIVE or pname == "c":
        return (0.0, _round(0.25 * scale) if pname != "c" else 10.0)
    return _around(v, max(abs(v), 1.0) * 0.5)


def clip_box(model: str, pname: str, is_mass: bool, lo: float, hi: float,
             value: float) -> tuple:
    """Cut ``(lo, hi)`` back to :func:`limits`; returns ``(lo, hi, changed)``.

    An excluded lower end (a log-searched parameter cannot start at 0) is
    replaced by a small positive number scaled from the start value or the
    upper bound -- two decades below it.
    """
    lo, hi = (float(lo), float(hi)) if lo <= hi else (float(hi), float(lo))
    pl, ph, open_lo = limits(model, pname, is_mass)
    new_lo, new_hi = max(lo, pl), min(hi, ph)
    if open_lo and new_lo <= pl:
        ref = min(x for x in (value, new_hi) if x > pl) if (
            value > pl or new_hi > pl) else 1.0
        new_lo = _round(pl + (ref - pl) / 100.0)
    return (new_lo, new_hi, (new_lo, new_hi) != (lo, hi))


def image_scale(images, primary: dict) -> float:
    """Angular size of the system [arcsec]: half the largest separation
    between observed images, or -- without observations -- an eighth of the
    field ``xmin..xmax`` / ``ymin..ymax`` (GLADE's default field when the
    input gives none)."""
    pts = [(float(im[0]), float(im[1])) for im in (images or ())]
    best = 0.0
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            best = max(best, math.hypot(pts[a][0] - pts[b][0],
                                        pts[a][1] - pts[b][1]))
    if best > 0.0:
        return 0.5 * best
    dx = float(primary.get("xmax", 0.5)) - float(primary.get("xmin", -0.5))
    dy = float(primary.get("ymax", 0.5)) - float(primary.get("ymin", -0.5))
    side = min(abs(dx), abs(dy))
    return 0.125 * side if side > 0 else 0.125
