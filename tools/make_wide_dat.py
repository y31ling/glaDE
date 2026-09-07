#!/usr/bin/env python3
"""Turn a pinned ``glade_output_*.dat`` back into a *samplable* .dat.

``experiments/iptf16geu_satellite/make_dat.py`` writes every parameter as a
window ~4e-6 wide so the engine reproduces one candidate exactly.  That is the
right shape for a Calcimage re-score and the wrong shape for MCMC: the prior
would be the pinned window, so the posterior would just measure ``make_dat``.

This does the inverse.  Structure is preserved -- the component list, the
``Nl``/``Ns`` lens/substructure suffixes, the observations and the loss keys all
carry over verbatim -- and only the *ranges* open up, to the widest box in which
the engine is still defined.  Components that the pinned file places at the same
centre stay tied through the shared ``lens_x``/``lens_y`` variables, because
concentricity is part of what makes a given report model that model rather than
its neighbour.

Where a bound is not simply "as wide as possible" it is because the kernel
breaks first; each such floor is annotated in ``BOUNDS`` and echoed into the
emitted header so the run and its prior stay legible together.

usage::

    python3 tools/make_wide_dat.py runs/tri/phot-subhalo-c65 -o wide/m31.dat \\
        --maxlev 4 --walkers 128 --steps 4000
"""
from __future__ import annotations

import argparse
import os
import re
import sys

# ---------------------------------------------------------------------------
# Widest box per parameter.  "why" is printed into the generated header.
#
# The lower floors are not conservatism: each is the point where the engine
# stops being defined.  NFW deflection carries a 1/(ln(1+c) - c/(1+c)) factor,
# so c -> 0 is a division by zero, not merely an extreme halo; glafic's elliptic
# models are built on sqrt(1-e^2), so e -> 1 is degenerate; a Sersic with re = 0
# or n = 0 has no profile to integrate.
# ---------------------------------------------------------------------------
BOUNDS = {
    "mass":  (1e0, 1e20, "log10-sampled; spans 'component does nothing' to cluster scale"),
    "e":     (0.0, 0.95, "e>=1 calls terminator()->exit(1); 0.95 is already axis ratio 1:20"),
    "pa":    (0.0, 180.0, "one full period; PA is degenerate mod 180"),
    "re":    (0.01, 10.0, "below ~0.02 arcsec the Sersic kappa cancels to negative in both engines"),
    "n":     (0.06, 20.0, "GLADE's documented Sersic index support"),
    "c":     (0.1, 200.0, "c<=0 calls terminator()->exit(1), uncatchable from Python"),
    "rc":    (0.01, 10.0, "same cancellation floor as re"),
    "gamma": (1.05, 2.95, "glafic supports the 3D slope on (1,3) open"),
    "alpha": (0.05, 2.5, "gNFW inner slope; NFW is alpha=1"),
}
_TIED: set = set()          # names of the concentric group, set by build()
POS_HALFWIDTH_FACTOR = 3.0     # centre boxes = this x the grid half-window
SRC_HALFWIDTH = 0.5            # source position box, arcsec
SUB_HALFWIDTH = 0.1            # substructure (Ns suffix) centre box, arcsec

COMP_RE = re.compile(
    r"^\s*'(?P<name>[^']+)'\s*:\s*\(\s*(?P<idx>\d+[ls]?)\s*,\s*"
    r"'(?P<model>[^']+)'\s*,\s*(?P<rest>.*?)\s*\)\s*$")

# parameter names per model, in .dat tuple order (mirrors core.format.schema)
PARAMS = {
    "sers":  ["mass", "x", "y", "e", "pa", "re", "n"],
    "nfw":   ["mass", "x", "y", "e", "pa", "c"],
    "anfw":  ["mass", "x", "y", "e", "pa", "c"],
    "gnfw":  ["mass", "x", "y", "e", "pa", "c", "alpha"],
    "tnfw":  ["mass", "x", "y", "e", "pa", "c", "rt"],
    "hern":  ["mass", "x", "y", "e", "pa", "rb"],
    "ein":   ["mass", "x", "y", "e", "pa", "c", "alpha"],
    "king":  ["mass", "x", "y", "e", "pa", "rc", "c"],
    "point": ["mass", "x", "y"],
    "pow":   ["zs_fid", "x", "y", "e", "pa", "re", "gamma"],
}


def fnum(v: float) -> str:
    return repr(float(v))


def split_top(rest: str) -> list[str]:
    """Split a component tail on commas that are not inside braces/brackets."""
    out, depth, cur = [], 0, []
    for ch in rest:
        if ch in "{[(":
            depth += 1
        elif ch in "}])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return out


def parse_pinned(path: str) -> dict:
    scal: dict[str, str] = {}
    comps: list[dict] = []
    for line in open(path, encoding="utf-8"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = COMP_RE.match(s)
        if m:
            vals = split_top(m.group("rest"))
            comps.append({"name": m.group("name"), "idx": m.group("idx"),
                          "model": m.group("model"), "z": vals[0],
                          "vals": vals[1:]})
            continue
        if "=" in s:
            k, v = s.split("=", 1)
            scal[k.strip()] = v.strip()
    return {"scalars": scal, "components": comps}


def _seed_value(pname: str, v: float) -> float:
    """The seed value as this .dat's box expects it.

    Position angle is the only parameter whose upstream value can sit outside
    its own box legitimately: PA is degenerate modulo 180, so the searches write
    whatever branch they landed on (-45 is a real value in nfw-nfw-mi) while the
    box here is [0, 180) -- one full period, chosen so the sampler does not get
    two identical modes to walk between. Writing -45 into that box does not
    fail; the seed loader silently clips it to 0, which is a 45 degree error on
    that component and turned m22's seed from loss 148.06 into a model with no
    solution at all. Wrapping is exact, not an approximation.
    """
    if pname == "pa":
        return float(v) % 180.0
    return float(v)


def build(pinned: dict, args) -> str:
    sc, comps = pinned["scalars"], pinned["components"]

    def g(key, default):
        v = sc.get(key)
        return default if v is None else v

    xmax = abs(float(g("xmax", 1.0)))
    ymax = abs(float(g("ymax", 1.0)))
    pos_hw = POS_HALFWIDTH_FACTOR * max(xmax, ymax)
    maxlev = args.maxlev if args.maxlev is not None else float(g("maxlev", 5.0))

    # Components pinned to a common centre were tied during the search; keep
    # them tied so the model keeps its identity and the shared centre stays one
    # search dimension instead of silently becoming several.
    centres: dict[tuple[str, str], list[str]] = {}
    for c in comps:
        if c["model"] in PARAMS and "x" in PARAMS[c["model"]]:
            names = PARAMS[c["model"]]
            cx, cy = c["vals"][names.index("x")], c["vals"][names.index("y")]
            centres.setdefault((cx, cy), []).append(c["name"])
    shared = {k: v for k, v in centres.items() if len(v) > 1}
    if len(shared) > 1:                     # more than one tied group: don't guess
        shared = {}
    tied = set(next(iter(shared.values()))) if shared else set()
    tied -= args._freeze                    # a pinned centre is not a free var
    if len(tied) < 2:
        tied = set()
    global _TIED
    _TIED = tied

    L = []
    A = L.append
    A(f"# GLADE wide-prior MCMC config, generated by tools/make_wide_dat.py")
    A(f"# source: {args.source}")
    A(f"# Every optimizable parameter is opened to its widest legal box; the")
    A(f"# component list, Nl/Ns suffixes, observations and loss keys are the")
    A(f"# pinned file's, unchanged. Bound rationale:")
    for k, (lo, hi, why) in BOUNDS.items():
        A(f"#   {k:<6} [{lo:g}, {hi:g}]  {why}")
    A(f"#   x,y    +-{pos_hw:g} arcsec  ({POS_HALFWIDTH_FACTOR:g}x the grid half-window)")
    if tied:
        A(f"# Concentric group kept tied via lens_x/lens_y: {', '.join(sorted(tied))}")
    A("")

    A("# --- cosmology ---")
    for k in ("omega", "lambda_cosmo", "weos", "hubble"):
        A(f"{k} = {g(k, '')}")
    A("")
    A("# --- grid window ---")
    for k in ("xmin", "ymin", "xmax", "ymax", "pix_ext", "pix_poi"):
        A(f"{k} = {g(k, '')}")
    A(f"maxlev = {maxlev}")
    A("")
    A("# --- redshifts ---")
    A(f"source_z = {g('source_z', '')}")
    A(f"lens_z = {g('lens_z', '')}")
    A("")
    A("# --- source (wide) ---")
    sx, sy = float(g("source_x", 0.0)), float(g("source_y", 0.0))
    A(f"source_x = {{{fnum(sx - SRC_HALFWIDTH)},{fnum(sx + SRC_HALFWIDTH)}}}")
    A(f"source_y = {{{fnum(sy - SRC_HALFWIDTH)},{fnum(sy + SRC_HALFWIDTH)}}}")
    A("")
    if tied:
        k = next(iter(shared))
        A("# --- shared centre for the concentric group ---")
        A(f"lens_x = {{{fnum(float(k[0]) - pos_hw)},{fnum(float(k[0]) + pos_hw)}}}")
        A(f"lens_y = {{{fnum(float(k[1]) - pos_hw)},{fnum(float(k[1]) + pos_hw)}}}")
        A("")

    A("# --- observations (verbatim) ---")
    for k in ("obs_positions_mas_list", "obs_magnifications_list",
              "obs_mag_errors_list", "obs_pos_sigma_mas_list",
              "center_offset_x", "center_offset_y", "obs_x_flip"):
        if k in sc:
            A(f"{k} = {sc[k]}")
    A("")

    A("# --- algorithm (loss keys verbatim; MCMC keys overridden) ---")
    skip = {"OPTIMIZER", "DE_MAXITER", "DE_POPSIZE", "DE_SEED", "DE_POLISH",
            "DE_WORKERS", "DE_ATOL", "DE_TOL", "EARLY_STOPPING",
            "EARLY_STOP_PATIENCE", "Draw_Graph", "draw_interval",
            "COMPARE_GRAPH", "glafic_verified", "OUTPUT_PREFIX",
            "MCMC_ENABLED", "MCMC_NWALKERS", "MCMC_NSTEPS", "MCMC_BURNIN",
            "MCMC_THIN", "MCMC_PERTURBATION", "MCMC_PROGRESS", "MCMC_WORKERS",
            "gpu_precision", "maxlev"}
    grid_cos = {"omega", "lambda_cosmo", "weos", "hubble", "xmin", "ymin",
                "xmax", "ymax", "pix_ext", "pix_poi", "source_z", "lens_z",
                "source_x", "source_y", "lens_x", "lens_y"}
    obs_keys = {"obs_positions_mas_list", "obs_magnifications_list",
                "obs_mag_errors_list", "obs_pos_sigma_mas_list",
                "center_offset_x", "center_offset_y", "obs_x_flip"}
    for k, v in sc.items():
        if k in skip or k in grid_cos or k in obs_keys:
            continue
        A(f"{k} = {v}")
    if "auto_check" not in sc:
        A(f"auto_check = {args.auto_check}   # absent upstream; "
          f"omitting the key would silently enable the micro-image audit")
    A(f"OUTPUT_PREFIX = '{args.prefix}'")
    A("MCMC_ENABLED = True")
    A(f"MCMC_NWALKERS = {args.walkers}")
    A(f"MCMC_NSTEPS = {args.steps}")
    A(f"MCMC_BURNIN = {args.burnin}")
    A(f"MCMC_THIN = {args.thin}")
    A(f"MCMC_PERTURBATION = {args.perturbation}")
    A(f"MCMC_WORKERS = {args.workers}")
    A("MCMC_PROGRESS = False")
    A("")

    A("# --- components (ranges widened, structure preserved) ---")
    for c in comps:
        # The Nl/Ns suffix is the normal classifier, but not every pinned file
        # carries it (m21's has only '3l'), so an explicit list wins over it.
        frozen = (c["name"] in args._freeze
                  or (args.freeze_lens and c["idx"].endswith("l")))
        model, names = c["model"], PARAMS.get(c["model"])
        if names is None:
            print(f"[warn] unknown model '{model}' for '{c['name']}' -- "
                  f"emitted unchanged", file=sys.stderr)
            A(f"'{c['name']}': ({c['idx']}, '{model}', {c['z']}, "
              f"{', '.join(c['vals'])})")
            continue
        out = []
        for i, pname in enumerate(names):
            if i >= len(c["vals"]):
                break
            raw = c["vals"][i]
            if frozen:
                out.append(raw)
            elif pname in ("x", "y"):
                if c["name"] in tied:
                    out.append("lens_x" if pname == "x" else "lens_y")
                else:
                    v = float(raw)
                    # Substructure (Ns suffix) keeps a tight box on its own
                    # centre. Give several identical nfw components overlapping
                    # centre boxes and the posterior becomes invariant under
                    # relabelling them -- 4! = 24 identical modes that emcee's
                    # stretch move cannot mix between, so the chain looks
                    # multimodal for a purely combinatorial reason.
                    is_sub = c["name"] in args._anchor or c["idx"].endswith("s")
                    hw = SUB_HALFWIDTH if is_sub else pos_hw
                    out.append(f"{{{fnum(v - hw)},{fnum(v + hw)}}}")
            elif frozen:
                out.append(raw)
            elif pname in BOUNDS:
                lo, hi, _ = BOUNDS[pname]
                out.append(f"{{{lo:g},{hi:g}}}")
            else:                                   # no rule: leave pinned
                out.append(raw)
        A(f"'{c['name']}': ({c['idx']}, '{model}', {c['z']}, {', '.join(out)})")
    A("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="a run directory holding glade_output_*.dat")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--maxlev", type=float, default=None,
                    help="override maxlev (default: keep the pinned value)")
    ap.add_argument("--walkers", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--burnin", type=int, default=0,
                    help="0: keep every step; burn-in is chosen after tau is known")
    ap.add_argument("--thin", type=int, default=1)
    ap.add_argument("--perturbation", type=float, default=1e-3,
                    help="init ball = this x the (now very wide) prior width")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--freeze-lens", action="store_true",
                    help="keep Nl (lens) components at their pinned values and "
                         "fit only the Ns substructure -- required for models "
                         "whose point is a frozen macro")
    ap.add_argument("--freeze", default="",
                    help="comma-separated component names to hold at their "
                         "pinned values (use when the file lacks Nl suffixes)")
    ap.add_argument("--anchor", default="",
                    help="comma-separated component names to treat as "
                         "substructure: a tight centre box, so identical "
                         "components cannot swap labels")
    ap.add_argument("--auto-check", type=float, default=0.0,
                    help="written only when the pinned file has no auto_check "
                         "line (the key defaults to ON when absent)")
    args = ap.parse_args()
    args._freeze = {n.strip() for n in args.freeze.split(",") if n.strip()}
    args._anchor = {n.strip() for n in args.anchor.split(",") if n.strip()}

    if os.path.isdir(args.run_dir):
        cands = [f for f in os.listdir(args.run_dir)
                 if f.startswith("glade_output_") and f.endswith(".dat")]
        if not cands:
            print(f"no glade_output_*.dat in {args.run_dir}", file=sys.stderr)
            return 2
        src = os.path.join(args.run_dir, sorted(cands)[0])
    else:
        src = args.run_dir
    args.source = src
    args.prefix = args.prefix or os.path.basename(args.out).rsplit(".", 1)[0]

    pinned = parse_pinned(src)
    if not pinned["components"]:
        print(f"no components parsed from {src}", file=sys.stderr)
        return 2
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(build(pinned, args))

    # Emit the seed alongside. Tying two components renames their centre to
    # lens_x/lens_y, which the run's own best_params.txt (written before the
    # tie existed) does not contain -- so derive the seed here, where the tie
    # is known, instead of name-matching against a file that predates it.
    seed_path = os.path.splitext(args.out)[0] + ".seed"
    with open(seed_path, "w", encoding="utf-8") as fh:
        fh.write(f"# seed for {os.path.basename(args.out)}, from {src}\n")
        for k in ("source_x", "source_y"):
            if k in pinned["scalars"]:
                fh.write(f"{k} = {float(pinned['scalars'][k]):.12g}\n")
        for c in pinned["components"]:
            names = PARAMS.get(c["model"])
            if not names:
                continue
            for i, pname in enumerate(names):
                if i < len(c["vals"]):
                    fh.write(f"{c['name']}.{pname} = "
                             f"{_seed_value(pname, float(c['vals'][i])):.12g}\n")
        if _TIED:
            first = sorted(_TIED)[0]
            c = next(x for x in pinned["components"] if x["name"] == first)
            names = PARAMS[c["model"]]
            fh.write(f"lens_x = {float(c['vals'][names.index('x')]):.12g}\n")
            fh.write(f"lens_y = {float(c['vals'][names.index('y')]):.12g}\n")

    print(f"{src}  ->  {args.out}  ({len(pinned['components'])} components)")
    print(f"{' ' * len(src)}  ->  {seed_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
