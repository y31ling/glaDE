"""Template snippets for the Editor's Template panel.

Lens / sub-structure / extend snippets are generated from ``core.format.schema``
so they always match the supported models and parameter order. ``$float`` /
``$int`` / ``$str`` mark positions the user fills; ``$float{lower, upper}`` marks
an optimizable parameter and a bare value locks it. Slots the engine ignores are
emitted as a literal ``0``: optimizing one only burns a search dimension.
The component index ``N`` and name are renumbered client-side on insert.

Three things the panel cannot show inline and that matter while editing:

* append ``l`` / ``s`` to a component's index (``(1l, 'anfw', ...)``) to force
  its main-lens / sub-structure role -- ``fine_tuning`` and the micro-image
  audit read that role, and the schema category is only a default;
* a ``{lo, hi}`` on a *named* assignment (``lens_x = {-0.1, 0.1}``) is ONE
  shared search dimension across every slot that references the name;
* the cost function is a ``######`` ``Loss`` block (Settings > Cost Function),
  not a set of coefficient keys -- the algorithm snippets append the active one.
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.format import schema  # noqa: E402
from core.format import units as _units  # noqa: E402
from core.optimize import costfn as _costfn  # noqa: E402

_INPUT_DIR = os.path.join(os.environ.get(
    "GLADE_WORKSPACE", _ROOT if os.path.exists(os.path.join(_ROOT, "bootstrap_linux.sh"))
    else os.getcwd()), "InputFiles")

# V0.8: the cost function is an explicit ###### Loss block (Settings > Cost
# Function). The algorithm snippets end with the registry's active preset for
# the file's mode; the legacy LOSS_COEF_* / W_* keys are no longer emitted.
_LOSS_NOTE = ("# cost function: the ###### Loss block below (edit it in Settings > Cost\n"
              "# Function). Inside it LOSS_COEF_A/B and LOSS_PENALTY_PL are just named\n"
              "# variables, and every model parameter is readable as <name>_<param>\n"
              "# (anfw1_c, sers1_re, sers1_z, source_x, hubble, ...) -- so a prior on a\n"
              "# parameter is a term you add here. Writing those legacy keys with NO\n"
              "# Loss block still selects the historical formula (with a warning).\n")
_LOSS_NOTE_EXT = ("# cost function: the ###### Loss block below over glafic's c2calc\n"
                  "# components (edit it in Settings > Cost Function). Inside it the W_*\n"
                  "# keys are named variables and every model parameter is readable as\n"
                  "# <name>_<param>. Writing W_* with NO Loss block still selects the\n"
                  "# historical weighted sum (with a warning).\n")


def _active_loss_block(mode: str) -> str:
    """The fenced block of the registry's active preset for *mode* (built-in
    legacy formula when there is no registry)."""
    try:
        reg = _costfn.load_registry(_costfn.registry_search([_INPUT_DIR]))
        p = _costfn.active_preset(reg, mode)
    except ValueError:
        p = None
    if p is None:
        p = _costfn.find_preset(_costfn.default_registry(),
                                _costfn.DEFAULT_ACTIVE[mode])
    return _costfn.fenced_text(p["code"], "Loss")


def _with_loss(snippet: str, mode: str = "point") -> str:
    return snippet.rstrip("\n") + "\n\n" + _active_loss_block(mode)

DISPLAY_NAME = {
    "point": "point-mass", "jaffe": "p-jaffe", "sers": "Sersic", "sie": "SIE",
    "nfw": "NFW", "gnfw": "gNFW", "tnfw": "tNFW", "king": "King", "hern": "Hernquist",
    "ein": "Einasto", "pow": "power-law", "pert": "perturbation (shear)",
    "gaupot": "Gaussian", "anfw": "analytic NFW",
    # V0.6.0 brought these onto the GPU and into the panel; they were left
    # showing their raw schema keys until V0.8.
    "ahern": "analytic Hernquist", "acnfw": "cored NFW",
    "clus3": "cluster perturbation", "mpole": "multipole",
    "crline": "straight critical line", "gals": "galaxy catalogue",
    "extsersic": "Sersic (extend)", "extgauss": "Gaussian (extend)",
    "exttophat": "top-hat (extend)", "extmoffat": "Moffat (extend)",
    "extjaffe": "Jaffe (extend)",
}

CONSTANTS = """# Basic model parameters
# Cosmology. Only `hubble` can be searched ({lo,hi}); a range on omega /
# lambda_cosmo / weos is NOT a search dimension and silently falls back to the
# default. And searching hubble only does something where the loss uses time
# delays (the extended-source path): on the point-source path it is a dead
# dimension AND it drops the GPU run off the whole-population batched path.
omega = $float          # matter density Omega_m, e.g. 0.3, range (0,1)
lambda_cosmo = $float   # dark-energy density Omega_Lambda, e.g. 0.7
weos = $float           # dark-energy equation of state w, e.g. -1.0
hubble = $float         # H0 / 100, e.g. 0.7

# Grid. Always arcsec -- a UnitSetting profile does NOT relabel these.
# It must contain every observed image with room to spare: an image that falls
# outside the box is simply not found, and a short-imaged candidate is scored
# as a failure (or penalised) rather than reported as a grid problem.
xmin, ymin = $float, $float   # grid lower-left [arcsec], e.g. -1.0, -1.0
xmax, ymax = $float, $float   # grid upper-right [arcsec], e.g. 1.0, 1.0
pix_ext = $float        # extended-source pixel size [arcsec], e.g. 0.01
pix_poi = $float        # point-source pixel size [arcsec], e.g. 0.2
maxlev = $int           # max adaptive refinement level, e.g. 5. The finest
                        # cell is pix_poi / 2^(maxlev-1), so each level halves
                        # the step and quadruples the table. Two consequences:
                        #  - cost. Both engines allocate per level; a wide field
                        #    at a fine level is what forces a small chunk_size
                        #    on the GPU (and can exhaust RAM on the CPU).
                        #  - correctness. Where a perturber sits ON an image the
                        #    loss is a function of the grid and levels 4-5 can
                        #    score a fake solution; re-check such a fit at >= 6
                        #    before believing it (the micro-image audit does not
                        #    catch this -- it corrects |mu|, not the image set).
"""


def _images_data(labels: dict, unitsetting=None) -> str:
    """The observation/basic snippet, with unit comments following the active
    profile. When a non-default profile is active, a ``UnitSetting`` line is
    prepended so the inserted config actually binds the profile."""
    obs_u, src_u = labels["obs_pos"], labels["src_pos"]
    head = f"UnitSetting = '{unitsetting}'   # unit profile bound to this config\n\n" \
        if unitsetting else ""
    return (
        f"{head}"
        "source_z = $float       # source redshift, e.g. 0.4090\n"
        "lens_z = $float         # (main) lens redshift, e.g. 0.2160\n"
        f"source_x = $float{{lower, upper}}   # source x [{src_u}]: "
        "{lo,hi} optimizes, a value locks\n"
        f"source_y = $float{{lower, upper}}   # source y [{src_u}]\n"
        "\n"
        f"# observed image positions [{obs_u}] as [[x1,y1],[x2,y2],...]\n"
        "obs_positions_mas_list = [[$float, $float], [$float, $float], "
        "[$float, $float], [$float, $float]]\n"
        "obs_magnifications_list = [$float, $float, $float, $float]\n"
        "obs_mag_errors_list = [$float, $float, $float, $float]\n"
        "mag_type = 'abs'        # what the two lists above hold. 'abs' (default) =\n"
        "                        # magnifications mu. 'ratio' = flux ratios: give the\n"
        "                        # reference image the value 1 (GLADE finds it by\n"
        "                        # itself) and every image, the reference included,\n"
        "                        # an error in the same units. One free normalisation\n"
        "                        # shared by all images is then solved for every\n"
        "                        # candidate, so only the ratios matter.\n"
        f"obs_pos_sigma_mas_list = [$float, $float, $float, $float]   "
        f"# position sigmas [{obs_u}]\n"
        "\n"
        "# frame: x_engine = +-(x/1000 - center_offset_x), sign flipped when\n"
        "# obs_x_flip. The offsets are ALWAYS arcsec (no UnitSetting relabel)\n"
        "# and are subtracted, so they carry the lens centre of your astrometry.\n"
        "center_offset_x = $float    # [arcsec]\n"
        "center_offset_y = $float    # [arcsec]\n"
        "obs_x_flip = True       # True = sky convention (x increases east, so\n"
        "                        # the sign flips); False = math convention\n")


def _source_point(labels: dict) -> str:
    src_u = labels["src_pos"]
    return (
        "source_z = $float\n"
        f"source_x = $float{{lower, upper}}    # [{src_u}]; "
        "{lo,hi} to optimize, a value to lock\n"
        f"source_y = $float{{lower, upper}}    # [{src_u}]\n")


# Image-selection + audit keys shared by every point-source algorithm snippet.
_IMAGE_KEYS = """missing_img_penalty = $float # per-missing-image penalty when a candidate forms
                            # FEWER images than observed; 0 = hard-reject (default)
abs_mag = True              # compare |mu| (parity-insensitive, default); False = signed
# center_image_ignore = True  # drop the image nearest the lens centre only when
                            # its |mu| < ignore_center_mag; False = always drop
                            # the faintest at n_obs+1 (pre-V0.7.3 rule).
                            # Set False when a central image IS an observation.
# ignore_center_mag = 0.1   # |mu| threshold for the central-image drop
# ignore_global_mag = 0.0   # drop ANY image with |mu| below this (0 = off)
# auto_check = 2            # micro-image audit: True (default) = optimistic-
                            # bound gates; 2 = strict gates (audit only a
                            # candidate beating the previous generation's best
                            # with actual fixed chi2 <= 300 - much faster when
                            # every image sits in a trigger zone, e.g. king);
                            # False = no audit (fake demagnified single roots
                            # can then win)
"""

_DE_KEYS = """DE_MAXITER = $int           # e.g. 650
DE_POPSIZE = $int           # population multiplier, e.g. 64
DE_SEED = $int              # e.g. 42
EARLY_STOPPING = True
EARLY_STOP_PATIENCE = $int  # e.g. 30
# Iteration_autosave = $int # checkpoint the optimizer + write provisional
                            # results every N generations; omit = 4x per run,
                            # 0 = only at the end. Re-running the same command
                            # into the same run directory resumes it exactly.
"""

_VERIFY = """glafic_verified = True      # after the run, independently re-run the glafic binary
                            # to verify the result (figure unaffected; warns on mismatch)
"""

_DE_WORKERS = """DE_WORKERS = $int           # process pool; -1 = all CPU cores, 1 = serial.
                            # A positive count that leaves a few cores free
                            # keeps the machine usable and rarely costs much.
"""

DE_CPU = ("# Algorithm: Differential Evolution on the CPU (glafic) backend\n"
          + _LOSS_NOTE + _IMAGE_KEYS + _DE_KEYS + _VERIFY + _DE_WORKERS)

# Batched-GPU preconditions, kept in one place: they mirror
# core.optimize.batched.can_batch_gpu, whose (ok, reason) the run log prints.
_GPU_NOTE = """# Note: every deflector model in the schema has a GPU kernel (V0.6.0: 27/27,
# the file-based 'gals' included). Any optimizable model -- and an optimizable
# source position -- is then evaluated whole-population batched in one CUDA
# pass, provided the configuration stays single-plane and CPU-resolved scalars
# stay fixed: all components at lens_z, no optimizable component redshift, no
# optimizable zs_fid (p1 of pert/gaupot/pow/clus3/mpole/crline), hubble fixed.
# Otherwise the run falls back to per-candidate GPU evaluation and says so.
"""

_GPU_PRECISION = """gpu_precision = $int        # 64 = fp64 (default) | 48 = mixed (recommended:
                            # fp32 fields + fp64 Newton refine) | 32 = fp32.
                            # 48/32 mainly speed up Schramm-heavy models
                            # (sers/nfw/...) on consumer cards, where fp64 runs
                            # at 1/64 rate. Ignored by the extended-source
                            # batched path, which is always fp64.
# chunk_size = $int         # candidates evaluated per CUDA pass. Omit = automatic
                            # (halved on a CUDA out-of-memory until it fits, which
                            # costs a few probe generations). Pin it to skip that.
                            # Pure batching: it never changes a loss. Memory goes
                            # as chunk x nx x ny, nx = field / (pix_poi/2^(maxlev-1)),
                            # so a wide field at a fine maxlev needs a small chunk.
"""

DE_GPU = ("# Algorithm: Differential Evolution on the GPU (Rhongomyniad) backend\n"
          + _GPU_NOTE + _GPU_PRECISION + _LOSS_NOTE + _IMAGE_KEYS + _DE_KEYS
          + _VERIFY)

EXTEND_IMAGES = """# Extended-source (FITS) fitting. Setting extended_file switches the run to the
# extended-source path: DE drives glafic's per-pixel chi2 (c2calc) on the CPU
# backend, or a vectorised whole-population port of it on the GPU backend
# (V0.5.0; single lens plane, point constraints scored in the source plane).
extended_file = $str        # observed extended-image FITS, e.g. 'host_ER.fits'
# extend_mask_file = $str   # optional pixel mask FITS (1 = ignore pixel)
# noise_file = $str         # optional per-pixel noise FITS (else analytic, below)

# --- optional point-source (SN) constraints behind the ring ---
# constraint_file = $str    # glafic readobs_point file (x y flux pos_sig flux_err td td_err parity)
# prior_file = $str         # glafic parprior file (gauss/range priors on params)
# With NO constraint_file, GLADE writes one from the obs_* arrays above; these
# optional arrays fill its remaining columns (one entry per observed image):
# obs_td_list = [$float, $float, $float, $float]       # time delays [days]
# obs_td_err_list = [$float, $float, $float, $float]   # their 1-sigma [days]
# obs_parity_list = [$int, $int, $int, $int]           # glafic parity flag, 0 = unused

# --- glafic chi2 / noise engine settings (set_secondary) ---
chi2_splane = $int          # point chi2: 0 = image-plane, 1 = source-plane, e.g. 1
                            # (the GPU batched path needs exactly 1; any other
                            # value falls back to per-candidate evaluation)
chi2_checknimg = $int       # 1 = penalise wrong image count, e.g. 1
chi2_usemag = $int          # flux chi2: 0 = use flux, -1 = use |mag|, e.g. -1
obs_gain = $float           # detector gain [e-/ADU], e.g. 1.6
obs_ncomb = $int            # number of combined frames, e.g. 1
obs_readnoise = $float      # read noise [e-], e.g. 3.08
flag_extnorm = $int         # source norm: 0 = peak brightness, 1 = total flux, e.g. 0
# Accepted and forwarded, but inert on this path: GLADE's optimizers call
# c2calc directly and never enter glafic's own amoeba. They matter only for the
# glafic/amoeba backend and for a config translated to a native .input.
# chi2_restart = $int       # amoeba restarts; 0 = none (default), <0 = until
                            # converged (capped at chi2_restart_max = 1000)
# ran_seed = $int           # glafic RNG seed
"""

_EXTEND_HEAD = """# The loss combines glafic's c2calc components (pos, flux, td, prior_pt, pixel,
# prior_ext, prior_lens, penalty); with unit weights it is exactly c2calc.
"""

_EXTEND_TAIL = """missing_img_penalty = $float # per-missing-image penalty when the SN forms FEWER
                            # images than observed; 0 = glafic's flat reject (default)
DE_MAXITER = $int           # e.g. 400
DE_POPSIZE = $int           # population multiplier, e.g. 32
DE_SEED = $int              # e.g. 42
EARLY_STOPPING = True
EARLY_STOP_PATIENCE = $int  # e.g. 30
# Iteration_autosave = $int # checkpoint the optimizer + write provisional
                            # results every N generations; omit = 4x per run,
                            # 0 = only at the end. Re-running the same command
                            # into the same run directory resumes it exactly.
glafic_verified = True      # after the run, independently re-check with the glafic binary
"""

DE_EXTEND = ("# Algorithm: Differential Evolution for an extended-source run on the CPU\n"
             "# (glafic) backend.\n" + _EXTEND_HEAD + _LOSS_NOTE_EXT + _EXTEND_TAIL
             + _DE_WORKERS)

DE_EXTEND_GPU = (
    "# Algorithm: Differential Evolution for an extended-source run on the GPU\n"
    "# (Rhongomyniad) backend: deflection table, ray-shoot, surface brightness\n"
    "# and pixel chi2 run batched over the whole DE population.\n"
    "# Scope: single lens plane, no optimizable component redshift, and point\n"
    "# constraints (if any) scored in the source plane (chi2_splane = 1).\n"
    "# Otherwise it falls back to per-candidate GPU evaluation and says so.\n"
    "# hubble MAY be searched here -- distances are h-independent in glafic's\n"
    "# Mpc/h convention, so only the time-delay factor rescales.\n"
    + _EXTEND_HEAD + _LOSS_NOTE_EXT + _EXTEND_TAIL
    + "# chunk_size = $int         # candidates per CUDA pass; omit = automatic\n"
      "                            # (halved on CUDA OOM). gpu_precision does NOT\n"
      "                            # apply here: this path is always fp64.\n")

# --- BIPOP-CMA-ES / jSO algorithm snippets (V0.7) ------------------------- #
# The OPTIMIZER key selects the point-source algorithm; the commented keys below
# tune it (0 = auto where noted). Uncommented loss/verify keys are shared with DE.
_ALGO_TAIL = _LOSS_NOTE + _IMAGE_KEYS + _VERIFY

CMAES_KEYS = """OPTIMIZER = 'BIPOP-CMA-ES'
# CMAES_MAXEVALS = $int    # total evaluation budget; 0 = auto (10000 * ndim)
# CMAES_SIGMA0 = $float    # initial step in normalized [0,1] coords (default 0.3)
# CMAES_POPSIZE = $int     # base population lambda; 0 = auto (4 + floor(3 ln n))
# CMAES_RESTARTS = $int    # BIPOP large-restart limit (default 9)
# CMAES_TOLFUN = $float    # stop tolerance on f (default 1e-10)
# CMAES_TOLX = $float      # stop tolerance on x, relative to sigma0 (default 1e-12)
# CMAES_SEED = $int        # RNG seed (default 42; falls back to DE_SEED)
# CMAES_WORKERS = $int     # process pool; 1 = serial, -1 = all cores (default DE_WORKERS)
# Iteration_autosave = $int  # checkpoint the optimizer + write provisional
                            # results every N BASE-population generations
                            # (N * lambda_def evaluations, so a doubled-lambda
                            # restart keeps the same cadence); omit = 4x per
                            # run, 0 = only at the end. Re-running the same
                            # command into the same run directory resumes it
                            # exactly.
#
# Termination on the incumbent. TOLFUN/TOLX above are Hansen's per-run criteria
# -- they end the CURRENT restart and hand the budget to the next one. These two
# end the WHOLE search, so they are what "stop the job" means:
# CMAES_STOP_AT_LOSS = $float  # stop as soon as the best loss is <= this.
                            # Omit = off (0 is a valid target, so there is no
                            # "0 = disabled" here). Under fine_tuning it applies
                            # to EVERY round -- check it against each round's
                            # own Loss_N scale before setting it.
# CMAES_EARLY_STOPPING = True  # DOESN'T WORK, please use CMAES_STOP_AT_LOSS
                            # instead. DE's patience counter watches the
                            # best-so-far, but after every BIPOP restart the
                            # best-so-far is frozen BY CONSTRUCTION for hundreds
                            # to thousands of generations while the fresh random
                            # start catches up (measured: 810+ generations on a
                            # 20-dim fit). So the counter reads "no progress"
                            # exactly when BIPOP is doing its most useful work,
                            # and no patience value fixes that -- the criterion
                            # is watching the wrong quantity. Kept, off by
                            # default, only for a single-restart search.
# CMAES_EARLY_STOP_PATIENCE = $int  # consecutive stalled generations; with
# CMAES_ATOL = $float       # absolute and
# CMAES_TOL = $float        # relative improvement tolerances. Default to
                            # EARLY_STOP_PATIENCE / DE_ATOL / DE_TOL. Never
                            # switched on by EARLY_STOPPING alone.
"""

JSO_KEYS = """OPTIMIZER = 'jSO'
# JSO_MAXEVALS = $int      # total evaluation budget; 0 = auto (10000 * ndim)
# JSO_NP_INIT = $int       # initial population; 0 = auto (round(25 ln(D) sqrt(D)))
# JSO_NP_MIN = $int        # minimum population under linear reduction (default 4)
# JSO_H = $int             # historical memory size for F/CR (default 5)
# JSO_ARC_RATE = $float    # external-archive size factor (default 1.0)
# JSO_PBEST_MAX = $float   # top fraction for current-to-pBest (default 0.25)
# JSO_SEED = $int          # RNG seed (default 42; falls back to DE_SEED)
# JSO_WORKERS = $int       # process pool; 1 = serial, -1 = all cores (default DE_WORKERS)
# Iteration_autosave = $int  # checkpoint the optimizer + write provisional
                            # results every N INITIAL-population generations
                            # (N * NP_init evaluations); omit = 4x per run,
                            # 0 = only at the end. Re-running the same command
                            # into the same run directory resumes it exactly.
"""

CMAES_CPU = ("# Algorithm: BIPOP-CMA-ES on the CPU (glafic) backend.\n"
             + CMAES_KEYS + _ALGO_TAIL)
CMAES_GPU = ("# Algorithm: BIPOP-CMA-ES on the GPU (Rhongomyniad) backend.\n"
             + _GPU_NOTE + CMAES_KEYS + _GPU_PRECISION + _ALGO_TAIL)
JSO_CPU = ("# Algorithm: jSO on the CPU (glafic) backend.\n"
           + JSO_KEYS + _ALGO_TAIL)
JSO_GPU = ("# Algorithm: jSO on the GPU (Rhongomyniad) backend.\n"
           + _GPU_NOTE + JSO_KEYS + _GPU_PRECISION + _ALGO_TAIL)

FINE_TUNING = """# Fine-tuning: staged macro -> substructure -> joint-polish pipeline.
# Round 1 removes the substructure and fits the macro (main lens + source);
# the top_k diverse basins seed chains. Round 2 freezes each chain's macro and
# fits only the substructure: mode = 1 fits all substructures together in one
# joint search; mode = 2 fits each substructure ALONE (macro + that one
# component, the others removed), one solo run after another, then re-assembles
# the solo bests into one combined model whose score is the chain's round-2
# loss. Round 3 prunes chains >10x worse than the best,
# then re-opens EVERY deflector/source parameter (fixed or {lo,hi} alike) in a
# value*(1 +- perturb) box and polishes. mode = 0 turns the whole pipeline off
# (a plain single-stage run). Needs >=1 main-lens AND >=1
# substructure component (use 'Nl'/'Ns' index suffixes to disambiguate);
# algoN = 'DE' | 'BIPOP-CMA-ES' | 'jSO' (amoeba unsupported). Each round's
# cost function is its Loss_N block (Settings > Cost Function, "Apply as"
# Loss_1 / Loss_2 / Loss_3); a round without one uses the file's Loss block.
# Falls back to a normal run (with a warning) when a precondition fails (mode
# 2 also needs each substructure-shared {lo,hi} variable confined to ONE
# component). True/False = 1/0. See SPEC.md.
#              mode   algo1  algo2  algo3  perturb
fine_tuning = (1,     'DE',  'DE',  'DE',  0.01)
fine_tuning_top_k = $int      # diverse round-1 basins kept as chains, e.g. 3
fine_tuning_diversity = $float # min normalized L-inf distance between basins, e.g. 0.1
#
# Example round-1 (macro-only) cost function: no magnification term, plus the
# |mu| headroom prior so the macro under-predicts and leaves the boost to the
# substructure (mag_trend_raw = sum max(0, |mu_pred| - |mu_obs|)).
######
Loss_1 = 4 * chi2_pos + 1.0 * mag_trend_raw
######
#
# Legacy forms are still accepted: the 11-tuple (mode, algo1, A1, B1, algo2,
# A2, B2, algo3, perturb, A3, B3) whose AN/BN set LOSS_COEF_A/B for that round
# (they only matter for the legacy formula / a Loss block that reads them),
# and the 14-tuple with a per-round mag_trend_coef MTn after each round's B.
"""

MCMC_GENERAL = """# MCMC sampling (emcee). The box prior is ALWAYS the DE {lower, upper} bounds
# of every optimizable parameter; mass-like dims are sampled in log10 space.
# Inside the box the sampler targets exp(-Loss/2), so any extra prior is a term
# you add to the ###### Loss block: `Loss += w * anfw1_c**2` weights the sample
# by exp(-w * anfw1_c**2 / 2), a zero-centred Gaussian of sigma = 1/sqrt(w)
# pulling the concentration down.
# Set MCMC_ENABLED = True to also run MCMC after a DE-CPU / DE-GPU run.
# (The FindImage 'MCMC' / 'MCMC-GPU' modes run MCMC directly with NO DE,
#  ignoring this flag.)
# Every step is flushed to mcmc_chain.h5 in the run directory, so a killed run
# loses nothing. Re-running the same command into the same run directory (or the
# WebUI's Resume button) picks the chain up where it stopped, and refuses to
# resume when the prior, backend or loss changed since it was written.
MCMC_ENABLED = True
MCMC_NWALKERS = $int        # e.g. 32 (auto-raised to >= 2*ndim+2). Left unset on
                            # a batched MCMC-GPU run of the analytic point-mass
                            # pipeline it auto-raises to 1024 (~100x vs ~2.6x at
                            # 32); on the general tensor-kernel path the GPU
                            # saturates at chunk_size, so set it yourself there.
MCMC_NSTEPS = $int          # e.g. 2000
MCMC_BURNIN = $int          # steps discarded before thinning, e.g. 300
MCMC_THIN = $int            # e.g. 2
MCMC_PERTURBATION = $float  # walker init spread (fraction of bound width), e.g. 0.01.
                            # Too small is the classic failure: the ensemble
                            # never leaves its starting basin and reports a
                            # confident wrong answer.
# MCMC_MOVES = 'de'         # 'stretch' (emcee default) or 'de'. StretchMove's
                            # acceptance falls as ~1.32/sqrt(ndim), so past ~20
                            # dimensions it mixes poorly; 'de' measured 1.7-2.1x
                            # more effective samples per step at ndim 20-26.
# MCMC_INIT_COV = $str      # path to an existing chain (.h5) whose sample
                            # covariance seeds the walkers -- an isotropic ball
                            # has to inflate into every correlated direction one
                            # stretch at a time, which is what dominates burn-in.
MCMC_WORKERS = $int         # default 1; -1 = all CPU cores, only in a foreground terminal (ignored on the vectorized GPU path)
MCMC_PROGRESS = True
# Iteration_autosave = $int # write a provisional mcmc_summary.txt + corner and
                            # trace figures every N steps (the chain itself is
                            # flushed every step regardless); omit = 4x per run,
                            # 0 = off.
"""

FIGURES = """# Iteration figures. The final result triptych, the corner plot and the
# verification figures are always written; these two only control the
# per-iteration animation frames (runs/<job>/iterations/iteration_NNNN.png).
Draw_Graph = 1              # 1 = render iteration frames, 0 = off (default 1)
draw_interval = $int        # render every N iterations, e.g. 5
# OUTPUT_PREFIX = $str      # prefix for glafic's own output files; used when
                            # the config is translated to a .input. glafic
                            # stores the whole path in a 100-char C buffer, so
                            # keep it short.
"""


def _sub_unit_labels(text: str, labels: dict) -> str:
    """Rewrite the engine-default unit tags in a schema description to the active
    profile's labels: ``[h^-1 Msun]`` -> the mass label, ``[arcsec]`` -> the
    component-position label. Fixed-unit tags ([km/s], [deg]) are left untouched.
    A no-op under the default profile."""
    return (text.replace("[h^-1 Msun]", f"[{labels['mass']}]")
                .replace("[arcsec]", f"[{labels['comp_pos']}]"))


#: One extra line for models the parameter list alone does not explain.
_MODEL_NOTES = {
    "gals": ("sums a pseudo-Jaffe per catalogue row; the catalogue is glafic's "
             "galfile (default 'galfile.dat', rows `x y L [e pa]`) read from "
             "the run directory -- there is no .dat key for its path yet"),
    "crline": "not a mass profile: it imposes a straight critical line",
    "clus3": "third-order (cluster-scale) external perturbation",
    "mpole": "multipole perturbation of order m",
    "acnfw": "cored NFW (CSE expansion); b = core/rs, strictly in [0, 100)",
}


def _component_snippet(key: str, labels: dict) -> str:
    spec = schema.model(key)
    if spec is None:
        return ""
    is_extend = spec.category == schema.EXTEND_CATEGORY
    z_tok = "source_z" if is_extend else "lens_z"
    # A slot the engine ignores gets a literal 0: writing {lo,hi} there would
    # add a search dimension that cannot move the loss.
    params = ", ".join("0" if p.name.startswith("_") else "$float{lower, upper}"
                       for p in spec.params)
    line = f"'{key}1': (1, '{key}', {z_tok}, {params})"
    desc = "; ".join(f"{p.name}: {p.desc}" for p in spec.params if p.desc)
    desc = _sub_unit_labels(desc, labels)
    if is_extend:
        note = "  # extended source; requires extended_file (CPU or GPU)"
    else:
        note = "  # GPU-supported" if spec.gpu else "  # CPU/Glafic only"
    out = f"{line}{note}\n"
    if desc:
        out += f"#   {desc}\n"
    if not is_extend:
        role = ("sub-structure (index suffix 1l forces main lens)"
                if spec.category == "substructure"
                else "main lens (index suffix 1s forces sub-structure)")
        out += f"#   role: {role}\n"
    if spec.params and spec.params[0].name == "zs_fid":
        out += ("#   p1 is a fiducial source redshift: keep it FIXED or the GPU "
                "run leaves the batched path\n")
    if key in _MODEL_NOTES:
        out += f"#   {_MODEL_NOTES[key]}\n"
    if spec.uncertain:
        out += "#   (parameter labels are best-effort; verify order vs glafic docs)\n"
    return out


# main-lens model keys vs sub-structure model keys, by schema category.
# The `*pot` variants (serspot, nfwpot, ...) are deliberately not offered: they
# are glafic's potential-defined twins of models already in the list, and the
# parser accepts them in a hand-written .dat either way.
def _keys(category: str) -> list:
    order = ["sers", "sie", "pow", "hern", "ein", "pert", "gaupot",
             "point", "nfw", "gnfw", "tnfw", "anfw", "king", "jaffe"]
    keys = [k for k in order if schema.model(k) and schema.model(k).category == category]
    # append any others not in the explicit order
    for k, m in schema.MODELS.items():
        if m.category == category and k not in keys and not k.endswith("pot"):
            keys.append(k)
    return keys


def _resolve_units(units):
    """Normalize the ``template_tree`` ``units`` argument (a units dict, a profile
    name, or None) into ``(units_dict_or_None, profile_name_or_None)``."""
    profile_name = None
    if isinstance(units, str):
        profile_name = units if units.strip() not in ("", "default") else None
        if profile_name:
            resolved, _issues = _units.resolve_profile(profile_name, [_INPUT_DIR])
            units = resolved
        else:
            units = None
    if isinstance(units, dict):
        path = units.get("__path__")
        if path and profile_name is None:
            base = os.path.basename(path)
            if base.endswith(_units.PROFILE_SUFFIX):
                profile_name = base[:-len(_units.PROFILE_SUFFIX)]
    else:
        units = None
    return units, profile_name


def template_tree(units=None) -> list:
    """Editor Template-panel tree. ``units`` may be a units dict, a unit-profile
    name, or None (engine defaults); template comments render in the active
    profile's units, and the observation snippet binds a non-default profile via
    a ``UnitSetting`` line. Algorithm snippets end with the active cost-function
    preset as a ###### Loss block (V0.8)."""
    units, profile_name = _resolve_units(units)
    labels = _units.unit_labels(units)
    unitsetting = profile_name if not _units.is_default(units) else None
    pt, ext = "point", "extend"

    def comp_nodes(category):
        return [{"name": DISPLAY_NAME.get(k, k), "key": k,
                 "snippet": _component_snippet(k, labels)} for k in _keys(category)]

    extend_nodes = [{"name": DISPLAY_NAME.get(k, k), "key": k,
                     "snippet": _component_snippet(k, labels)}
                    for k in _keys(schema.EXTEND_CATEGORY)]

    return [
        {"name": "OBS DATA", "children": [
            {"name": "Images Data", "snippet": _images_data(labels, unitsetting)},
            {"name": "Constants", "snippet": CONSTANTS},
            {"name": "Extend_images", "snippet": EXTEND_IMAGES},
        ]},
        {"name": "Source", "children": [
            {"name": "point", "snippet": _source_point(labels)},
            {"name": "gauss", "snippet": "", "disabled": True},
            {"name": "tophat", "snippet": "", "disabled": True},
        ]},
        {"name": "Lens", "children": comp_nodes("lens")},
        {"name": "Sub-structure", "children": comp_nodes("substructure")},
        {"name": "Extend Source", "children": extend_nodes},
        {"name": "Algorithm parameters", "children": [
            {"name": "Auto FIT", "snippet": (
                "# Select the device, algorithm and population from the model.\n"
                "# Mark a macro component with Nl and a subhalo with Ns.\n"
                "OPTIMIZER = 'auto'\n"
                "# CMAES_SEED = 42\n"
                "# CMAES_MAXEVALS = 8000  # optional global evaluation cap\n"
                "# CMAES_STOP_AT_LOSS = 10  # optional fit target\n")},
            {"name": "CPU-glafic", "children": [
                {"name": "DE", "snippet": _with_loss(DE_CPU, pt)},
                {"name": "DE-extend", "snippet": _with_loss(DE_EXTEND, ext)},
                {"name": "BIPOP-CMA-ES", "snippet": _with_loss(CMAES_CPU, pt)},
                {"name": "jSO", "snippet": _with_loss(JSO_CPU, pt)},
            ]},
            {"name": "GPU-rhongomyniad", "children": [
                {"name": "DE", "snippet": _with_loss(DE_GPU, pt)},
                {"name": "DE-extend", "snippet": _with_loss(DE_EXTEND_GPU, ext)},
                {"name": "BIPOP-CMA-ES", "snippet": _with_loss(CMAES_GPU, pt)},
                {"name": "jSO", "snippet": _with_loss(JSO_GPU, pt)},
            ]},
            {"name": "Fine-tuning (staged)", "snippet": FINE_TUNING},
            {"name": "Figures & output", "snippet": FIGURES},
        ]},
        {"name": "MCMC", "children": [
            {"name": "MCMC-GeneralConfig", "snippet": MCMC_GENERAL},
        ]},
    ]
