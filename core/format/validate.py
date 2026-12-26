"""Semantic validation of a merged :class:`GladeConfig`.

Returns a list of :class:`Issue`; the caller decides whether any ``ERROR`` blocks
the run. Backend-capability checks only apply when a backend is given.
"""
from __future__ import annotations

import math
from typing import Optional

from . import schema
from .config import GladeConfig
from .diagnostics import ERROR, WARNING, Issue
from .values import Bounds, CodeBlock, Component, Fixed, Ref, SharedBounds, Unfilled


def _check_unfilled_scalars(cfg: GladeConfig, issues: list[Issue]) -> None:
    """Flag placeholders and unresolved references, including ones nested inside
    list values such as the observation arrays."""

    def scan(val, name, depth=0):
        if isinstance(val, Unfilled):
            where = f"'{name}'" if depth == 0 else f"an element of '{name}'"
            issues.append(Issue(
                ERROR, "unfilled",
                f"{where} is still a placeholder ({val}); fill in a value "
                f"before running", source_file=cfg.provenance.get(name)))
        elif isinstance(val, Ref):
            where = f"'{name}'" if depth == 0 else f"an element of '{name}'"
            if isinstance(cfg.get(val.name), Bounds):
                msg = (f"{where} references '{val.name}', a {{lo, hi}} "
                       f"variable; optimizable variables can only be "
                       f"referenced from component tuples")
            else:
                msg = f"{where} references unknown name '{val.name}'"
            issues.append(Issue(
                ERROR, "unresolved_ref", msg,
                source_file=cfg.provenance.get(name)))
        elif isinstance(val, (list, tuple)):
            for v in val:
                scan(v, name, depth + 1)

    for name, val in cfg.all_scalars().items():
        scan(val, name)
        if name in schema.DEPRECATED_KEYS:
            issues.append(Issue(
                WARNING, "deprecated",
                f"'{name}' was removed in V0.4.1 and is ignored; the MCMC prior is "
                f"always the DE {{lower, upper}} bounds",
                source_file=cfg.provenance.get(name)))


def _check_user_vars(cfg: GladeConfig, issues: list[Issue]) -> None:
    """A shared {lo, hi} variable is ONE search dimension: it must be used
    either only in mass-like (log10-searched) parameter slots or only in
    linear ones — a mixed usage cannot have a single consistent search space."""
    usage: dict[str, set[bool]] = {}
    for comp in cfg.components:
        spec = schema.model(comp.type)
        if isinstance(comp.z, SharedBounds):
            usage.setdefault(comp.z.name, set()).add(False)
        for j, p in enumerate(comp.params):
            if not isinstance(p, SharedBounds):
                continue
            is_mass = bool(spec and j < len(spec.params) and spec.params[j].is_mass)
            usage.setdefault(p.name, set()).add(is_mass)
    for name, kinds in usage.items():
        if len(kinds) > 1:
            issues.append(Issue(
                ERROR, "var_mixed_usage",
                f"variable '{name}' is referenced by both mass-like "
                f"(log10-searched) and linear parameters; one shared variable "
                f"cannot serve both — define two variables"))

    # a {lo, hi} variable defined but never referenced is inert: it gets no
    # search dimension and never appears in the fit output — warn loudly
    # (it is most likely a typo in either the definition or the references).
    defined = {n for n, v in cfg.other.items() if isinstance(v, Bounds)}
    for name in sorted(defined - set(usage)):
        issues.append(Issue(
            WARNING, "var_unused",
            f"variable '{name}' = {{lo, hi}} is defined but never referenced "
            f"by a component; it is ignored (no search dimension)",
            source_file=cfg.provenance.get(name)))


def _check_zero_width(cfg: GladeConfig, issues: list[Issue]) -> None:
    """A ``{v, v}`` box is NOT a lock. The optimizers normalise every
    dimension to [0, 1] by its width and fall back to a width of 1 search
    unit when lo == hi (``core.optimize.cmaes.run_cmaes``: ``span =
    np.where(ub > lb, ub - lb, 1.0)``), so such a parameter is searched over
    ``[v, v + 1]`` -- a full dex for a mass -- and the start point moves off
    the intended value. Refuse it and point at the bare-value form."""

    def flag(name: str, val, source_file=None, lineno=None) -> None:
        if (isinstance(val, Bounds) and not isinstance(val, SharedBounds)
                and val.lo == val.hi):
            issues.append(Issue(
                ERROR, "zero_width_bounds",
                f"{name} = {{{val.lo!r}, {val.hi!r}}} has zero width; this is not a "
                f"lock -- the optimizers would search [{val.lo!r}, {val.lo!r} + 1 "
                f"search unit] (a full dex for a mass). Write the bare value "
                f"{val.lo!r} to lock it, or give the box a real width",
                source_file=source_file, lineno=lineno))

    for sec in ("source", "cosmology", "other"):
        for name, val in getattr(cfg, sec).items():
            flag(f"'{name}'", val, source_file=cfg.provenance.get(name))
    for comp in cfg.components:
        spec = schema.model(comp.type)
        flag(f"component '{comp.name}' redshift", comp.z,
             source_file=comp.source_file, lineno=comp.lineno)
        for j, p in enumerate(comp.params):
            pname = spec.params[j].name if (spec and j < len(spec.params)) else f"p{j + 1}"
            flag(f"component '{comp.name}' parameter '{pname}'", p,
                 source_file=comp.source_file, lineno=comp.lineno)


def _check_loss_blocks(cfg: GladeConfig, issues: list[Issue]) -> None:
    """V0.8 ``Loss`` / ``Loss_n`` values must be fenced blocks that compile
    and evaluate on synthetic data; a round block without fine_tuning warns."""
    present = [k for k in schema.LOSS_BLOCK_KEYS if cfg.algorithm.get(k) is not None]
    if not present:
        return
    from ..optimize import costfn
    mode = "extend" if is_extend_mode(cfg) else "point"
    pos = cfg.obs.get("obs_positions_mas_list")
    n_img = len(pos) if isinstance(pos, (list, tuple)) and pos else 4
    ft = cfg.algorithm.get("fine_tuning")
    ft_present = ft is not None and ft is not False and ft != 0
    # the file's model-parameter variables (anfw1_c, source_x, ...), so a
    # block that prices a parameter validates against THIS file's names
    model = costfn.config_model(cfg)
    for key in present:
        v = cfg.algorithm[key]
        src = cfg.provenance.get(key)
        if not isinstance(v, CodeBlock):
            hint = (" — if this was one of your own variables in an older "
                    ".dat, rename it: Loss / Loss_1 / Loss_2 / Loss_3 are "
                    "reserved since V0.8")
            issues.append(Issue(
                ERROR, "bad_loss",
                f"{key} = {v!r}: the cost function must be a ###### fenced "
                f"Python block assigning {key} (Settings > Cost Function in "
                f"the WebUI)" + hint, source_file=src))
            continue
        try:
            costfn.dry_run(v, mode, n_img, model=model)
        except costfn.LossEvalError as exc:
            where = f" (block line {exc.line})" if exc.line else ""
            lineno = (v.lineno + exc.line) if (v.lineno and exc.line) else v.lineno
            issues.append(Issue(
                ERROR, "bad_loss", f"{key} block{where}: {exc}",
                source_file=src, lineno=lineno))
        if key != "Loss" and not ft_present:
            issues.append(Issue(
                WARNING, "loss_round_unused",
                f"{key} defines a fine_tuning round-{key[-1]} cost function "
                f"but there is no fine_tuning key; it has no effect",
                source_file=src, lineno=v.lineno))


def is_extend_mode(cfg: GladeConfig) -> bool:
    """An extended-source run: a FITS is given or any component is an extend model."""
    if cfg.obs.get("extended_file") is not None:
        return True
    return any(schema.is_extend_model(c.type) for c in cfg.components)


def _check_obs(cfg: GladeConfig, issues: list[Issue]) -> None:
    extend = is_extend_mode(cfg)

    if extend:
        # Extended-source mode: the FITS is the primary constraint and is
        # required; the four point arrays are optional (point constraints may be
        # absent, in glade arrays, or in a glafic constraint_file).
        if cfg.obs.get("extended_file") is None:
            issues.append(Issue(
                ERROR, "missing_extended_file",
                "extended-source components are present but 'extended_file' "
                "(the observed FITS image) is not set"))
        elif not any(schema.is_extend_model(c.type) for c in cfg.components):
            issues.append(Issue(
                ERROR, "no_extend_component",
                "'extended_file' is set but the configuration has no extended-"
                "source component (e.g. an 'extsersic' tuple) to fit it with"))
        has_arrays = any(k in cfg.obs for k in schema.REQUIRED_OBS_KEYS)
        has_file = cfg.obs.get("constraint_file") is not None
        if has_arrays and has_file:
            issues.append(Issue(
                WARNING, "duplicate_point_obs",
                "both glade point-observation arrays and a 'constraint_file' are "
                "given; the constraint_file takes precedence"))
        if not has_arrays:
            return  # point obs via constraint_file (or none) -> array checks N/A
        # a partial set of glade point arrays would crash the constraint-file
        # writer at runtime -> require all four when any is present.
        for key in schema.REQUIRED_OBS_KEYS:
            if key not in cfg.obs:
                issues.append(Issue(
                    ERROR, "missing_obs",
                    f"point-observation array '{key}' is missing; in extend mode "
                    f"either give all four obs arrays or use a 'constraint_file'"))
    else:
        for key in schema.REQUIRED_OBS_KEYS:
            if key not in cfg.obs:
                issues.append(Issue(
                    ERROR, "missing_obs",
                    f"required observation array '{key}' is missing"))

    array_keys = schema.REQUIRED_OBS_KEYS + schema.OBS_EXTEND_ARRAY_KEYS
    arrays = {k: cfg.obs[k] for k in array_keys if k in cfg.obs}
    lengths = set()
    for k, v in arrays.items():
        if not isinstance(v, list):
            issues.append(Issue(ERROR, "obs_type",
                                f"'{k}' must be a list, got {type(v).__name__}"))
            continue
        lengths.add(len(v))
    if len(lengths) > 1:
        issues.append(Issue(
            ERROR, "obs_length",
            f"observation arrays have inconsistent lengths: "
            f"{ {k: len(v) for k, v in arrays.items() if isinstance(v, list)} }"))

    pos = arrays.get("obs_positions_mas_list")
    if isinstance(pos, list):
        for i, p in enumerate(pos):
            if not (isinstance(p, (list, tuple)) and len(p) == 2):
                issues.append(Issue(
                    ERROR, "obs_shape",
                    f"obs_positions_mas_list[{i}] must be a [x, y] pair"))
                break

    # mag_type = 'ratio': the image whose ratio is 1 is the reference -- it
    # only labels the data, but a user who knows ratio lists as "B/A +- sigma"
    # tends to give it an error of 0, which this path cannot take
    ratio_ref = None
    if (schema.normalize_mag_type(cfg.obs.get("mag_type")) == "ratio"
            and not extend):
        ratio_ref = _ratio_reference(arrays.get("obs_magnifications_list"))

    # measurement errors must be finite and strictly positive: a 0/negative or
    # non-finite position-sigma or magnification-error divides the chi2 by zero
    # (or carries a NaN), so the loss becomes inf/NaN. np.argmin then selects the
    # NaN as the "best" candidate and DE never improves -- a silent stall with no
    # diagnostic. Catch it here at load time instead.
    for key in ("obs_pos_sigma_mas_list", "obs_mag_errors_list"):
        arr = arrays.get(key)
        if not isinstance(arr, list):
            continue
        for i, v in enumerate(arr):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue  # non-numeric entries are reported by the obs_type check
            if not math.isfinite(v) or v <= 0:
                hint = ""
                if key == "obs_mag_errors_list" and i == ratio_ref:
                    hint = (" — under mag_type = 'ratio' the reference image "
                            "(ratio 1) needs its own flux error too: every "
                            "image, the reference included, is fitted with "
                            "one free normalisation")
                issues.append(Issue(
                    ERROR, "obs_error_nonpositive",
                    f"{key}[{i}] = {v} must be a finite, positive measurement "
                    f"error; a zero/negative/non-finite value makes the chi2 loss "
                    f"NaN/Inf and silently stalls the optimizer" + hint))


def _is_number(v) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v))


def _ratio_reference(mags) -> Optional[int]:
    """Index of the image whose flux ratio is 1 (see
    :func:`core.optimize.loss.ratio_reference`), ``None`` when there is none
    or the list is not all numbers."""
    if not isinstance(mags, list) or not mags or not all(_is_number(v) for v in mags):
        return None
    from ..optimize.loss import ratio_reference
    return ratio_reference(mags)


def _check_mag_type(cfg: GladeConfig, issues: list[Issue]) -> None:
    """The ``mag_type`` observation key: ``'abs'`` (default) or ``'ratio'``."""
    raw = cfg.obs.get("mag_type")
    if raw is None:
        return
    src = cfg.provenance.get("mag_type")
    mag_type = schema.normalize_mag_type(raw)
    if mag_type is None:
        hint = (" — if this was one of your own variables in an older .dat, "
                "rename it: mag_type is a reserved observation key"
                if isinstance(raw, (Bounds, int, float)) else "")
        issues.append(Issue(
            ERROR, "bad_mag_type",
            f"mag_type = {raw!r}: expected 'abs' (obs_magnifications_list "
            f"holds magnifications, the default) or 'ratio' (it holds flux "
            f"ratios, fitted with one free normalisation)" + hint,
            source_file=src))
        return
    if mag_type != "ratio":
        return

    if is_extend_mode(cfg):
        usemag = cfg.algorithm.get("chi2_usemag", 0)
        issues.append(Issue(
            WARNING, "mag_type_extend",
            f"mag_type only acts on the point-source loss; an extended-source "
            f"run scores the point-source fluxes with glafic's chi2_usemag "
            f"(here {usemag!r}): 0 = relative fluxes with a free "
            f"normalisation, the counterpart of 'ratio'; -1 = magnifications",
            source_file=src))
        return

    mags = cfg.obs.get("obs_magnifications_list")
    errs = cfg.obs.get("obs_mag_errors_list")
    if (isinstance(mags, list) and mags and all(_is_number(v) for v in mags)
            and _ratio_reference(mags) is None):
        issues.append(Issue(
            WARNING, "ratio_no_reference",
            "mag_type = 'ratio': no entry of obs_magnifications_list is 1, so "
            "no reference image was identified. The values are fitted as "
            "relative fluxes in arbitrary units — one free normalisation, so "
            "the result does not depend on it — but check the list if one "
            "image was meant to be the unit", source_file=src))
    if isinstance(errs, list) and errs and all(_is_number(v) for v in errs):
        from ..optimize.loss import UNUSED_ERR
        if sum(1 for v in errs if 0 < v < UNUSED_ERR) < 2:
            issues.append(Issue(
                WARNING, "ratio_underdetermined",
                "mag_type = 'ratio': fewer than two images have a usable flux "
                "error, so the free normalisation fits the data exactly and "
                "chi2_mag is always 0 (the fluxes constrain nothing)",
                source_file=src))

    mt = cfg.algorithm.get("mag_trend_coef")
    trend = _is_number(mt) and mt > 0
    if not trend:
        from ..optimize.costfn import referenced_names
        for key in schema.LOSS_BLOCK_KEYS:
            blk = cfg.algorithm.get(key)
            if not isinstance(blk, CodeBlock):
                continue
            try:
                trend = "mag_trend_raw" in referenced_names(blk.source)
            except SyntaxError:
                trend = False                 # reported by _check_loss_blocks
            if trend:
                break
    if trend:
        issues.append(Issue(
            WARNING, "ratio_mag_trend",
            "mag_type = 'ratio': mag_trend / mag_trend_raw compare the "
            "NORMALISED model fluxes with the ratios, and the normalisation is "
            "refitted for every candidate, so the term no longer means "
            "'leave |mu| headroom for substructure' — consider dropping it",
            source_file=src))


def _check_component(comp: Component, backend: Optional[str],
                     distinct_z: set, issues: list[Issue],
                     known_scalars: frozenset = frozenset()) -> None:
    spec = schema.model(comp.type)
    if spec is None:
        issues.append(Issue(
            ERROR, "unknown_model",
            f"component '{comp.name}' uses unknown model type '{comp.type}'",
            source_file=comp.source_file, lineno=comp.lineno))
        return

    # redshift
    if isinstance(comp.z, Unfilled):
        issues.append(Issue(ERROR, "unfilled",
                            f"component '{comp.name}' redshift z is unfilled",
                            source_file=comp.source_file, lineno=comp.lineno))
    elif isinstance(comp.z, Ref):
        # a Ref to a KNOWN scalar already got a precise merge-time error
        # (e.g. "references the optimizable scalar ..."); don't double-report
        if schema.SCALAR_ALIASES.get(comp.z.name, comp.z.name) not in known_scalars:
            issues.append(Issue(ERROR, "unresolved_ref",
                                f"component '{comp.name}' redshift references unknown "
                                f"'{comp.z.name}'",
                                source_file=comp.source_file, lineno=comp.lineno))
    elif isinstance(comp.z, Fixed):
        # extend models carry the SOURCE redshift, not a lens plane, so they
        # must not feed the multi-plane check
        if not schema.is_extend_model(comp.type):
            distinct_z.add(round(comp.z.value, 9))

    # parameter count
    n = len(comp.params)
    if n < spec.required_min:
        issues.append(Issue(
            ERROR, "too_few_params",
            f"component '{comp.name}' ('{comp.type}') needs at least "
            f"{spec.required_min} parameters, got {n}",
            source_file=comp.source_file, lineno=comp.lineno))
    if n > schema.GLAFIC_NPARAM:
        issues.append(Issue(
            ERROR, "too_many_params",
            f"component '{comp.name}' ('{comp.type}') has {n} parameters; "
            f"glafic allows at most {schema.GLAFIC_NPARAM}",
            source_file=comp.source_file, lineno=comp.lineno))

    # per-parameter checks
    for i, p in enumerate(comp.params):
        pname = spec.params[i].name if i < len(spec.params) else f"p{i + 1}"
        if isinstance(p, Unfilled):
            issues.append(Issue(
                ERROR, "unfilled",
                f"component '{comp.name}' parameter '{pname}' is unfilled ({p})",
                source_file=comp.source_file, lineno=comp.lineno))
        elif isinstance(p, Ref):
            if schema.SCALAR_ALIASES.get(p.name, p.name) not in known_scalars:
                issues.append(Issue(
                    ERROR, "unresolved_ref",
                    f"component '{comp.name}' parameter '{pname}' references unknown "
                    f"'{p.name}'", source_file=comp.source_file, lineno=comp.lineno))

    # mass-like parameters must be positive to allow log10 search
    for mi in spec.mass_positions:
        if mi < len(comp.params):
            p = comp.params[mi]
            pname = spec.params[mi].name
            if isinstance(p, Bounds) and (p.lo <= 0 or p.hi <= 0):
                issues.append(Issue(
                    ERROR, "mass_nonpositive",
                    f"component '{comp.name}' mass-like parameter '{pname}' bounds "
                    f"{{{p.lo}, {p.hi}}} must be > 0 (searched in log10)",
                    source_file=comp.source_file, lineno=comp.lineno))

    # backend capability
    if backend and comp.type not in schema.ALL_MODELS and not schema.supports(backend, comp.type):
        issues.append(Issue(ERROR, "custom_backend_required",
                            f"component '{comp.name}' requires its registered Python backend"))
    if backend == "gpu" and not spec.gpu:
        issues.append(Issue(
            ERROR, "gpu_unsupported",
            f"component '{comp.name}' model '{comp.type}' is not supported by the "
            f"GPU backend (Rhongomyniad); use CPU or Glafic",
            source_file=comp.source_file, lineno=comp.lineno))

    if spec.uncertain and comp.is_optimizable():
        issues.append(Issue(
            WARNING, "uncertain_labels",
            f"component '{comp.name}' model '{comp.type}' has best-effort "
            f"parameter labels; verify the parameter order against glafic docs",
            source_file=comp.source_file, lineno=comp.lineno))

    # an 'Nl'/'Ns' index suffix classifies deflectors only; an extended-source
    # profile is neither a lens nor a sub-structure marker
    if comp.category_override is not None and spec.category == schema.EXTEND_CATEGORY:
        issues.append(Issue(
            WARNING, "category_suffix_ignored",
            f"component '{comp.name}' ('{comp.type}') is an extended-source "
            f"profile; its index suffix "
            f"'{comp.raw_index}{ 'l' if comp.category_override == 'lens' else 's' }' "
            f"is ignored",
            source_file=comp.source_file, lineno=comp.lineno))


def validate(cfg: GladeConfig, backend: Optional[str] = None) -> list[Issue]:
    issues: list[Issue] = []

    if backend is not None and not schema.is_backend(backend):
        issues.append(Issue(ERROR, "bad_backend",
                            f"unknown backend '{backend}'; expected one of "
                            f"{schema.BACKENDS}"))
        backend = None

    _check_unfilled_scalars(cfg, issues)
    _check_obs(cfg, issues)
    _check_mag_type(cfg, issues)
    _check_user_vars(cfg, issues)
    _check_zero_width(cfg, issues)
    _check_loss_blocks(cfg, issues)

    known_scalars = frozenset(cfg.all_scalars())
    distinct_z: set = set()
    for comp in cfg.components:
        _check_component(comp, backend, distinct_z, issues, known_scalars)

    if not cfg.components:
        issues.append(Issue(ERROR, "no_components",
                            "configuration has no lens/sub-structure components"))

    if backend == "gpu" and len(distinct_z) > 1:
        issues.append(Issue(
            WARNING, "multi_plane",
            "components span multiple lens redshifts; the GPU backend "
            "(Rhongomyniad) is single-plane and may reject this configuration"))

    gp = cfg.algorithm.get("gpu_precision")
    if gp is not None and not (isinstance(gp, (int, float))
                               and math.isfinite(gp)
                               and int(gp) in (64, 48, 32)):
        issues.append(Issue(
            ERROR, "bad_gpu_precision",
            f"gpu_precision = {gp!r}: expected 64 (fp64), 48 (mixed: fp32 "
            f"fields + fp64 Newton refine) or 32 (fp32)"))

    ck = cfg.algorithm.get("chunk_size")
    if ck is not None and not (isinstance(ck, (int, float)) and math.isfinite(ck)
                               and ck >= 1 and float(ck) == int(ck)):
        issues.append(Issue(
            ERROR, "bad_chunk_size",
            f"chunk_size = {ck!r}: expected a positive integer (candidates per "
            f"CUDA pass on the batched GPU path). Omit it for automatic."))
    elif ck is not None and backend not in ("gpu", "auto"):
        issues.append(Issue(
            WARNING, "chunk_size_unused",
            "chunk_size only affects the batched GPU path; this run is not on "
            "the GPU backend"))

    ia = cfg.algorithm.get("Iteration_autosave")
    if ia is not None and (isinstance(ia, bool) or not (
            isinstance(ia, (int, float)) and math.isfinite(ia)
            and ia >= 0 and float(ia) == int(ia))):
        issues.append(Issue(
            ERROR, "bad_iteration_autosave",
            f"Iteration_autosave = {ia!r}: expected a non-negative integer "
            f"(iterations between optimizer autosaves; 0 = periodic saves "
            f"off). Omit it for a quarter of the run."))

    opt = cfg.algorithm.get("OPTIMIZER")
    if opt is not None:
        from ..optimize.runner import normalize_algorithm
        try:
            canon = normalize_algorithm(opt)
        except ValueError:
            issues.append(Issue(
                ERROR, "bad_optimizer",
                f"OPTIMIZER = {opt!r}: expected 'auto', 'DE', 'BIPOP-CMA-ES', 'jSO', 'hybrid' or 'substructure'"))
        else:
            if canon not in ("DE", "AUTO") and is_extend_mode(cfg):
                issues.append(Issue(
                    ERROR, "bad_optimizer",
                    f"OPTIMIZER = {opt!r} is point-source only; "
                    f"extended-source (FITS) runs use DE"))

    # BIPOP-CMA-ES user termination (V0.8.1). A {lo, hi} or a string here
    # would raise a bare TypeError inside CMAESConfig.from_cfg, and a
    # patience < 1 would fire on the first stalled generation.
    sal = cfg.algorithm.get("CMAES_STOP_AT_LOSS")
    if sal is not None and (not isinstance(sal, (int, float))
                            or isinstance(sal, bool)
                            or not math.isfinite(float(sal))):
        issues.append(Issue(
            ERROR, "bad_cmaes_stop_at_loss",
            f"CMAES_STOP_AT_LOSS = {sal!r}: expected a finite number (the "
            f"BIPOP-CMA-ES search ends as soon as the best loss is at or "
            f"below it). Omit the key to disable it."))
    ces = cfg.algorithm.get("CMAES_EARLY_STOPPING")
    if ces is not None and not isinstance(ces, bool) and ces not in (0, 1):
        issues.append(Issue(
            ERROR, "bad_cmaes_early_stopping",
            f"CMAES_EARLY_STOPPING = {ces!r}: expected True/False. It is NOT "
            f"inherited from EARLY_STOPPING (a DE-sized patience would end a "
            f"BIPOP small restart while it is still exploring)."))
    cep = cfg.algorithm.get("CMAES_EARLY_STOP_PATIENCE")
    if cep is not None and (not isinstance(cep, (int, float))
                            or isinstance(cep, bool)
                            or not math.isfinite(float(cep))
                            or float(cep) != int(cep) or int(cep) < 1):
        issues.append(Issue(
            ERROR, "bad_cmaes_early_stop_patience",
            f"CMAES_EARLY_STOP_PATIENCE = {cep!r}: expected an integer >= 1 "
            f"(consecutive generations without progress). It counts ACROSS "
            f"BIPOP restarts, so it wants a larger value than DE's."))
    for key in ("CMAES_ATOL", "CMAES_TOL"):
        v = cfg.algorithm.get(key)
        if v is not None and (not isinstance(v, (int, float))
                              or isinstance(v, bool)
                              or not math.isfinite(float(v)) or float(v) < 0.0):
            issues.append(Issue(
                ERROR, f"bad_{key.lower()}",
                f"{key} = {v!r}: expected a finite number >= 0 (the "
                f"absolute / relative incumbent-improvement tolerance of the "
                f"CMAES_EARLY_STOPPING counter; defaults to DE_ATOL/DE_TOL)"))
    if ces:
        issues.append(Issue(
            WARNING, "cmaes_early_stop_spans_restarts",
            "CMAES_EARLY_STOPPING doesn't work under BIPOP — use "
            "CMAES_STOP_AT_LOSS instead. The patience counter watches the "
            "best-so-far, which every restart freezes by construction for "
            "hundreds of generations while a fresh random start catches up "
            "(measured 810+ on a 20-dim fit), so it fires on a perfectly "
            "healthy restart and no patience value fixes it. Only safe on a "
            "search that never restarts (CMAES_RESTARTS = 0, or a budget that "
            "covers just the first run)."))

    # mag_trend_coef: a NEGATIVE coefficient would invert the hinge and
    # actively reward over-predicted magnifications — reject it loudly.
    mt = cfg.algorithm.get("mag_trend_coef")
    if mt is not None and (not isinstance(mt, (int, float))
                           or isinstance(mt, bool)
                           or not math.isfinite(float(mt)) or float(mt) < 0.0):
        hint = (" — if this was one of your own {lo, hi} variables in an "
                "older .dat, rename it: mag_trend_coef is reserved since "
                "V0.7.2" if isinstance(mt, Bounds) else "")
        issues.append(Issue(
            ERROR, "bad_mag_trend_coef",
            f"mag_trend_coef = {mt!r}: expected a finite number >= 0 "
            f"(0 disables the one-sided magnification-trend prior)" + hint))

    # V0.7.3 central-image keys: a {lo, hi} value would crash LossConfig
    # parsing with a raw TypeError, and a NEGATIVE ignore_center_mag disables
    # BOTH the conditional and the legacy central-image drop (every n_obs + 1
    # candidate rejected) — reject both loudly instead.
    for key in ("ignore_center_mag", "ignore_global_mag"):
        v = cfg.algorithm.get(key)
        if v is not None and (not isinstance(v, (int, float))
                              or isinstance(v, bool)
                              or not math.isfinite(float(v)) or float(v) < 0.0):
            hint = (f" — if this was one of your own {{lo, hi}} variables in "
                    f"an older .dat, rename it: {key} is reserved since "
                    f"V0.7.3" if isinstance(v, Bounds) else "")
            issues.append(Issue(
                ERROR, f"bad_{key}",
                f"{key} = {v!r}: expected a finite number >= 0 "
                f"(a |mu| threshold; 0 disables the cut)" + hint))
    cie = cfg.algorithm.get("center_image_ignore")
    if cie is not None and not isinstance(cie, bool) and cie not in (0, 1):
        issues.append(Issue(
            ERROR, "bad_center_image_ignore",
            f"center_image_ignore = {cie!r}: expected True/False "
            f"(True = conditional central-image drop, False = the "
            f"pre-V0.7.3 unconditional lowest-|mu| drop)"))

    # auto_check: bool or 0/1/2 — 2 (V0.7.3) selects the STRICT in-loop audit
    # gates (actual loss must beat the previous generation's best AND the
    # actual fixed-convention chi2 must be within the gate). Anything else
    # (a string, a {lo, hi} bounds value, 3, ...) would silently coerce to
    # plain True via bool() — reject it loudly instead.
    ac = cfg.algorithm.get("auto_check")
    if ac is not None and not isinstance(ac, bool) and ac not in (0, 1, 2):
        issues.append(Issue(
            ERROR, "bad_auto_check",
            f"auto_check = {ac!r}: expected True/False or 0/1/2 "
            f"(2 = audited with strict gates: only a candidate better than "
            f"the previous generation's best with fixed-convention chi2 "
            f"<= 300 is micro-solved)"))

    # fine_tuning: format errors are ERRORs; a requested activation whose
    # precondition fails (no substructure, extend mode, ...) only WARNs -- the
    # run then proceeds as a normal single optimization (documented fallback).
    if any(k in cfg.algorithm for k in
           ("fine_tuning", "fine_tuning_top_k", "fine_tuning_diversity")):
        from ..optimize.fine_tuning import resolve_fine_tuning
        _spec, ft_errors, ft_warnings = resolve_fine_tuning(cfg)
        for msg in ft_errors:
            issues.append(Issue(ERROR, "bad_fine_tuning", msg))
        # spec is None only when a precondition FAILED (fallback to a normal
        # run); a non-None spec still emitting warnings means the pipeline is
        # active and these are advisories (e.g. a round-2/3 mag_trend_coef).
        wcode = ("fine_tuning_inactive" if _spec is None
                 else "fine_tuning_advisory")
        for msg in ft_warnings:
            issues.append(Issue(WARNING, wcode, msg))

    return issues
