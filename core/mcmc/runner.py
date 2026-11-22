"""Run emcee MCMC, reusing the OptProblem bounds as the prior."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..optimize.loss import LossConfig
from ..optimize.problem import OptProblem
from ..optimize.scene import ObsData
from .config import MCMCConfig
from .log_prob import BatchedGPULogProbability, LogProbability


@dataclass
class MCMCResult:
    samples: np.ndarray            # (nsamples, ndim) flat, post burn-in + thin
    chain: np.ndarray              # (nsteps, nwalkers, ndim) raw
    acceptance_fraction: float
    param_names: list              # Dim labels
    is_log: list                   # per-dim: searched in log10 (mass-like)?
    burnin: int
    de_truth: Optional[np.ndarray] = None   # DE best (search space); None for MCMC-only
    summary: dict = field(default_factory=dict)


# Keys that steer how a run is executed but not what it samples. Everything
# else in cfg.algorithm is fingerprinted, so the blacklist is the safe
# direction: forgetting one here costs a spurious refusal to resume, whereas
# wrongly excluding a physics key would let two different posteriors be spliced.
_EXEC_ONLY_KEYS = frozenset({
    "MCMC_NSTEPS", "MCMC_BURNIN", "MCMC_THIN", "MCMC_WORKERS", "MCMC_PROGRESS",
    "MCMC_PERTURBATION", "MCMC_ENABLED",
    "DE_MAXITER", "DE_POPSIZE", "DE_SEED", "DE_POLISH", "DE_WORKERS",
    "DE_ATOL", "DE_TOL", "EARLY_STOPPING", "EARLY_STOP_PATIENCE", "OPTIMIZER",
    "Draw_Graph", "draw_interval", "COMPARE_GRAPH", "SHOW_2SIGMA",
    "glafic_verified", "OUTPUT_PREFIX",
    "MCMC_MOVES", "MCMC_INIT_COV",
    "Iteration_autosave",          # V0.8.2 optimizer-autosave cadence
    # pure GPU batching (the chunk a population is split into); it cannot
    # change a single likelihood value, so changing it must not refuse a resume
    "chunk_size",
})


def _build_moves(kind: str):
    """Resolve MCMC_MOVES to an emcee ``moves=`` argument (None = the default).

    ``de`` is a mixture, not a single move: 0.9 DEMove at gamma0 = 2.38/sqrt(2d)
    -- emcee's own default, the Roberts-Rosenthal optimum, 0.33 at ndim=26 --
    and 0.1 DEMove at gamma0 = 1.0, ter Braak's mode-hopping jump, which costs
    almost nothing on a unimodal target and is the only component able to cross
    between basins.

    gamma0 is left at the theory value on purpose, and the reason is worth
    recording because measuring it wrong cost a day. A sweep on a *live* chain
    picked 0.10, with 0.33 apparently accepting 0.4% of proposals. That sweep was
    run on an ensemble that had been seeded far too narrow and was still
    inflating, and in that state a given gamma0 means a much larger absolute jump
    than the same gamma0 means once the cloud has its final width -- so the
    optimum measured there does not transfer. Repeating it from a correctly
    seeded ensemble (tools/mcmc_gamma_probe.py, m31, 128 walkers, 15 steps each
    from one shared Laplace start):

        gamma0   acceptance   ESJD/sigma^2   tau
        0.10       0.606        0.0223       178
        0.20       0.469        0.0421        94
        0.33       0.312        0.0713        55   <- theory value
        0.50       0.182        0.0825        47

    ESJD is still creeping up at 0.50, but only because the seeded cloud starts
    slightly narrow and a bigger step finishes that expansion sooner; once the
    ensemble matches the target, above 0.33 is the wrong side of the optimum.
    0.33 also sits in the textbook-healthy acceptance band, which 0.50 does not.

    The measurement that actually mattered was not this one. tau fell from 338 to
    55 by fixing how the walkers are initialised (see _laplace_init); every
    gamma0 in the table above is a second-order effect on top of that. Acceptance
    must be counted on the new segment -- emcee's acceptance_fraction is
    cumulative over the whole backend and hid this for two rounds.

    Re-measured later against the *production* ensembles, by scoring proposals
    directly (E[min(1,e^dlogp) * |dx|^2], one batch per candidate, no chain steps
    and so no dependence on mixing). The optimum turned out to be both model- and
    state-dependent, and the two models wanted opposite corrections:

        m3  (d=20, step 963)   peak gamma0 0.60 = 1.59x default   +23% ESJD
        m31 (d=26, step 269)   peak gamma0 0.20 = 0.61x default   +74% ESJD

    So it is left at the default deliberately. A gamma0 ladder does not rescue
    it -- averaging over the ladder lands below the single best rung (for m31,
    0.0064 against 0.0116) -- and a per-model value frozen early is wrong later,
    which is what those two rows, taken at different chain ages, demonstrate.
    The ceiling on the whole question is under 2x; the ensemble's slow spread
    along the posterior's extended directions is the real cost.

    Two things that did NOT explain the low acceptance, both measured rather than
    assumed: the missing_img_penalty wall (0 of 96 proposals hit it, so the hard
    topological constraint is not shaping the local posterior at all), and a
    too-large step (every gamma0 below the default scored strictly worse -- 0.01
    is 68x worse than the default). Acceptance near 0.03 is simply what this
    posterior costs; ESJD is maximised there, far below the 0.234 that a Gaussian
    would want.

    The gamma0 = 1.0 mode-hopping component measures 0.000 acceptance on both
    models. It is kept anyway: it is the only component that can cross between
    basins, and whether other solutions exist is one of the questions being
    asked. It costs 10% of proposals to keep that probe.

    DESnookerMove is deliberately absent. In emcee 3.1.6 it computes
    ``u = delta / np.sqrt(norm)`` -- so ``u`` is not a unit vector -- and
    returns ``0.5 * (ndim - 1)`` where ter Braak & Vrugt require ``(ndim - 1)``
    (de_snooker.py:43,46). It does not preserve the target: the widely-copied
    0.8/0.2 DE+snooker mixture measures ~11% narrow on every marginal at
    ndim=26. Fixed upstream after 3.1.6, not yet released.
    """
    import emcee
    if kind in ("", "stretch", "default", "none"):
        return None
    if kind == "de":
        # 2026-08-25: gamma0 lowered 0.33 -> 0.10 after re-measuring by running
        # actual steps rather than scoring proposals from a frozen ensemble.
        # The earlier method is what produced the model-dependence described
        # above (m3 wanting 0.60, m31 wanting 0.20); it holds the ensemble still,
        # so it never sees that a higher acceptance also keeps the cloud adapted.
        # Measured from each model's own production ensemble, 40/20 steps per
        # candidate, ESJD/var (contention-independent):
        #
        #     model          production   gamma0=0.10   gain
        #     m3  (d=20)       0.00130       0.00224     1.72x
        #     m311 (d=26)      0.00086       0.00177     2.06x
        #
        # Both dimensionalities agree, and the m3 sweep brackets it as a real
        # peak rather than a trend: 0.15 -> 0.00207, 0.10 -> 0.00224,
        # 0.07 -> 0.00180. That is the shape you expect once the good region is
        # a thin curved sheet -- a shorter chord stays on it (see
        # core/mcmc/shear.py for the geometry).
        #
        # The gamma0 = 1.0 probe is kept at 0.1 despite still measuring 0.000
        # acceptance, for the reason given above. Its cost is now measured too:
        # pure gamma0=0.10 scores 0.00224 against 0.00207 for this mixture on
        # m3, so the probe costs 7.6%.
        return [(emcee.moves.DEMove(gamma0=0.10), 0.9),
                (emcee.moves.DEMove(gamma0=1.0), 0.1)]
    raise ValueError(f"unknown MCMC_MOVES '{kind}'; expected 'stretch' or 'de'")


def _calibrate_scale(x0, lo, hi, chol, nwalkers, rng, logp_fn, ndim, base, label):
    """Rescale a proposed covariance so the typical walker sits ndim/2 down.

    For a d-dimensional Gaussian the log-prob drop is linear in the variance
    scale, so one measurement solves for the factor instead of walking a coarse
    ladder -- a ladder that stops at the first rung to pass lands systematically
    on the tight side. When the covariance already has the right *shape* this
    factor comes out near 1.0, which makes it a free goodness check.
    """
    target_depth = 0.5 * ndim
    probe = max(16, min(32, nwalkers))

    def depth(f):
        trial = np.clip(x0 + (np.sqrt(f) * (chol @ rng.normal(size=(ndim, probe)))).T,
                        lo, hi)
        v = logp_fn(trial)
        v = v[np.isfinite(v)]
        return (base - float(np.median(v))) if v.size else np.inf

    d1 = depth(1.0)
    if np.isfinite(d1) and d1 < 0:
        # depth = seed_logp - median(cloud_logp), so a negative depth says the
        # typical walker is *better* than the point we seeded on: the seed is not
        # a local maximum at all. Measured on m312, whose upstream solution scores
        # 1.86e6 -- the chain then climbed five orders of magnitude in 250 steps.
        # The scale solve cannot do anything useful with this (there is no peak to
        # size a cloud around), so say so rather than silently returning 1.0.
        print(f"[mcmc] {label}: [warn] depth is NEGATIVE ({d1:.4g}) -- the seed is "
              f"not a local maximum, so this covariance describes nothing. The "
              f"chain will have to find the mode itself; re-seed it from the "
              f"chain's best point (tools/reseed_from_chain.py) once it has one.",
              flush=True)
    f = 1.0 if not np.isfinite(d1) or d1 <= 0 else float(
        np.clip(target_depth / d1, 1e-3, 1e3))
    d2 = depth(f)
    print(f"[mcmc] {label}: depth(1.0x)={d1:.4g} -> scale={f:.3g}x  "
          f"depth={d2:.4g}  (target {target_depth:.4g})", flush=True)
    if np.isfinite(d2) and d2 > 0:       # one Newton-ish refinement
        f = float(np.clip(f * target_depth / d2, 1e-3, 1e3))
        print(f"[mcmc] {label}: refined scale={f:.3g}x", flush=True)
    return f


def _fd_steps(x0, lo, hi, logp_fn, ndim, base, target=0.5):
    """Per-coordinate finite-difference step: the offset that costs ~0.5 in logp.

    A single step size cannot serve 26 dimensions whose prior boxes span 20
    decades of mass and a few milliarcseconds of position. Sizing each step by
    what the likelihood actually does puts every second difference in the same
    well-conditioned regime.
    """
    width = np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)
    h = 1e-3 * width
    for _ in range(3):
        h = np.minimum(h, np.minimum(x0 - lo, hi - x0))     # keep +-h in the box
        h = np.maximum(h, 1e-9 * width)
        v = logp_fn(np.clip(x0 + np.diag(h), lo, hi))
        drop = base - v
        ok = np.isfinite(drop) & (drop > 1e-12)
        # Gaussian: drop is quadratic in h, so sqrt(target/drop) is the solve.
        h = h * np.clip(np.where(ok, np.sqrt(target / np.maximum(drop, 1e-12)), 3.0),
                        0.1, 10.0)
        h = np.clip(h, 1e-9 * width, 0.25 * width)
    return np.minimum(h, np.minimum(x0 - lo, hi - x0)) + 1e-300


def _profile_widths(x0, lo, hi, evec, logp_fn, ndim, base, sd_hint, drop=0.5):
    """Width along each direction, measured by walking until the log-prob drops.

    A finite-difference Hessian gives good *directions* here but unusable
    *eigenvalues*: on m31 the curvature spans nine decades, and a step sized for
    the stiff combinations probes the flat ones at a scale where their curvature
    is pure round-off, so 21 of 26 eigenvalues came back at noise level with
    random sign. Walking outward until the log-prob actually falls by 0.5 does
    not care how stiff the direction is -- it measures the same 1-sigma point at
    whatever scale that point happens to sit.

    It also does the right thing at a topological boundary: if the direction is
    held not by chi2 but by ``missing_img_penalty``, the walk stops at the wall,
    which is the honest width to start walkers with (and a fact worth reporting,
    since a width set by the penalty is a prior, not a measurement).

    All directions are stepped together, so each refinement round is one batch.
    """
    ev_T = evec.T                                       # rows are directions
    # Largest step along +v and -v that stays inside the prior box.
    with np.errstate(divide="ignore", invalid="ignore"):
        room_p = np.min(np.where(ev_T > 0, (hi - x0) / ev_T,
                                 np.where(ev_T < 0, (lo - x0) / ev_T, np.inf)), axis=1)
        room_m = np.min(np.where(ev_T < 0, (hi - x0) / -ev_T,
                                 np.where(ev_T > 0, (lo - x0) / -ev_T, np.inf)), axis=1)
    room_p = np.maximum(room_p, 0.0)
    room_m = np.maximum(room_m, 0.0)

    t = np.clip(sd_hint, 1e-12, np.maximum(np.minimum(room_p, room_m), 1e-12))
    hit_box = np.zeros(ndim, dtype=bool)
    for _ in range(8):
        tp = np.minimum(t, room_p)
        tm = np.minimum(t, room_m)
        pts = np.vstack([x0 + tp[:, None] * ev_T, x0 - tm[:, None] * ev_T])
        v = logp_fn(np.clip(pts, lo, hi))
        d = base - np.minimum(v[:ndim], v[ndim:])       # the steeper side governs
        d = np.where(np.isfinite(d), d, np.inf)         # -inf == the penalty wall
        # A Gaussian profile is quadratic in t, so sqrt(drop/target) is the solve.
        step = np.clip(np.sqrt(drop / np.maximum(d, 1e-12)), 0.1, 6.0)
        t = np.clip(t * step, 1e-12, np.maximum(np.minimum(room_p, room_m), 1e-12))
        hit_box = t >= 0.999 * np.minimum(room_p, room_m)
    return t, hit_box, d


def _laplace_init(x0, lo, hi, nwalkers, rng, logp_fn, ndim):
    """Seed walkers from the shape of the likelihood, not from a pilot chain.

    Why not a pilot: every red-blue proposal lies in the affine hull of the
    current ensemble, so a chain seeded too narrow can only widen
    multiplicatively and its covariance stays an underestimate for many tau.
    Seeding the next run from that covariance inherits the error rather than
    removing it -- measured on m31, the pilot's own ensemble was still growing
    2.47x over its last 1000 steps, and the production chain seeded from it
    started at 0.43x of even that and was inflating in 26/26 directions. The
    overall *scale* was calibrated correctly (init depth 15.7 against a target of
    13); it was the *shape* that was wrong, too narrow along exactly the flat
    directions a stuck chain explores last, which the scale solve then
    compensated for by shrinking everything.

    Two stages, because each is reliable for only half the job:

    * the finite-difference Hessian at the seed supplies the principal
      *directions* -- it costs 2d + 4*C(d,2) evaluations (~1400 at d=26, four
      minutes here) and is sound because the likelihood was verified smooth to
      1.4e-7, its second differences falling exactly as h^2 over four decades;
    * a profile walk along each of those directions supplies the *widths*,
      because the eigenvalues themselves are not usable: the curvature spans
      nine decades and a step sized for the stiff directions leaves the flat
      ones at round-off, where 21 of 26 came back with random sign.
    """
    x0 = np.asarray(x0, dtype=float)
    base = float(logp_fn(x0[None, :])[0])
    if not np.isfinite(base):
        raise ValueError("Laplace init: the seed point has a non-finite log-prob")

    def hessian(frame, step, label):
        """Second derivatives of ``logp(x0 + frame @ y)`` at y = 0.

        One batch for the diagonal and one for every off-diagonal pair, so the
        pool sees two large maps instead of thousands of round trips.
        """
        pts, tag = [], []
        for i in range(ndim):
            for sg in (+1.0, -1.0):
                e = np.zeros(ndim); e[i] = sg * step[i]
                pts.append(x0 + frame @ e); tag.append((i, i, sg, sg))
        pairs = [(i, j) for i in range(ndim) for j in range(i + 1, ndim)]
        for i, j in pairs:
            for si in (+1.0, -1.0):
                for sj in (+1.0, -1.0):
                    e = np.zeros(ndim); e[i] = si * step[i]; e[j] = sj * step[j]
                    pts.append(x0 + frame @ e); tag.append((i, j, si, sj))
        print(f"[mcmc] laplace: {len(pts)} curvature evaluations {label}",
              flush=True)
        vals = logp_fn(np.clip(np.asarray(pts), lo, hi))
        f = {t: float(v) for t, v in zip(tag, vals)}
        H = np.zeros((ndim, ndim))
        for i in range(ndim):
            H[i, i] = (f[(i, i, 1.0, 1.0)] - 2.0 * base
                       + f[(i, i, -1.0, -1.0)]) / (step[i] ** 2)
        for i, j in pairs:
            H[i, j] = H[j, i] = (
                f[(i, j, 1.0, 1.0)] - f[(i, j, 1.0, -1.0)]
                - f[(i, j, -1.0, 1.0)] + f[(i, j, -1.0, -1.0)]
            ) / (4.0 * step[i] * step[j])
        bad = int(np.sum(~np.isfinite(H)))
        if bad:
            # A stencil point outside the topological constraint returns -inf;
            # that entry carries no curvature information at all.
            print(f"[mcmc] laplace: [warn] {bad} Hessian entries non-finite "
                  f"(stencil hit the penalty wall); zeroed", flush=True)
            H = np.where(np.isfinite(H), H, 0.0)
        return H

    h = _fd_steps(x0, lo, hi, logp_fn, ndim, base)
    H = hessian(np.eye(ndim), h, f"({ndim} diagonal + {ndim*(ndim-1)//2} pairs)")

    ev, evec = np.linalg.eigh(-0.5 * (H + H.T))         # posterior precision
    n_flat = int(np.sum(ev <= 0))

    width = np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)
    sd_prior = np.sqrt(((evec.T * width) ** 2).sum(axis=1) / 12.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        hint = np.where(ev > 0, 1.0 / np.sqrt(np.maximum(ev, 1e-300)), 0.1 * sd_prior)
    hint = np.clip(np.where(np.isfinite(hint), hint, 0.1 * sd_prior), 1e-12, sd_prior)

    sd, hit_box, dropped = _profile_widths(x0, lo, hi, evec, logp_fn, ndim, base, hint)
    print(f"[mcmc] laplace: {n_flat}/{ndim} directions had no resolvable "
          f"curvature; widths taken from the profile walk instead", flush=True)
    print(f"[mcmc] laplace: sd/prior-sd  min {np.min(sd/sd_prior):.3g}  "
          f"median {np.median(sd/sd_prior):.3g}  max {np.max(sd/sd_prior):.3g}"
          f"   {int(hit_box.sum())}/{ndim} reach the prior edge before dropping "
          f"0.5", flush=True)

    cov = (evec * sd ** 2) @ evec.T
    cov += np.eye(ndim) * 1e-10 * np.trace(cov) / ndim
    chol = np.linalg.cholesky(cov)

    # A whitened second pass was tried here and removed. The motivation was
    # real -- widths measured along a direction are conditional widths, and they
    # equal the marginal ones only if the directions are the true principal
    # axes, which 21 of m31's 26 are not. But re-deriving the axes in whitened
    # coordinates inherits the first pass's error instead of correcting it, and
    # measured 50x worse on a synthetic target with this posterior's spread of
    # scales.
    #
    # It is also not worth fixing. On a d=20 Gaussian whose scales span 3000x,
    # an ensemble started at the right scale but along a *fully rotated* basis
    # reaches the correct covariance in ~240 steps with a healthy 0.225
    # acceptance; exact axes take 40. So the wrong-basis penalty is a few
    # hundred burn-in steps, not a broken chain. Budget the burn-in and stop
    # engineering the start.
    #
    # (Erring wide is not the safe side, incidentally: on the same target a 10x
    # too-wide start had not converged in 400 steps, while 0.1x took 130.)
    f_scale = _calibrate_scale(x0, lo, hi, chol, nwalkers, rng, logp_fn, ndim,
                               base, "laplace")
    if not (0.05 <= f_scale <= 5.0):
        # The profile walk measures conditional widths through the mode; the
        # solve reconciles them with where a d-dimensional cloud's mass sits.
        print(f"[mcmc] laplace: [warn] scale solve moved the covariance "
              f"{f_scale:.3g}x -- the shape is still better than a ball, but "
              f"watch the first hundred steps for drift", flush=True)
    return np.clip(
        x0 + (np.sqrt(f_scale) * (chol @ rng.normal(size=(ndim, nwalkers)))).T,
        lo, hi)


def _cov_init(path: str, x0, lo, hi, nwalkers, rng, logp_fn, ndim):
    """Seed walkers from an existing chain's covariance instead of a ball.

    Every red-blue proposal lies in the affine hull of the current ensemble, so
    a tiny isotropic start has to inflate into each correlated direction one
    accepted stretch at a time -- which is exactly the slow phase. A covariance
    only has to be roughly right to remove it; what matters is that it carries
    the correlations, since a diagonal-only guess measures *worse* than an
    isotropic ball against a correlated target.

    The overall scale is still calibrated against the likelihood, because a
    pilot chain that has not finished inflating underestimates the width.
    """
    import emcee
    b = emcee.backends.HDFBackend(path, read_only=True)
    c = b.get_chain()
    if c.shape[2] != ndim:
        raise ValueError(f"{path} has ndim={c.shape[2]}, this problem has {ndim}")

    # Average the WITHIN-STEP covariance rather than pooling every walker across
    # time. A pilot that is still inflating has a moving ensemble, and pooling
    # folds that movement into the covariance -- measured on m31, the pooled
    # estimate came out ~3x too wide.
    tail = c[max(0, c.shape[0] - 200):]
    cov = np.mean([np.cov(step, rowvar=False) for step in tail], axis=0)
    cov += np.eye(ndim) * 1e-10 * np.trace(cov) / ndim       # keep it factorable
    L = np.linalg.cholesky(cov)

    base = float(logp_fn(np.asarray(x0)[None, :])[0])
    f = _calibrate_scale(np.asarray(x0, dtype=float), lo, hi, L, nwalkers, rng,
                         logp_fn, ndim, base, "cov-init")
    print(f"[mcmc] cov init from {path} ({tail.shape[0]} steps of within-step "
          f"covariance)", flush=True)
    return np.clip(x0 + (np.sqrt(f) * (L @ rng.normal(size=(ndim, nwalkers)))).T,
                   lo, hi)


def _target_fingerprint(problem: OptProblem, backend: str, loss_cfg,
                        legacy: bool = False) -> str:
    """16 hex chars over everything that defines the sampled distribution.

    Since V0.8.2 this also covers the observations and every fixed model
    value (components, source) -- the likelihood is a function of them, so a
    chain sampled against edited data must not be continued. ``legacy=True``
    reproduces the V0.8.0/0.8.1 hash so chains written before this change
    still resume (their file is re-stamped with the new hash on resume).
    """
    import hashlib
    cfg = problem.cfg
    algo = {k: v for k, v in cfg.algorithm.items() if k not in _EXEC_ONLY_KEYS}
    parts = [str(backend),
             repr(sorted(algo.items(), key=lambda kv: kv[0])),
             # the grid lives outside cfg.algorithm but changes the likelihood:
             # maxlev and the window decide which roots the finder even sees
             repr(sorted(getattr(cfg, "grid", {}).items())),
             repr(sorted(getattr(cfg, "cosmology", {}).items())),
             repr(sorted(getattr(cfg, "redshifts", {}).items())),
             repr(loss_cfg)]
    # mag_type is an observation key (not hashed by the legacy form below)
    # and is kept out of repr(loss_cfg), so name it here: a chain sampled
    # against magnifications must never be continued against flux ratios.
    # Nothing is added for the default, so existing chains keep their hash.
    if getattr(loss_cfg, "mag_type", "abs") != "abs":
        parts.append(f"mag_type={loss_cfg.mag_type}")
    if not legacy:
        parts += [repr(sorted(getattr(cfg, "obs", {}).items())),
                  repr(sorted(getattr(cfg, "source", {}).items()))]
        parts += [f"{c.index}|{c.name}|{c.type}|{c.z!r}|{list(c.params)!r}|"
                  f"{getattr(c, 'category_override', None)!r}"
                  for c in getattr(cfg, "components", [])]
    parts += [f"{d.label}|{d.lo!r}|{d.hi!r}|{int(bool(d.log))}"
              for d in problem.dims]
    return hashlib.sha1("\n".join(parts).encode()).hexdigest()[:16]


def _read_fingerprint(path: str):
    try:
        import h5py
        with h5py.File(path, "r") as fh:
            v = fh.attrs.get("glade_fingerprint")
        return v.decode() if isinstance(v, bytes) else (str(v) if v is not None else None)
    except Exception:                                          # noqa: BLE001
        return None


def _write_fingerprint(path: str, fp: str) -> None:
    try:
        import h5py
        with h5py.File(path, "a") as fh:
            fh.attrs["glade_fingerprint"] = fp
    except Exception:                                          # noqa: BLE001
        pass       # never let bookkeeping stop a run that is otherwise fine


def _build_result(sampler, problem: OptProblem, cfg: MCMCConfig, best_x,
                  total: int, burnin: int) -> MCMCResult:
    """An MCMCResult from the sampler's chain so far (``total`` steps)."""
    samples = sampler.get_chain(discard=burnin, thin=cfg.thin, flat=True)
    chain = sampler.get_chain()
    accept = float(np.mean(sampler.acceptance_fraction))

    is_log = [d.log for d in problem.dims]
    summary = {}
    for i, d in enumerate(problem.dims):
        col = samples[:, i]
        p16, p50, p84 = np.percentile(col, [16, 50, 84])
        entry = {"p16": float(p16), "p50": float(p50), "p84": float(p84)}
        if d.log:  # report mass-like in linear units too
            entry["p50_linear"] = float(10.0 ** p50)
        summary[d.label] = entry

    return MCMCResult(samples=samples, chain=chain, acceptance_fraction=accept,
                      param_names=[d.label for d in problem.dims], is_log=is_log,
                      burnin=burnin,
                      de_truth=(np.asarray(best_x, dtype=float) if best_x is not None else None),
                      summary=summary)


def run_mcmc(problem: OptProblem, obs: ObsData, loss_cfg,
             backend: str = "cpu",
             best_x: Optional[np.ndarray] = None,
             mcmc_cfg: Optional[MCMCConfig] = None,
             on_step: Optional[Callable[[int, object], None]] = None,
             extend_spec=None,
             checkpoint: Optional[str] = None,
             autosave_every: Optional[int] = None,
             on_autosave: Optional[Callable[[int, MCMCResult], None]] = None,
             init: Optional[np.ndarray] = None,
             ) -> MCMCResult:
    """Run emcee. For an extended-source problem (``problem.extend_mode`` with an
    ``extend_spec``), the likelihood is ``-0.5 * weighted c2calc loss`` — glafic
    via a fork pool on CPU, or Rhongomyniad on GPU (vectorized over walkers when
    the config allows); otherwise the point-source ``ml_loss`` path is used.

    ``on_autosave(step, result)`` (V0.8.2) receives a provisional
    :class:`MCMCResult` -- the chain so far, burn-in capped at half of it --
    every ``autosave_every`` steps (``None`` = a quarter of ``MCMC_NSTEPS``,
    ``0`` = never), so the caller can write intermediate summaries and
    figures; the chain itself is already flushed per step by ``checkpoint``.

    ``init`` (V0.8.3) is a caller-built initial ensemble, shape ``(nwalkers,
    ndim)`` in search space: it replaces the ball / Laplace / probe
    initialisation (a flat-top or otherwise non-Gaussian target has no
    curvature for those to measure). Walkers are clipped into the box and the
    zero-likelihood repair below still applies. Ignored when resuming.

    ``checkpoint`` is an HDF5 path. Every accepted step is flushed to it, and a
    later call pointed at the same file resumes from the last one — a run killed
    mid-flight (a preemptible VM being reclaimed, say) loses at most one step.
    Resuming replays no history and re-seeds no walkers: emcee's state *is* the
    current ensemble, and ``HDFBackend.save_step`` persists the MT19937 state
    alongside it, which ``EnsembleSampler.__init__`` restores -- so the continued
    chain is not merely statistically equivalent, it is the chain the
    uninterrupted run would have produced.
    """
    import emcee

    cfg = mcmc_cfg or MCMCConfig()
    ndim = problem.ndim
    if ndim == 0:
        raise ValueError("no optimizable {lo,hi} parameters to sample")
    nwalkers = max(int(cfg.nwalkers), 2 * ndim + 2)
    rng = np.random.default_rng(cfg.seed)

    # --- checkpoint / resume ------------------------------------------------
    store = None
    done = 0
    if checkpoint:
        store = emcee.backends.HDFBackend(checkpoint)
        # ``initialized`` is False for a missing file, so this never resets a
        # chain that exists -- important, since reset() is unrecoverable.
        done = int(store.iteration) if store.initialized else 0
        # (nwalkers, ndim) is far too weak a compatibility test on its own:
        # editing a bound leaves the shape untouched, and on resume emcee reuses
        # the *stored* log-prob rather than recomputing it, so the chain would
        # silently splice two different posteriors together. Fingerprint the
        # thing that actually defines the target.
        fp = _target_fingerprint(problem, backend, loss_cfg)
        if done:
            if store.shape != (nwalkers, ndim):
                raise ValueError(
                    f"checkpoint {checkpoint} holds {store.shape} but this config "
                    f"is ({nwalkers}, {ndim}); the .dat changed since it was "
                    f"written. Move the file aside to start over.")
            old = _read_fingerprint(checkpoint)
            legacy_fp = _target_fingerprint(problem, backend, loss_cfg, legacy=True)
            if old is not None and old not in (fp, legacy_fp):
                raise ValueError(
                    f"checkpoint {checkpoint} was written against target {old} "
                    f"but this config is {fp}: the prior, backend or loss changed. "
                    f"Resuming would join two different posteriors. Move the file "
                    f"aside to start over.")
        else:
            store.reset(nwalkers, ndim)
        _write_fingerprint(checkpoint, fp)

    bounds = problem.bounds
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)

    # walker initialization
    width = hi - lo
    auto_pert = best_x is not None and float(cfg.perturbation) <= 0.0
    pert = float(cfg.perturbation)          # auto mode overwrites this once probed
    user_init = init
    if user_init is not None:                                # caller-built ensemble
        init = np.clip(np.asarray(user_init, dtype=float), lo, hi)
        if init.shape != (nwalkers, ndim):
            raise ValueError(f"init has shape {init.shape}; this run needs "
                             f"({nwalkers}, {ndim}) (nwalkers = max(MCMC_NWALKERS, 2*ndim+2))")
        auto_pert = False
        if pert <= 0.0:
            pert = 1e-5
    elif best_x is not None and not auto_pert:               # ball around the seed
        init = np.asarray(best_x, dtype=float) + rng.normal(
            0.0, cfg.perturbation * width, size=(nwalkers, ndim))
        init = np.clip(init, lo, hi)
    elif best_x is None:                                     # MCMC-only: uniform over the box
        init = np.column_stack([rng.uniform(lo[i], hi[i], nwalkers) for i in range(ndim)])
    else:
        init = None                     # filled in below, once log_prob exists

    # sampler + likelihood
    pool = None
    extend = bool(getattr(problem, "extend_mode", False)) and extend_spec is not None
    is_gpu = backend == "gpu" and not extend
    use_batched = False
    if is_gpu:
        from ..optimize.batched import can_batch_gpu
        use_batched = can_batch_gpu(problem.cfg)[0]
    if extend and backend == "gpu":
        from ..optimize.batched_extend import can_batch_extend_gpu
        from .log_prob import BatchedExtendGPULogProbability, ExtendLogProbability
        if can_batch_extend_gpu(problem.cfg)[0]:
            log_prob = BatchedExtendGPULogProbability(problem, extend_spec, loss_cfg)
            sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob,
                                            vectorize=True, backend=store,
                                            moves=_build_moves(cfg.moves))
            use_batched = True
        else:
            log_prob = ExtendLogProbability(problem, extend_spec, loss_cfg,
                                            backend="gpu")
            sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob,
                                            backend=store,
                                            moves=_build_moves(cfg.moves))  # single proc
    elif extend:
        from .log_prob import ExtendLogProbability
        log_prob = ExtendLogProbability(problem, extend_spec, loss_cfg)
        if cfg.workers != 1:
            import multiprocessing as mp

            from ..parallel import get_pool_context
            n = mp.cpu_count() if cfg.workers in (-1, 0) else cfg.workers
            pool = get_pool_context().Pool(n)
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, pool=pool,
                                        backend=store,
                                        moves=_build_moves(cfg.moves))
    elif use_batched:
        log_prob = BatchedGPULogProbability(problem, obs, loss_cfg)
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob,
                                        vectorize=True, backend=store,
                                            moves=_build_moves(cfg.moves))
    else:
        eng = backend if backend in ("cpu", "glafic", "gpu") else "cpu"
        log_prob = LogProbability(
            problem, obs, loss_cfg, eng,
            auto_check=bool(problem.cfg.algorithm.get("auto_check", True)))
        if eng != "gpu" and cfg.workers != 1:
            import multiprocessing as mp

            from ..parallel import get_pool_context
            n = mp.cpu_count() if cfg.workers in (-1, 0) else cfg.workers
            pool = get_pool_context().Pool(n)
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, pool=pool,
                                        backend=store,
                                        moves=_build_moves(cfg.moves))

    # --- initial-walker feasibility ---------------------------------------
    # emcee needs every starting walker to have a finite log-prob; one stuck at
    # -inf never moves and poisons the chain (acceptance -> 0). In high-D extend
    # runs a uniform prior almost never lands on a valid model, so check up front
    # and either repair (jitter feasible walkers) or fail fast with guidance.
    def _logp(arr):
        if use_batched:
            return np.asarray(log_prob(arr), dtype=float)
        if pool is not None:
            # The probe and the feasibility sweep are hundreds of evaluations on
            # the CPU rail; running them serially while a pool sits idle costs
            # minutes per run before the chain has taken a single step.
            return np.array(pool.map(log_prob, list(arr)), dtype=float)
        return np.array([float(log_prob(x)) for x in arr], dtype=float)

    if done:
        # Resuming: the ensemble that matters is the one in the checkpoint, and
        # emcee has already rebuilt it from the backend. Re-seeding here would
        # throw away the chain's state and silently restart burn-in.
        init = sampler.get_last_sample()
        print(f"[mcmc] resuming from {checkpoint} at step {done}/{cfg.nsteps}",
              flush=True)
    elif auto_pert and cfg.init_cov:
        if str(cfg.init_cov).strip().lower() == "laplace":
            init = _laplace_init(np.asarray(best_x, dtype=float), lo, hi,
                                 nwalkers, rng, _logp, ndim)
        else:
            init = _cov_init(cfg.init_cov, np.asarray(best_x, dtype=float), lo, hi,
                             nwalkers, rng, _logp, ndim)
        lp0 = _logp(init)
        print(f"[mcmc] init walkers: median logp={np.median(lp0):.4g}  "
              f"finite {int(np.sum(np.isfinite(lp0)))}/{nwalkers}", flush=True)
    elif auto_pert:
        # A fixed fraction of the box is the wrong ball once the box is a
        # deliberately huge prior: the same 1e-3 is 0.02 dex on a 20-decade mass
        # and 6 mas on a +-3 arcsec centre, and 6 mas is far outside this
        # posterior. Size the ball by what the likelihood actually does instead
        # -- the largest scale whose typical walker sits ~ndim/2 in log-prob
        # below the seed, which is where a d-dimensional posterior's mass is.
        x0 = np.asarray(best_x, dtype=float)
        target = float(_logp(x0[None, :])[0]) - 0.5 * ndim
        chosen, probe = None, max(8, min(16, nwalkers))
        for scale in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6):
            trial = np.clip(x0 + rng.normal(0.0, scale * width, size=(probe, ndim)),
                            lo, hi)
            v = _logp(trial)
            med = float(np.median(v[np.isfinite(v)])) if np.any(np.isfinite(v)) else -np.inf
            print(f"[mcmc] init-ball probe scale={scale:.0e}  median logp={med:.4g}",
                  flush=True)
            if med >= target:
                chosen = scale
                break
        if chosen is None:
            chosen = 1e-6
            print("[mcmc] [warn] even the tightest probe sits below the target; "
                  "the seed may not be a real optimum for this config.", flush=True)
        pert = chosen
        print(f"[mcmc] auto init ball: perturbation={chosen:.0e} "
              f"(target logp >= {target:.4g})", flush=True)
        init = np.clip(x0 + rng.normal(0.0, chosen * width, size=(nwalkers, ndim)),
                       lo, hi)
        lp0 = _logp(init)
        print(f"[mcmc] init walkers: median logp={np.median(lp0):.4g}  "
              f"finite {int(np.sum(np.isfinite(lp0)))}/{nwalkers}", flush=True)
    else:
        lp0 = None

    if not done:
        if lp0 is None:
            lp0 = _logp(init)
        budget = max(nwalkers * 10, 100)
        tries = 0
        while (not np.all(np.isfinite(lp0))) and tries < budget:
            bad = np.where(~np.isfinite(lp0))[0]
            if best_x is not None:
                # widen a little to escape an infeasible pocket, but stay
                # anchored to the ball the probe actually validated
                cand = (np.asarray(best_x, float)
                        + rng.normal(0.0, (pert if pert > 0 else 1e-5) * 3.0 * width,
                                     size=(len(bad), ndim)))
            else:
                cand = np.column_stack(
                    [rng.uniform(lo[i], hi[i], len(bad)) for i in range(ndim)])
            cand = np.clip(cand, lo, hi)
            cl = _logp(cand)
            ok = np.isfinite(cl)
            init[bad[ok]] = cand[ok]
            lp0[bad[ok]] = cl[ok]
            tries += len(bad)
        good = np.where(np.isfinite(lp0))[0]
        if good.size == 0:
            raise ValueError(
                "MCMC cannot start: every initial walker has zero likelihood "
                "(log_prob = -inf). In high dimensions with chi2_checknimg a "
                "uniform prior almost never lands on a valid model. Use the "
                "'de+mcmc' mode (DE first, then MCMC seeded at the best fit), or "
                "narrow the {lo,hi} ranges / reduce the number of free parameters.")
        bad = np.where(~np.isfinite(lp0))[0]
        if bad.size:                       # replace stragglers with jittered good ones
            for bi in bad:
                src = init[rng.choice(good)]
                init[bi] = np.clip(
                    src + rng.normal(0.0, (pert if pert > 0 else 1e-5) * width, ndim),
                    lo, hi)
            print(f"[warn] {bad.size}/{nwalkers} initial walkers had zero "
                  f"likelihood; replaced with jittered copies of feasible ones.",
                  flush=True)

    remaining = max(0, int(cfg.nsteps) - done)
    save_every = (max(1, int(cfg.nsteps) // 4) if autosave_every is None
                  else max(0, int(autosave_every)))
    if on_autosave is not None and save_every and remaining:
        print(f"[mcmc] provisional summary / figures every {save_every} steps "
              f"(Iteration_autosave)", flush=True)
    try:
        if remaining == 0:
            print(f"[mcmc] checkpoint already holds {done} steps; nothing to do.",
                  flush=True)
        elif on_step is not None or on_autosave is not None:
            every = max(1, remaining // 50)
            for k, _state in enumerate(sampler.sample(init, iterations=remaining),
                                       start=1):
                step = done + k
                if on_step is not None and (k == 1 or k % every == 0
                                            or k == remaining):
                    on_step(step, sampler)
                if (on_autosave is not None and save_every
                        and step % save_every == 0 and step < int(cfg.nsteps)):
                    try:
                        # burn-in capped at half the chain so an early
                        # autosave still has samples to summarize
                        prov = _build_result(sampler, problem, cfg, best_x, step,
                                             min(int(cfg.burnin), step // 2))
                        on_autosave(step, prov)
                    except Exception as exc:  # noqa: BLE001 - best-effort
                        print(f"[mcmc] [warn] autosave at step {step} failed: "
                              f"{type(exc).__name__}: {exc}", flush=True)
        else:
            sampler.run_mcmc(init, remaining, progress=cfg.progress)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    total = int(sampler.iteration) if store is None else int(store.iteration)
    burnin = min(int(cfg.burnin), max(0, total - 1))
    if burnin != int(cfg.burnin):
        print(f"[mcmc] [warn] burnin {cfg.burnin} >= chain length {total}; "
              f"using {burnin} so the summary is not empty", flush=True)
    return _build_result(sampler, problem, cfg, best_x, total, burnin)
