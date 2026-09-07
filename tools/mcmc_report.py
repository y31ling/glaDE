#!/usr/bin/env python3
"""Turn a finished chain into the answers the report actually needs.

``mcmc_summary.txt`` gives percentiles, which cannot distinguish a converged
mode from a plateau, cannot show a degeneracy, and cannot say whether a
parameter is pinned by the data or by the edge of its own box.  This reads the
raw chain and reports, per model:

convergence
    integrated autocorrelation time, chain length in units of tau, and ESS.
    A chain shorter than ~50 tau is not yet a measurement, and emcee's own
    ``tol`` check is bypassed (``tol=0``) so a too-short chain still reports a
    number rather than raising -- the number is the point.

peak vs plateau
    posterior sigma divided by prior width, per dimension. This is the direct
    answer to "is this a converged solution or an approximate plateau": a
    parameter the data pins reads ~1e-4, one the data says nothing about reads
    ~0.3 (the ratio for a uniform box).

degeneracy
    the strongest correlations in the posterior. For the report's subhalo models
    the one that matters is c200 against subhalo mass: if they sit on a ridge,
    "c200 = 48" is a point on a line, not a measurement.

boundary
    distance from the median to each bound, in units of the posterior's own
    sigma, plus the fraction of samples clipped exactly onto a bound. Separates
    "the data wants something more extreme" from "the box was drawn too small",
    which is what the report's open questions about the c<=80 ceiling turn on.
    Measuring this as "within 1% of the box" instead -- as an earlier version did
    -- is worthless here, because the boxes are deliberately enormous: it labels
    a parameter whose bound is 11 sigma away as sitting on that bound.

usage::

    python3 tools/mcmc_report.py runs/mcmc/m31 --dat wide/m31.dat
    python3 tools/mcmc_report.py runs/mcmc/*/ --dat-dir wide --csv out.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np


def load_chain(run_dir: str):
    npy = os.path.join(run_dir, "mcmc_chain.npy")
    h5 = os.path.join(run_dir, "mcmc_chain.h5")
    if os.path.exists(h5):
        try:
            import emcee
            b = emcee.backends.HDFBackend(h5, read_only=True)
            if b.initialized and b.iteration > 0:
                return b.get_chain(), b.get_log_prob()
        except Exception:                                      # noqa: BLE001
            pass
    if os.path.exists(npy):
        return np.load(npy), None
    return None, None


def dims_of(dat: str):
    from core.format import load_config
    from core.optimize.problem import OptProblem
    cfg, _ = load_config([dat], backend="cpu", with_defaults=True)
    p = OptProblem(cfg)
    return [(d.label, float(d.lo), float(d.hi), bool(d.log)) for d in p.dims]


def tau_of(chain):
    import emcee
    try:
        # tol=0: report the estimate even when the chain is too short for
        # emcee's reliability test. Whether it IS too short is the finding.
        return np.asarray(emcee.autocorr.integrated_time(chain, tol=0), dtype=float)
    except Exception:                                          # noqa: BLE001
        return np.full(chain.shape[2], np.nan)


def rhat(chain):
    """Split-R-hat over walkers (Gelman-Rubin, per dimension)."""
    n, m, d = chain.shape
    if n < 4:
        return np.full(d, np.nan)
    half = n // 2
    a, b = chain[:half], chain[half:2 * half]
    x = np.concatenate([a, b], axis=1)                 # (half, 2m, d)
    nn, mm, _ = x.shape
    means = x.mean(axis=0)                             # (2m, d)
    varis = x.var(axis=0, ddof=1)
    W = varis.mean(axis=0)
    B = nn * means.var(axis=0, ddof=1)
    var_hat = (nn - 1) / nn * W + B / nn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(var_hat / W)


def report(run_dir: str, dat: str, burn_tau: float, quiet=False):
    chain, logp = load_chain(run_dir)
    if chain is None:
        print(f"[{os.path.basename(run_dir)}] no chain", file=sys.stderr)
        return None
    dims = dims_of(dat) if dat and os.path.exists(dat) else None
    n, w, d = chain.shape
    tau = tau_of(chain)
    tmax = np.nanmax(tau) if np.any(np.isfinite(tau)) else np.nan

    burn = 0
    if np.isfinite(tmax) and tmax > 0:
        burn = int(min(n - 2, max(0, round(burn_tau * tmax))))
    post = chain[burn:]
    ess = (post.shape[0] * w) / np.where(tau > 0, tau, np.nan)
    rh = rhat(post)

    tag = os.path.basename(run_dir.rstrip("/"))
    print(f"\n{'='*78}\n{tag}   chain {n} steps x {w} walkers x {d} dims"
          f"   burn-in {burn} ({burn_tau:g} tau)")
    if np.isfinite(tmax):
        print(f"  tau: max {tmax:.1f}  median {np.nanmedian(tau):.1f}   "
              f"chain = {n/tmax:.1f} tau   "
              f"{'OK (>50 tau)' if n/tmax >= 50 else 'SHORT: not yet a measurement'}")
        print(f"  ESS: min {np.nanmin(ess):.0f}  median {np.nanmedian(ess):.0f}")
    print(f"  R-hat: max {np.nanmax(rh):.4f}  "
          f"{'OK (<1.01)' if np.nanmax(rh) < 1.01 else 'NOT CONVERGED (>=1.01)'}")
    # Stationarity, checked on the spread rather than on tau or R-hat. Both of
    # those mislead badly while an ensemble is still expanding: tau on an unmixed
    # chain returns almost exactly N/8.5 and grows with the chain, and R-hat is
    # computed across walkers that share the same drift. The within-step ensemble
    # spread does not have that failure mode -- a cloud still inflating is still
    # burning in, whatever the other two say.
    sd_all = np.array([post[t].std(axis=0) for t in range(post.shape[0])])
    q = max(2, post.shape[0] // 5)
    trend = sd_all[-q:].mean(axis=0) / np.maximum(sd_all[:q].mean(axis=0), 1e-300)
    moving = int(np.sum((trend > 1.10) | (trend < 0.91)))
    print(f"  ensemble spread over the retained segment: median "
          f"{np.median(trend):.3f}x, {moving}/{d} dims moving >10%   "
          f"{'STATIONARY' if moving == 0 else 'STILL BURNING IN -- the intervals below are not yet the posterior'}")
    if logp is not None:
        lp = logp[burn:]
        print(f"  log-prob: best {np.nanmax(lp):.6g}   median {np.nanmedian(lp):.6g}")
        # This is the best walker of the *initial cloud*, not the seed point.
        # The walkers are scattered around the seed before step 1, so this is
        # always worse than the seed itself and must not be labelled "seed":
        # m1's seed scores 3.8e-06 while its initial cloud's best is 0.814, and
        # reading the latter as the seed inverts the conclusion from "the report
        # model is an essentially exact solution" to "the chain beat it".
        # To compare against the report point, evaluate the .seed file directly
        # (that needs the engine, which this reader deliberately does not load).
        best0 = float(np.nanmax(logp[0]))
        print(f"  loss: initial cloud best {-2*best0:.6g}  ->  chain best "
              f"{-2*float(np.nanmax(logp)):.6g}")

    flat = post.reshape(-1, d)
    rows = []
    print(f"\n  {'param':<14}{'p50':>13}{'-1sig':>12}{'+1sig':>12}"
          f"{'sig/prior':>11}{'tau':>8}{'Rhat':>7}  edge")
    for i in range(d):
        col = flat[:, i]
        p16, p50, p84 = np.percentile(col, [16, 50, 84])
        if dims:
            label, lo, hi, is_log = dims[i]
            width = hi - lo
            # Distance to each bound in units of the posterior's own sigma.
            # NOT the fraction of samples within 1% of the box, which is what
            # this used to report and is meaningless once the box is deliberately
            # huge: m1's sers1.re read "LO 100%" purely because a 20-decade prior
            # makes 1% of the box enormous, while the bound is actually 11 sigma
            # away. The question is whether the box is *cutting* the posterior,
            # and only sigma can answer it.
            sd_i = float(np.std(col))
            d_lo = (p50 - lo) / sd_i if sd_i > 0 else np.inf
            d_hi = (hi - p50) / sd_i if sd_i > 0 else np.inf
            pin_lo = float(np.mean(col <= lo + 1e-9 * max(width, 1.0)))
            pin_hi = float(np.mean(col >= hi - 1e-9 * max(width, 1.0)))
            edge = ""
            if d_lo < 3:
                edge += f"LO {d_lo:.1f}sig "
            if d_hi < 3:
                edge += f"HI {d_hi:.1f}sig "
            if pin_lo > 0.01:
                edge += f"[{pin_lo*100:.0f}% clipped at lo] "
            if pin_hi > 0.01:
                edge += f"[{pin_hi*100:.0f}% clipped at hi]"
        else:
            label, width, is_log, edge = f"dim{i}", np.nan, False, ""
        ratio = np.std(col) / width if width and np.isfinite(width) else np.nan
        shown = f"{p50:.6g}"
        if is_log:
            shown += f" (={10**p50:.3e})"
        print(f"  {label:<14}{shown:>13}{p50-p16:>12.4g}{p84-p50:>12.4g}"
              f"{ratio:>11.2e}{tau[i]:>8.1f}{rh[i]:>7.3f}  {edge}")
        rows.append({"model": tag, "param": label, "p16": p16, "p50": p50,
                     "p84": p84, "sigma_over_prior": ratio, "tau": tau[i],
                     "rhat": rh[i], "edge": edge.strip()})

    # peak vs plateau, summarised
    if dims:
        r = np.array([x["sigma_over_prior"] for x in rows], dtype=float)
        tight = int(np.sum(r < 1e-3))
        loose = int(np.sum(r > 0.1))
        print(f"\n  peak-vs-plateau: {tight}/{d} dims pinned (sigma < 1e-3 x prior), "
              f"{loose}/{d} essentially unconstrained (> 0.1 x prior)")

    # strongest degeneracies
    if d > 1 and flat.shape[0] > d:
        C = np.corrcoef(flat.T)
        iu = np.triu_indices(d, 1)
        order = np.argsort(-np.abs(C[iu]))[:8]
        print("\n  strongest posterior correlations:")
        for k in order:
            i, j = iu[0][k], iu[1][k]
            a = dims[i][0] if dims else f"dim{i}"
            b = dims[j][0] if dims else f"dim{j}"
            print(f"    {C[i, j]:+.3f}  {a} x {b}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--dat", default=None, help="the .dat for a single run dir")
    ap.add_argument("--dat-dir", default=None,
                    help="directory holding <model>.dat for each run dir")
    ap.add_argument("--burn-tau", type=float, default=3.0,
                    help="discard this many tau as burn-in (default 3)")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = []
    for rd in sorted(args.run_dirs):
        rd = rd.rstrip("/")
        if args.dat:
            dat = args.dat
        elif args.dat_dir:
            dat = os.path.join(args.dat_dir, os.path.basename(rd) + ".dat")
        else:
            dat = None
        rows = report(rd, dat, args.burn_tau)
        if rows:
            out.extend(rows)
    if args.csv and out:
        import csv
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(out[0]))
            wr.writeheader()
            wr.writerows(out)
        print(f"\nwrote {args.csv} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
