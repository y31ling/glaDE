#!/usr/bin/env python3
"""Are the error bars set by the chi2, or by the missing-image penalty wall?

A GLADE point-source loss is not a pure chi2: ``missing_img_penalty`` adds ~1e7
the moment the model stops producing the observed number of images.  That term
is a hard topological constraint, and in a run with a deliberately huge prior it
can be what actually bounds several directions of the posterior.

The distinction matters for what may be published.  A width set by the chi2 is a
measurement.  A width set by the penalty is a *prior* -- the statement "any model
here would not be a quad" -- and quoting it as a 1-sigma error bar would be
wrong.

Method: walk outward from the posterior mean along each of the widest principal
directions and record two distances, both in units of that direction's posterior
sigma -- where the chi2 has risen by 1 (the nominal 1-sigma point) and where the
penalty first switches on. A wall many sigma away is irrelevant; a wall at ~1-2
sigma is what is holding that direction in.

usage::

    python3 tools/mcmc_wall_probe.py runs/mcmc/m31 --dat wide/m31.dat --ndir 6
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--dat", required=True)
    ap.add_argument("--ndir", type=int, default=6,
                    help="how many of the widest principal directions to probe")
    ap.add_argument("--max-sigma", type=float, default=12.0)
    ap.add_argument("--points", type=int, default=25)
    ap.add_argument("--discard", type=float, default=0.4)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    import emcee
    from core.format import load_config
    from core.mcmc.log_prob import LogProbability
    from core.optimize.loss import LossConfig
    from core.optimize.objective import INVALID_LOSS, point_source_loss
    from core.optimize.problem import OptProblem
    from core.optimize.scene import build_obs
    from core.parallel import get_pool_context

    cfg, _ = load_config([args.dat], backend="cpu", with_defaults=True)
    problem = OptProblem(cfg)
    obs = build_obs(cfg)
    loss_cfg = LossConfig.from_cfg(cfg)
    lp = LogProbability(problem, obs, loss_cfg, "cpu",
                        auto_check=bool(cfg.algorithm.get("auto_check", True)))

    b = emcee.backends.HDFBackend(os.path.join(args.run_dir, "mcmc_chain.h5"),
                                  read_only=True)
    c = b.get_chain()
    flat = c[int(c.shape[0] * args.discard):].reshape(-1, c.shape[2])
    mu = flat.mean(axis=0)
    cov = np.cov(flat, rowvar=False)
    ev, evec = np.linalg.eigh(cov)
    order = np.argsort(-ev)
    ev, evec = ev[order], evec[:, order]

    lo = np.array([d.lo for d in problem.dims])
    hi = np.array([d.hi for d in problem.dims])
    n_obs = getattr(obs, "n", None)

    print(f"{os.path.basename(args.run_dir.rstrip('/'))}: {c.shape[0]} steps, "
          f"ndim={c.shape[2]}, probing {args.ndir} widest directions")
    print(f"  observed images: {n_obs}   "
          f"missing_img_penalty = {cfg.algorithm.get('missing_img_penalty')}")

    base = float(lp(mu))
    print(f"  log-prob at the posterior mean: {base:.6g}\n")
    print(f"  {'dir':>4}{'sigma':>12}{'chi2+1 at':>12}{'penalty at':>13}  verdict")

    pool = get_pool_context().Pool(args.workers) if args.workers > 1 else None
    try:
        for k in range(min(args.ndir, len(ev))):
            sd = float(np.sqrt(max(ev[k], 0)))
            if sd <= 0:
                continue
            v = evec[:, k]
            ts = np.linspace(0.25, args.max_sigma, args.points)
            pts = [np.clip(mu + t * sd * v, lo, hi) for t in ts]
            vals = (pool.map(lp, pts) if pool
                    else [float(lp(p)) for p in pts])
            vals = np.asarray(vals, dtype=float)

            # chi2 rise of 1 == log-prob drop of 0.5
            d_chi2 = next((t for t, x in zip(ts, vals)
                           if np.isfinite(x) and (base - x) >= 0.5), None)
            # the penalty is ~1e7, so its onset is unmistakable against a chi2
            # of order unity: either a huge jump, or -inf (no solution at all)
            d_wall = next((t for t, x in zip(ts, vals)
                           if (not np.isfinite(x)) or (base - x) > 1e4), None)

            if d_wall is None:
                verdict = "chi2-limited (no wall within probe)"
            elif d_chi2 is not None and d_wall > 3 * d_chi2:
                verdict = f"chi2-limited (wall {d_wall/max(d_chi2,1e-9):.0f}x further out)"
            else:
                verdict = "WALL-LIMITED: this width is a prior, not a measurement"
            print(f"  {k:>4}{sd:>12.4g}"
                  f"{('%.2f' % d_chi2) if d_chi2 else '   >%.0f' % args.max_sigma:>12}"
                  f"{('%.2f' % d_wall) if d_wall else '   >%.0f' % args.max_sigma:>13}"
                  f"  {verdict}")
    finally:
        if pool is not None:
            pool.close(); pool.join()
    print("\n  distances are in units of that direction's posterior sigma")
    return 0


if __name__ == "__main__":
    sys.exit(main())
