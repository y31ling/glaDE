#!/usr/bin/env python3
"""Measure DE step size against expected squared jump distance, in the regime
that production will actually run in.

The whole point is the last clause. An earlier sweep of ``gamma0`` on this
problem picked 0.10, but it was run on an ensemble that was still inflating out
of a too-narrow start: the same ``gamma0`` then means a much larger *absolute*
jump than it does once the cloud has the right width, so the optimum measured
there does not transfer. Seeded correctly, gamma0=0.10 turned out to accept 52%
of proposals -- far above the ~23% a high-dimensional random walk wants -- and
to move only 0.012 of a posterior variance per step, which is tau ~ 340.

So: build the ensemble the way production builds it (Laplace curvature), then
run a few steps at each candidate from that same start and compare. ESJD is a
one-step statistic, so a short segment measures it honestly -- unlike tau, which
on an unmixed chain just returns N/8.5 and looks like a real number.

usage::

    python3 tools/mcmc_gamma_probe.py wide/m31.dat --seed wide/m31.seed \\
        --walkers 128 --steps 15 --workers 32
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dat")
    ap.add_argument("--seed", required=True, help="best_params.txt / .seed file")
    ap.add_argument("--walkers", type=int, default=128)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gammas", default="0.10,0.20,0.33,0.50")
    ap.add_argument("--rng", type=int, default=20260824)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    import emcee

    from core.format import load_config
    from core.mcmc.log_prob import LogProbability
    from core.mcmc.runner import _laplace_init
    from core.optimize.loss import LossConfig
    from core.optimize.problem import OptProblem
    from core.optimize.scene import build_obs
    from core.parallel import get_pool_context
    from webui.runjob import _seed_from_params

    cfg, _ = load_config([args.dat], backend="cpu", with_defaults=True)
    problem = OptProblem(cfg)
    obs = build_obs(cfg)
    loss_cfg = LossConfig.from_cfg(cfg)
    log_prob = LogProbability(problem, obs, loss_cfg, "cpu",
                              auto_check=bool(cfg.algorithm.get("auto_check", True)))
    best_x = _seed_from_params(args.seed, problem)

    lo = np.array([b[0] for b in problem.bounds], dtype=float)
    hi = np.array([b[1] for b in problem.bounds], dtype=float)
    ndim = len(lo)
    gammas = [float(g) for g in args.gammas.split(",")]

    pool = get_pool_context().Pool(args.workers)

    def logp(arr):
        return np.array(pool.map(log_prob, list(np.atleast_2d(arr))), dtype=float)

    try:
        rng = np.random.default_rng(args.rng)
        print(f"ndim={ndim}  walkers={args.walkers}  steps={args.steps}  "
              f"workers={args.workers}")
        init = _laplace_init(best_x, lo, hi, args.walkers, rng, logp, ndim)
        lp0 = logp(init)
        print(f"[probe] init: median logp={np.median(lp0):.4g}  "
              f"finite {int(np.isfinite(lp0).sum())}/{args.walkers}\n")

        print(f"  {'gamma0':>8}{'accept':>9}{'ESJD/var':>11}{'tau_AR1':>9}"
              f"{'sd growth':>11}  (from the same Laplace start)")
        results = []
        for g in gammas:
            s = emcee.EnsembleSampler(
                args.walkers, ndim, log_prob, pool=pool,
                moves=[(emcee.moves.DEMove(gamma0=g), 0.9),
                       (emcee.moves.DEMove(gamma0=1.0), 0.1)])
            # Same randomness for every candidate, so the comparison is the
            # step size and nothing else.
            np.random.seed(args.rng)
            s.run_mcmc(init.copy(), args.steps, progress=False)
            c = s.get_chain()                       # (steps, L, d)
            jumps = np.diff(c, axis=0)
            acc = float((np.abs(jumps).sum(axis=2) > 0).mean())
            esjd = (jumps ** 2).mean(axis=(0, 1))
            var = np.array([np.var(c[t], axis=0) for t in range(c.shape[0])]).mean(axis=0)
            r = esjd / np.maximum(var, 1e-300)
            rho = np.clip(1.0 - np.median(r) / 2.0, -0.999, 0.9999)
            tau = (1 + rho) / (1 - rho)
            q = max(2, c.shape[0] // 4)
            growth = float(np.median(
                np.array([c[t].std(axis=0) for t in range(c.shape[0])])[-q:].mean(axis=0)
                / np.maximum(np.array([c[t].std(axis=0)
                                       for t in range(c.shape[0])])[:q].mean(axis=0), 1e-300)))
            print(f"  {g:>8.2f}{acc:>9.3f}{np.median(r):>11.4f}{tau:>9.0f}"
                  f"{growth:>10.3f}x")
            results.append((g, acc, float(np.median(r)), tau))

        best = max(results, key=lambda t: t[2])
        print(f"\n  peak ESJD at gamma0={best[0]:.2f}  "
              f"(accept {best[1]:.3f}, tau_AR1 ~{best[3]:.0f})")
        print("  ESJD is per step; multiply steps by tau to read off the cost of "
              "one independent sample.")
    finally:
        pool.close(); pool.join()
    return 0


if __name__ == "__main__":
    sys.exit(main())
