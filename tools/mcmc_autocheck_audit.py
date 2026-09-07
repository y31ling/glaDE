#!/usr/bin/env python3
"""Run the micro-image audit on posterior draws that were sampled without it.

``auto_check = 2`` is the guard against a specific class of fake solution: a
lensing configuration whose predicted flux is taken from a single root when the
observable is the sum |mu| over all roots inside the PSF, which lets a compact
perturber appear to fix an image that it does not fix. The upstream searches all
ran with it on, so it belongs in the likelihood.

It cannot be afforded inside the chain for every model. Measured at each seed,
it changes the loss by *nothing* while costing up to 40x per evaluation:

    m21   8.3 s -> 333.6 s   (40.1x)     m31, m311, m312, m2, m1: ~1.0x
    m313  3.9 s -> 28.8 s     (7.4x)
    m22   3.9 s ->  68.0 s    (17.3x)

The cost tracks the subhalo count: the three models with >=3 subhaloes all
trigger, the ones with <=1 never do.  (An earlier version of this table had m22
at 1.0x -- that was measured on the DE path, where ``Objective`` keeps
``int(auto_check)`` and level 2 gets ``apply_loss_gate=2``.  ``LogProbability``
collapses the level to a bool, so on the MCMC path the audit is gated only by
``find_compact_perturbers`` and 2 behaves exactly like 1.)

At 334 s an evaluation, m21 needs ~45 minutes per step and would take about 83
days for one chain. So those three models sample with the audit off and are
audited here instead.

That substitution is only valid if the audit would not have rejected the region
being sampled, which is exactly what this measures: draw from the posterior,
score each draw both ways, and report how many draws the audit moves. Nothing
moving means the cheap likelihood was the same distribution. A significant
fraction moving means the posterior includes configurations the audit rejects,
and it has to be re-run -- the numbers here say which.

usage::

    python3 tools/mcmc_autocheck_audit.py runs/mcmc/m21 --dat wide/m21.dat \
        --n 150 --workers 16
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
    ap.add_argument("--audit-level", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--discard", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20260824)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    import h5py

    from core.format import load_config
    from core.mcmc.log_prob import LogProbability
    from core.optimize.loss import LossConfig
    from core.optimize.problem import OptProblem
    from core.optimize.scene import build_obs
    from core.parallel import get_pool_context

    cfg, _ = load_config([args.dat], backend="cpu", with_defaults=True)
    problem = OptProblem(cfg)
    obs = build_obs(cfg)
    loss_cfg = LossConfig.from_cfg(cfg)
    as_sampled = float(cfg.algorithm.get("auto_check", 0) or 0)
    cheap = LogProbability(problem, obs, loss_cfg, "cpu", auto_check=as_sampled)
    audit = LogProbability(problem, obs, loss_cfg, "cpu",
                           auto_check=args.audit_level)

    with h5py.File(os.path.join(args.run_dir, "mcmc_chain.h5"), "r") as f:
        g = f["mcmc"]
        it = int(g.attrs["iteration"])
        chain = g["chain"][:it]
    flat = chain[int(it * args.discard):].reshape(-1, chain.shape[2])
    rng = np.random.default_rng(args.seed)
    pick = flat[rng.choice(len(flat), size=min(args.n, len(flat)), replace=False)]

    print(f"{os.path.basename(args.run_dir.rstrip('/'))}: auto_check "
          f"{as_sampled:g} (as sampled) vs {args.audit_level:g} (audit), "
          f"{len(pick)} draws of {it} steps")

    pool = get_pool_context().Pool(args.workers)
    try:
        a = np.array(pool.map(cheap, list(pick)), dtype=float)
        b = np.array(pool.map(audit, list(pick)), dtype=float)
    finally:
        pool.close(); pool.join()

    d = b - a
    # The audit can only ever make a model look worse, so any move is a rejection.
    moved = np.abs(d) > 1e-6
    killed = (~np.isfinite(b)) & np.isfinite(a)
    big = np.isfinite(d) & (d < -0.5)
    print(f"  draws the audit leaves untouched : {int((~moved).sum())}/{len(pick)}"
          f"  ({100*(~moved).mean():.1f}%)")
    print(f"  draws it moves at all            : {int(moved.sum())}")
    print(f"  draws it moves by > 0.5 log-prob : {int(big.sum())}")
    print(f"  draws it rejects outright (-inf) : {int(killed.sum())}")
    if moved.any():
        dm = d[moved & np.isfinite(d)]
        if dm.size:
            print(f"  among moved: median {np.median(dm):+.4g}, "
                  f"worst {dm.min():+.4g}")
    frac = float((big | killed).mean())
    print(f"  verdict: {'the cheap likelihood is the same distribution here' if frac == 0 else f'{100*frac:.1f}% of the posterior is affected -- re-run this model with the audit on'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
