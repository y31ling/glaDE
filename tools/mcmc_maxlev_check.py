"""Re-evaluate posterior samples at a finer grid than they were sampled on.

The chains run at ``maxlev = 4`` because it is ~4x cheaper than 6. That was
justified by a measurement -- maxlev 4 and 6 agreed to 8e-11 with a correlation
of 1.000000 -- but the measurement was taken over the *old*, narrow posterior
around the report's pinned solutions. The wide-prior runs have since moved
several models a long way (m3's loss went 186.75 -> ~3), so the region being
sampled is not the region that equivalence was established on, and it has to be
re-established where the samples actually are.

What would invalidate the run is not a constant offset -- that cancels in every
posterior ratio -- but *scatter*: if the difference between the two grids varies
by more than ~0.5 in log-prob across the posterior, the sampled density differs
from the fine-grid density by an amount comparable to a 1-sigma contour, and the
error bars are the grid's rather than the data's.

usage::

    python3 tools/mcmc_maxlev_check.py runs/mcmc/m3 --dat wide/m3.dat \
        --maxlev 6 --n 200 --workers 16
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
    ap.add_argument("--maxlev", type=float, default=6.0)
    ap.add_argument("--n", type=int, default=200, help="posterior draws to re-evaluate")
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

    def build(maxlev):
        cfg, _ = load_config([args.dat], backend="cpu", with_defaults=True)
        if maxlev is not None:
            cfg.grid["maxlev"] = float(maxlev)
        problem = OptProblem(cfg)
        return LogProbability(problem, build_obs(cfg), LossConfig.from_cfg(cfg),
                              "cpu",
                              auto_check=bool(cfg.algorithm.get("auto_check", True))), cfg

    coarse, cfg0 = build(None)
    fine, cfg1 = build(args.maxlev)
    lv0 = cfg0.grid["maxlev"]
    print(f"{os.path.basename(args.run_dir.rstrip('/'))}: "
          f"maxlev {lv0:g} (as sampled)  vs  {cfg1.grid['maxlev']:g}")

    with h5py.File(os.path.join(args.run_dir, "mcmc_chain.h5"), "r") as f:
        g = f["mcmc"]
        it = int(g.attrs["iteration"])
        chain = g["chain"][:it]
    flat = chain[int(it * args.discard):].reshape(-1, chain.shape[2])
    rng = np.random.default_rng(args.seed)
    pick = flat[rng.choice(len(flat), size=min(args.n, len(flat)), replace=False)]
    print(f"  {len(pick)} draws from the last {100*(1-args.discard):.0f}% "
          f"of {it} steps")

    pool = get_pool_context().Pool(args.workers)
    try:
        a = np.array(pool.map(coarse, list(pick)), dtype=float)
        b = np.array(pool.map(fine, list(pick)), dtype=float)
    finally:
        pool.close(); pool.join()

    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 2:
        print("  [warn] too few finite pairs to compare")
        return 1
    d = b[ok] - a[ok]
    print(f"  finite on both grids: {int(ok.sum())}/{len(pick)}"
          f"{'   [warn] the two grids disagree on feasibility' if ok.sum() < len(pick) else ''}")
    print(f"  log-prob difference (fine - coarse):")
    print(f"    mean {d.mean():+.4g}   sd {d.std():.4g}   "
          f"max |diff| {np.abs(d).max():.4g}")
    print(f"    correlation of the two log-probs: {np.corrcoef(a[ok], b[ok])[0,1]:.8f}")
    # A constant offset cancels in every posterior ratio; only the scatter moves
    # the shape of the density, so that is what the verdict is based on.
    sd = float(d.std())
    verdict = ("the coarse grid reproduces the fine one across this posterior"
               if sd < 0.1 else
               "borderline: re-check the final intervals on the fine grid"
               if sd < 0.5 else
               "FAILS: the sampled density differs from the fine-grid density "
               "by ~1 sigma; these error bars are the grid's, not the data's")
    print(f"  scatter is what matters (offsets cancel): sd = {sd:.4g} -> {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
