#!/usr/bin/env python3
"""Is this chain sampling, or still burning in? Statistics that do not assume
the chain has already mixed.

The usual answers -- ``acceptance_fraction`` and the integrated autocorrelation
time -- both mislead badly on an unmixed chain, and each cost a day here:

* ``sampler.acceptance_fraction`` is ``accepted / iteration`` over the whole
  backend, so it is a running average from step 1. A chain whose acceptance is
  collapsing still shows a comfortable number for hundreds of steps, and a
  restart with different settings shows the *old* settings' average. Segment
  acceptance -- counting coordinates that actually changed inside a window --
  is the only version that tracks what the sampler is doing now.
* tau on a chain that has not mixed returns almost exactly N/8.5 and grows in
  lockstep with the chain, which looks like a real measurement and is not one.

What does work on a short segment: ESJD (a one-step statistic, so it needs no
mixing assumption), the trend in the within-step ensemble spread (a cloud still
inflating is still burning in, full stop), and the trend in log-prob.

usage::

    python3 tools/mcmc_diag.py runs/mcmc/m3/mcmc_chain.h5 [--windows 6]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def load(path):
    import h5py
    with h5py.File(path, "r") as f:
        g = f["mcmc"]
        it = int(g.attrs["iteration"])
        return g["chain"][:it], g["log_prob"][:it]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chain", nargs="+", help="mcmc_chain.h5 files or run dirs")
    ap.add_argument("--windows", type=int, default=6)
    args = ap.parse_args()

    for raw in args.chain:
        path = raw if raw.endswith(".h5") else os.path.join(raw, "mcmc_chain.h5")
        name = os.path.basename(os.path.dirname(os.path.abspath(path)))
        try:
            c, lp = load(path)
        except Exception as exc:                                  # noqa: BLE001
            print(f"{name}: cannot read ({exc})")
            continue
        S, L, d = c.shape
        if S < 12:
            print(f"{name}: only {S} steps")
            continue
        print(f"\n{name}:  {S} steps x {L} walkers x {d} dim")
        print(f"  {'window':>13}{'accept':>9}{'ESJD/var':>10}{'tau_AR1':>9}"
              f"{'sd trend':>10}{'logp med':>10}")
        edges = np.linspace(0, S, args.windows + 1).astype(int)
        sd_all = np.array([c[t].std(axis=0) for t in range(S)])
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a < 3:
                continue
            seg = c[a:b]
            j = np.diff(seg, axis=0)
            acc = float((np.abs(j).sum(axis=2) > 0).mean())
            var = np.array([np.var(seg[t], axis=0) for t in range(seg.shape[0])]).mean(axis=0)
            r = float(np.median((j ** 2).mean(axis=(0, 1)) / np.maximum(var, 1e-300)))
            rho = min(max(1.0 - r / 2.0, -0.999), 0.9999)
            q = max(1, (b - a) // 3)
            trend = float(np.median(sd_all[b - q:b].mean(axis=0)
                                    / np.maximum(sd_all[a:a + q].mean(axis=0), 1e-300)))
            print(f"  {f'{a}-{b}':>13}{acc:>9.3f}{r:>10.4f}{(1+rho)/(1-rho):>9.0f}"
                  f"{trend:>9.3f}x{np.median(lp[a:b]):>10.3g}")

        q = max(3, S // 5)
        g = sd_all[-q:].mean(axis=0) / np.maximum(sd_all[:q].mean(axis=0), 1e-300)
        print(f"  overall: {int((g > 1.10).sum())}/{d} dims still inflating "
              f">10% (median {np.median(g):.3f}x), logp {np.median(lp[:q]):.3g} "
              f"-> {np.median(lp[-q:]):.3g}, best {lp.max():.4g}")
        # A stationary chain shows: flat acceptance, flat ESJD, sd trend ~1.00,
        # flat logp. Any of those still moving means the numbers above are
        # burn-in diagnostics, not posterior summaries.
    return 0


if __name__ == "__main__":
    sys.exit(main())
