#!/usr/bin/env python3
"""Re-seed a wide-prior run at the best point its own chain has found.

Some of the report's triptych results are constrained optima, not free ones:
the run that produced them held parameters fixed or capped that the wide-prior
config opens. Started from such a point, the chain does not sample -- it spends
its whole budget climbing. Measured on m3 (report loss 186.75): over 253 steps
the log-prob rose from -88 to -31 and was still rising, while segment acceptance
fell 0.287 -> 0.033, ESJD/var fell 0.090 -> 0.0068 and tau rose 44 -> 589. That
is an ensemble being dragged along a curving ridge: the walkers spread far apart
*along* the ridge, so their differences -- which is what a DE proposal is made
of -- point off it, and almost nothing is accepted.

The fix is to stop asking the sampler to do optimisation. Take the best point the
chain found, write it back as the seed, and start again: the Laplace init then
builds its covariance at a point that is actually near the mode, with the ridge
direction in the covariance rather than across it.

Starting somewhere better cannot bias the result: a Markov chain's stationary
distribution does not depend on where it started, and starting at the mode is
the textbook choice. What must still hold is the ordinary requirement -- that
the segment finally *analysed* comes after the chain has converged, which is
what tools/mcmc_diag.py is for. So: iterate re-seeds while the log-prob is still
climbing, then let the last chain run out and discard its burn-in as usual.

usage::

    python3 tools/reseed_from_chain.py runs/mcmc/m3 --dat wide/m3.dat \\
        --seed wide/m3.seed [--apply]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--dat", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--apply", action="store_true",
                    help="write the new seed and move the chain aside; without "
                         "this the tool only reports what it would do")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    sys.path.insert(0, os.path.join(root, "webui"))
    import h5py

    from core.format import load_config
    from core.optimize.problem import OptProblem
    from runjob import _seed_from_params

    cfg, _ = load_config([args.dat], backend="cpu", with_defaults=True)
    problem = OptProblem(cfg)
    old = _seed_from_params(args.seed, problem)

    h5 = os.path.join(args.run_dir, "mcmc_chain.h5")
    with h5py.File(h5, "r") as f:
        g = f["mcmc"]
        it = int(g.attrs["iteration"])
        chain, lp = g["chain"][:it], g["log_prob"][:it]
    k = np.unravel_index(np.argmax(lp), lp.shape)
    best = chain[k[0], k[1]]

    print(f"{os.path.basename(args.run_dir.rstrip('/'))}: {it} steps")
    # Not the seed: the walkers are already scattered around it at step 0, so
    # this is strictly worse than the seed point itself and must not be read as
    # the seed's own score (m1's seed is 3.8e-06 while its initial cloud's best
    # is 0.814 -- a factor of 2e5). It is the right baseline for "has the chain
    # improved on where it started", which is what this tool decides on.
    print(f"  initial cloud logp = {float(np.max(lp[0])):>12.4f}  "
          f"(best walker at step 0, NOT the seed point)")
    print(f"  chain best    logp = {float(lp.max()):>12.4f}  "
          f"at step {k[0]}, walker {k[1]}")
    print(f"  improvement        = {float(lp.max() - np.max(lp[0])):>12.4f} "
          f"log-units  (loss {-2*float(np.max(lp[0])):.4g} -> "
          f"{-2*float(lp.max()):.4g})")

    moved = [(d.label, (10 ** old[i]) if d.log else old[i],
              (10 ** best[i]) if d.log else best[i])
             for i, d in enumerate(problem.dims)]
    print(f"\n  {'param':<14}{'old seed':>14}{'new seed':>14}{'change':>10}")
    for nm, a, b in moved:
        rel = (b - a) / abs(a) if a else float("nan")
        print(f"  {nm:<14}{a:>14.6g}{b:>14.6g}{100*rel:>9.1f}%")

    if not args.apply:
        print("\n  (dry run -- pass --apply to write it)")
        return 0

    stamp = time.strftime("%Y%m%d_%H%M%S")
    shutil.copy2(args.seed, f"{args.seed}.{stamp}.bak")
    with open(args.seed, "w", encoding="utf-8") as fh:
        fh.write(f"# seed for {os.path.basename(args.dat)}, re-seeded from "
                 f"{h5} at step {k[0]} (logp {float(lp.max()):.6g}, was "
                 f"{float(np.max(lp[0])):.6g})\n")
        for nm, _a, b in moved:
            fh.write(f"{nm} = {b:.12g}\n")
    print(f"\n  wrote {args.seed}  (previous kept as {args.seed}.{stamp}.bak)")

    # The chain has to go, not just be ignored: emcee resumes from the backend,
    # so leaving it in place would silently continue the old ensemble.
    keep = os.path.join(os.path.dirname(args.run_dir.rstrip("/")),
                        "abandoned_reseed")
    os.makedirs(keep, exist_ok=True)
    dest = os.path.join(keep, f"{os.path.basename(args.run_dir.rstrip('/'))}"
                              f"_{stamp}.h5")
    shutil.move(h5, dest)
    print(f"  moved the chain to {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
