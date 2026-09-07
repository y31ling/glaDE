#!/usr/bin/env python3
"""Is the chain still burning in, or is the model unidentifiable?

Reads an emcee HDF5 checkpoint (the file GLADE's MCMC_CHECKPOINT writes) plus the
{lo,hi} prior box, and reports, per principal direction of the posterior, how much
of the *prior* box that direction fills.  A direction that fills the box is not
being sampled badly -- it is unconstrained by the data, and no amount of extra
steps or better moves will shrink it.

  usage: mcmc_identifiability.py CHAIN.h5 --lo a,b,c... --hi a,b,c...
         mcmc_identifiability.py CHAIN.h5 --dat model.dat      (reads the box from GLADE)
"""
import argparse, sys
import numpy as np


def analyse(chain, lo, hi, discard_frac=0.5, label=None):
    n = chain.shape[0]
    X = chain[int(n * discard_frac):].reshape(-1, chain.shape[2])
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    width = hi - lo
    prior_sd = width / np.sqrt(12.0)               # sd of U(lo, hi)

    print(f"steps={n}  walkers={chain.shape[1]}  ndim={chain.shape[2]}  "
          f"(analysing the last {100*(1-discard_frac):.0f}%)\n")

    # ---- per-parameter -----------------------------------------------------
    post_sd = X.std(axis=0)
    r = post_sd / prior_sd
    print("per-parameter  posterior_sd / prior_sd   (-> 1.00 means the data say nothing)")
    order = np.argsort(-r)
    for i in order:
        nm = label[i] if label else f"p{i}"
        bar = "#" * int(round(40 * min(r[i], 1.0)))
        flag = "  UNCONSTRAINED" if r[i] > 0.5 else ("  weak" if r[i] > 0.2 else "")
        print(f"  {nm:>18} {r[i]:6.3f} |{bar:<40}|{flag}")
    print(f"\n  {int(np.sum(r > 0.5))}/{len(r)} parameters are prior-dominated (ratio > 0.5)")

    # ---- principal directions ---------------------------------------------
    # work in units of the prior box so the eigenbasis is scale-free
    Z = (X - X.mean(0)) / prior_sd
    ev = np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]
    sd = np.sqrt(np.maximum(ev, 0))
    print("\nprincipal directions (sd in units of the prior sd), largest first:")
    print("  " + "  ".join(f"{v:5.2f}" for v in sd))
    print(f"  {int(np.sum(sd > 0.5))}/{len(sd)} directions fill more than half the prior box")
    print(f"  effective number of constrained directions ~ {int(np.sum(sd < 0.2))}")

    # ---- is it still inflating? -------------------------------------------
    print("\nensemble width by fifth of the chain (mean over dims, units of prior sd):")
    k = n // 5
    w = [np.mean(chain[b*k:(b+1)*k].reshape(-1, chain.shape[2]).std(0) / prior_sd)
         for b in range(5)]
    print("  " + "  ".join(f"{v:6.3f}" for v in w) +
          "   growth: " + "  ".join(f"{w[i+1]/w[i]:4.2f}" for i in range(4)))
    if w[-1] / w[-2] > 1.05 and sd.max() < 0.9:
        print("  -> still inflating and not yet at the box: genuine burn-in remains")
    elif sd.max() > 0.9:
        print("  -> the widest directions have reached the prior box: "
              "those parameters are UNIDENTIFIED, not unconverged")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chain")
    ap.add_argument("--lo"); ap.add_argument("--hi"); ap.add_argument("--dat")
    ap.add_argument("--discard", type=float, default=0.5)
    a = ap.parse_args()

    import h5py
    with h5py.File(a.chain, "r") as f:
        g = f["mcmc"]
        chain = np.array(g["chain"][:int(g.attrs["iteration"])])

    if a.dat:
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from core.format import load_config                 # noqa
        from core.optimize.problem import OptProblem        # noqa
        cfg, _issues = load_config([a.dat], backend="cpu", with_defaults=True)
        prob = OptProblem(cfg)
        lo = [b[0] for b in prob.bounds]; hi = [b[1] for b in prob.bounds]
        labels = [d.label for d in prob.dims]
        label = labels
    else:
        lo = [float(x) for x in a.lo.split(",")]
        hi = [float(x) for x in a.hi.split(",")]
        label = None
    analyse(chain, lo, hi, a.discard, label)


if __name__ == "__main__":
    main()
