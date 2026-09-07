"""Which emcee move actually moves these chains?

The wide-prior runs all converge to the same pathology: acceptance decays to
~0.007 and ESJD/var to ~0.0017, which for an AR(1) process is tau ~ 2400 steps.
At 6 s/step that is a week per independent sample and the quoted intervals are
burn-in transients, not the posterior.

The cause is not a rough likelihood (measured: smooth, tools/mcmc_roughness.py)
and not the proposal scale in the naive sense.  It is curvature.  Along the
posterior's leading principal component the marginal sigma is ~17x the distance
over which log-prob falls by 0.5.  Every red-blue proposal is a straight chord
between two walkers, so a chord long enough to travel along the ridge is far
too long across it, and one short enough to stay on the ridge barely moves.
Rescaling gamma0 slides along that trade-off; it does not escape it.

This measures the trade-off directly instead of arguing about it.  Each
candidate move starts from the *same* ensemble -- the final state of the real
chain, so the geometry is the production geometry and not a Laplace ball -- and
is scored by the only figure of merit that matters:

    seconds per independent sample = tau * seconds per step

with tau = 4/E - 1 for E = ESJD / var, the AR(1) relation.  Acceptance is
reported too but is not the objective: a move can accept 60% of proposals by
taking steps too small to matter.

usage::

    python3 tools/mcmc_move_bakeoff.py runs/mcmc/m3 --dat wide/m3.dat \
        --steps 30 --workers 8
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--dat", required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="", help="comma-separated subset of move names")
    ap.add_argument("--seed", type=int, default=20260825)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    import emcee
    import h5py

    from core.format import load_config
    from core.mcmc.log_prob import LogProbability
    from core.optimize.loss import LossConfig
    from core.optimize.problem import OptProblem
    from core.optimize.scene import build_obs
    from core.parallel import get_pool_context

    cfg, _ = load_config([args.dat], backend="cpu", with_defaults=True)
    problem = OptProblem(cfg)
    logp = LogProbability(problem, build_obs(cfg), LossConfig.from_cfg(cfg), "cpu",
                          auto_check=False)

    path = os.path.join(args.run_dir, "mcmc_chain.h5")
    with h5py.File(path, "r") as f:
        g = f[list(f.keys())[0]]
        it = int(g.attrs.get("iteration", 0))
        state = np.array(g["chain"][it - 1])          # (walkers, ndim)
    nwalkers, ndim = state.shape
    var0 = np.var(state, axis=0)
    var0[var0 <= 0] = np.nan

    M = emcee.moves
    from core.mcmc.moves import LocalDEMove
    candidates = {
        "de-default":      [(M.DEMove(), 1.0)],
        "de-0.30":         [(M.DEMove(gamma0=0.30), 1.0)],
        "de-0.20":         [(M.DEMove(gamma0=0.20), 1.0)],
        "de-0.15":         [(M.DEMove(gamma0=0.15), 1.0)],
        "de-0.10":         [(M.DEMove(gamma0=0.10), 1.0)],
        "de-0.07":         [(M.DEMove(gamma0=0.07), 1.0)],
        "de-0.05":         [(M.DEMove(gamma0=0.05), 1.0)],
        "de-0.03":         [(M.DEMove(gamma0=0.03), 1.0)],
        "snooker":         [(M.DESnookerMove(), 1.0)],
        "de+snooker":      [(M.DEMove(), 0.8), (M.DESnookerMove(), 0.2)],
        "kde":             [(M.KDEMove(), 1.0)],
        # What production actually runs: 10% of proposals go to a gamma0=1.0
        # component kept as the only basin-crossing probe.  It measures 0.000
        # acceptance here, so it is a 10% tax; whether that tax is worth paying
        # is a separate question from which gamma0 the working component uses.
        "production":      [(M.DEMove(), 0.9), (M.DEMove(gamma0=1.0), 0.1)],
        "prod-0.10":       [(M.DEMove(gamma0=0.10), 0.9), (M.DEMove(gamma0=1.0), 0.1)],
        "mix-0.10-0.33":   [(M.DEMove(gamma0=0.10), 0.5), (M.DEMove(), 0.5)],
        "stretch":         [(M.StretchMove(), 1.0)],
        # The good region is a thin curved sheet: a chord scan found dips of
        # 20-560 in log-prob between walkers ~1 ensemble-sd apart, with the
        # image count and the observed-image assignment unchanged the whole way,
        # so the cliff is geometry rather than a relabelling discontinuity.
        # Difference vectors between *nearby* walkers lie in that sheet's local
        # tangent plane; vectors between distant ones do not.
        "localde":         [(LocalDEMove(), 1.0)],
        "localde-k8":      [(LocalDEMove(k=8), 1.0)],
        "localde-k8-g1":   [(LocalDEMove(k=8, gamma0=1.0), 1.0)],
        "localde-k16-g1":  [(LocalDEMove(k=16, gamma0=1.0), 1.0)],
    }
    if args.only:
        want = [k.strip() for k in args.only.split(",")]
        candidates = {k: v for k, v in candidates.items() if k in want}

    name = os.path.basename(os.path.normpath(args.run_dir))
    print(f"\n{name}: {nwalkers} walkers x {ndim} dims, "
          f"{args.steps} steps per move, started from the chain's final state", flush=True)
    print("\n  move           accept   ESJD/var    tau_AR1   s/step   "
          "s per independent sample", flush=True)

    ctx = get_pool_context()
    rows = []
    with ctx.Pool(processes=args.workers) as pool:
        for label, mv in candidates.items():
            rng = np.random.default_rng(args.seed)
            s = emcee.EnsembleSampler(nwalkers, ndim, logp, moves=mv, pool=pool)
            s.random_state = np.random.RandomState(args.seed).get_state()
            t0 = time.time()
            s.run_mcmc(state.copy(), args.steps, progress=False)
            dt = (time.time() - t0) / args.steps
            ch = s.get_chain()                        # (steps, walkers, ndim)
            step2 = np.mean(np.diff(ch, axis=0) ** 2, axis=(0, 1))
            e = float(np.nanmedian(step2 / var0))
            acc = float(np.mean(s.acceptance_fraction))
            # AR(1): ESJD = 2 var (1 - rho)  =>  tau = (1+rho)/(1-rho) = 4/E - 1
            tau = (4.0 / e - 1.0) if e > 0 else np.inf
            cost = tau * dt
            rows.append((label, acc, e, tau, dt, cost))
            print(f"  {label:<13} {acc:6.3f}  {e:9.5f}  {tau:9.1f}  {dt:7.2f}   "
                  f"{cost:10.0f} s", flush=True)
            del s

    if not rows:
        return 0
    rows.sort(key=lambda r: r[5])
    best = rows[0]
    print(f"\n  cheapest: {best[0]} at {best[5]:.0f} s per independent sample", flush=True)
    # "production" is the mixture the runner actually builds; "de-default" is its
    # working component alone. Either is a fair baseline, but --only may exclude
    # both, so fall back to reporting the winner on its own rather than raising
    # StopIteration after the measurements are already paid for.
    base = next((r for r in rows if r[0] == "production"),
                next((r for r in rows if r[0] == "de-default"), None))
    if base is None:
        print("  (no baseline in this run -- pass production or de-default to compare)",
              flush=True)
    elif base[0] == best[0]:
        print("  the move already in production is the cheapest of those tried",
              flush=True)
    else:
        print(f"  baseline {base[0]} costs {base[5]:.0f} s  -> "
              f"{base[5] / best[5]:.1f}x speedup available "
              f"(ESJD/var {best[2] / base[2]:.2f}x)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
