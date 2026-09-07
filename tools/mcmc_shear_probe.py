"""Does straightening the ridge actually speed up a real chain?

Fits a :class:`core.mcmc.shear.ShearMap` to an existing chain, then runs the
same sampler from the same ensemble both with and without it and compares
mixing.  Both chains are mapped back to the original parameters before ESJD is
measured, so the comparison is in the coordinates that get reported -- a
reparameterization that only looks fast in its own coordinates has bought
nothing.

usage::

    python3 tools/mcmc_shear_probe.py runs/mcmc/m3 --dat wide/m3.dat \
        --steps 40 --workers 8 --ndrv 1,2,3
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np


def mixing(chain_x, ndim):
    """ESJD/var and the AR(1) tau it implies, in original coordinates."""
    var = np.var(chain_x.reshape(-1, ndim), axis=0)
    var[var <= 0] = np.nan
    step2 = np.mean(np.diff(chain_x, axis=0) ** 2, axis=(0, 1))
    e = float(np.nanmedian(step2 / var))
    return e, (4.0 / e - 1.0 if e > 0 else np.inf)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--dat", required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ndrv", default="1,2,3")
    ap.add_argument("--deg", default="2,3")
    ap.add_argument("--discard", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20260825)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    import emcee
    import h5py

    from core.format import load_config
    from core.mcmc.log_prob import LogProbability
    from core.mcmc.shear import ShearedLogProb, ShearMap
    from core.optimize.loss import LossConfig
    from core.optimize.problem import OptProblem
    from core.optimize.scene import build_obs
    from core.parallel import get_pool_context

    cfg, _ = load_config([args.dat], backend="cpu", with_defaults=True)
    problem = OptProblem(cfg)
    logp = LogProbability(problem, build_obs(cfg), LossConfig.from_cfg(cfg), "cpu",
                          auto_check=False)

    with h5py.File(os.path.join(args.run_dir, "mcmc_chain.h5"), "r") as f:
        g = f[list(f.keys())[0]]
        it = int(g.attrs.get("iteration", 0))
        chain = np.array(g["chain"][:it])
    state = chain[it - 1]
    nwalkers, ndim = state.shape
    flat = chain[int(it * args.discard):].reshape(-1, ndim)

    name = os.path.basename(os.path.normpath(args.run_dir))
    print(f"\n{name}: {nwalkers} walkers x {ndim} dims, {args.steps} steps per "
          f"variant, shear fit on {len(flat)} samples", flush=True)
    print("\n  coordinates      accept   ESJD/var    tau_AR1   s/step   "
          "s per independent sample", flush=True)

    ctx = get_pool_context()
    rows = []
    with ctx.Pool(processes=args.workers) as pool:

        def run(label, fn, x0, back):
            s = emcee.EnsembleSampler(nwalkers, ndim, fn,
                                      moves=[(emcee.moves.DEMove(), 0.9),
                                             (emcee.moves.DEMove(gamma0=1.0), 0.1)],
                                      pool=pool)
            s.random_state = np.random.RandomState(args.seed).get_state()
            t0 = time.time()
            s.run_mcmc(x0, args.steps, progress=False)
            dt = (time.time() - t0) / args.steps
            ch = s.get_chain()
            cx = back(ch) if back else ch
            e, tau = mixing(cx, ndim)
            acc = float(np.mean(s.acceptance_fraction))
            rows.append((label, acc, e, tau, dt, tau * dt))
            print(f"  {label:<15} {acc:6.3f}  {e:9.5f}  {tau:9.1f}  {dt:7.2f}   "
                  f"{tau * dt:10.0f} s", flush=True)

        run("raw (control)", logp, state.copy(), None)

        for nd in [int(v) for v in args.ndrv.split(",")]:
            for dg in [int(v) for v in args.deg.split(",")]:
                if nd >= ndim:
                    continue
                sh = ShearMap.fit(flat, ndrv=nd, deg=dg)
                y0 = sh.forward(state)
                back = (lambda ch, sh=sh: sh.inverse(
                    ch.reshape(-1, ndim)).reshape(ch.shape))
                run(f"shear d={nd} p={dg}", ShearedLogProb(logp, sh), y0, back)

    rows.sort(key=lambda r: r[5])
    best = rows[0]
    ctrl = next(r for r in rows if r[0] == "raw (control)")
    print(f"\n  cheapest: {best[0]} at {best[5]:.0f} s per independent sample", flush=True)
    if best[0] != "raw (control)":
        print(f"  raw coordinates cost {ctrl[5]:.0f} s -> "
              f"{ctrl[5] / best[5]:.1f}x speedup from straightening the ridge", flush=True)
    else:
        print("  no reparameterization tried beat the raw coordinates", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
