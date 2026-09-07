"""Phase-2 sampling in straightened coordinates.

Phase 1 is the ordinary wide-prior chain.  It mixes badly -- tau_AR1 ~2400
steps -- because the posterior ridge is bent and emcee's proposals are straight
chords between walkers (see core/mcmc/shear.py for the measurements).  What
phase 1 *is* good for is telling us the shape of the bend, and that is all a
:class:`~core.mcmc.shear.ShearMap` needs.

This script fits the map to the phase-1 chain and re-runs the sampler in the
coordinates it defines, starting from the phase-1 ensemble so no burn-in is
repeated.  The map has unit Jacobian, so the target needs no correction and the
samples are the same posterior seen in different coordinates.

Two files come out of ``--out``:

``mcmc_shear.h5``
    the real checkpoint, in sheared coordinates; resuming reads this.
``mcmc_chain.h5``
    the same chain mapped back to the model's own parameters, written in
    emcee's HDF5 layout so ``mcmc_report.py``, ``mcmc_maxlev_check.py`` and
    ``mcmc_autocheck_audit.py`` read it with no changes at all.

usage::

    python3 tools/mcmc_shear_run.py runs/mcmc/m3 --dat wide/m3.dat \
        --steps 1600 --workers 16 --ndrv 1 --deg 2
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np


def write_mirror(path: str, chain_x, log_prob, accepted):
    """Write an emcee-layout HDF5 holding the chain in original coordinates."""
    import h5py
    tmp = path + ".tmp"
    steps, nwalkers, ndim = chain_x.shape
    with h5py.File(tmp, "w") as f:
        g = f.create_group("mcmc")
        g.attrs["version"] = "shear-mirror-1"
        g.attrs["nwalkers"] = nwalkers
        g.attrs["ndim"] = ndim
        g.attrs["has_blobs"] = False
        g.attrs["iteration"] = steps
        g.create_dataset("chain", data=chain_x, compression="gzip", compression_opts=1)
        g.create_dataset("log_prob", data=log_prob, compression="gzip", compression_opts=1)
        g.create_dataset("accepted", data=accepted)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pilot_dir")
    ap.add_argument("--dat", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--ndrv", type=int, default=1)
    ap.add_argument("--deg", type=int, default=2)
    ap.add_argument("--discard", type=float, default=0.5)
    ap.add_argument("--mirror-every", type=int, default=50)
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

    name = os.path.basename(os.path.normpath(args.pilot_dir))
    out = args.out or (os.path.normpath(args.pilot_dir) + "_shear")
    os.makedirs(out, exist_ok=True)
    ck = os.path.join(out, "mcmc_shear.h5")
    shear_path = os.path.join(out, "shear.npz")

    cfg, _ = load_config([args.dat], backend="cpu", with_defaults=True)
    problem = OptProblem(cfg)
    logp = LogProbability(
        problem, build_obs(cfg), LossConfig.from_cfg(cfg), "cpu",
        auto_check=bool(problem.cfg.algorithm.get("auto_check", True)))

    with h5py.File(os.path.join(args.pilot_dir, "mcmc_chain.h5"), "r") as f:
        g = f[list(f.keys())[0]]
        it = int(g.attrs.get("iteration", 0))
        pilot = np.array(g["chain"][:it])
    nwalkers, ndim = pilot.shape[1], pilot.shape[2]

    # The map must be frozen for the life of the chain.  Refitting on resume
    # would silently change the coordinate system mid-run: the stored steps and
    # the new ones would then describe different spaces and mixing them is not a
    # chain of anything.
    if os.path.exists(shear_path):
        d = np.load(shear_path)
        shear = ShearMap.from_dict({k: d[k] for k in d.files})
        print(f"[shear] reusing the map already fitted for this run "
              f"(ndrv={shear.ndrv}, deg={shear.deg})", flush=True)
    else:
        flat = pilot[int(it * args.discard):].reshape(-1, ndim)
        shear = ShearMap.fit(flat, ndrv=args.ndrv, deg=args.deg)
        np.savez(shear_path, **shear.to_dict())
        print(f"[shear] fitted on {len(flat)} pilot samples "
              f"(ndrv={args.ndrv}, deg={args.deg})", flush=True)

    store = emcee.backends.HDFBackend(ck)
    done = int(store.iteration) if store.initialized else 0
    remaining = max(0, args.steps - done)
    print(f"{name}: {nwalkers} walkers x {ndim} dims, {done}/{args.steps} steps "
          f"done -> {remaining} to run", flush=True)
    start = None if done else shear.forward(pilot[it - 1])

    pool = get_pool_context().Pool(args.workers) if args.workers != 1 else None
    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, ShearedLogProb(logp, shear), pool=pool, backend=store,
        moves=[(emcee.moves.DEMove(), 0.9), (emcee.moves.DEMove(gamma0=1.0), 0.1)])
    if start is not None:
        sampler.random_state = np.random.RandomState(args.seed).get_state()

    def mirror():
        ch = store.get_chain()
        lp = store.get_log_prob()
        if ch is None or len(ch) == 0:
            return
        x = shear.inverse(ch.reshape(-1, ndim)).reshape(ch.shape)
        write_mirror(os.path.join(out, "mcmc_chain.h5"), x, lp,
                     np.asarray(store.accepted))

    t0 = time.time()
    if remaining:
        n = 0
        for _ in sampler.sample(start, iterations=remaining, progress=False):
            n += 1
            if n % args.mirror_every == 0 or n == remaining:
                mirror()
                el = time.time() - t0
                print(f"  step {done + n}/{args.steps}  accept="
                      f"{np.mean(sampler.acceptance_fraction):.3f}  "
                      f"elapsed {el:.0f}s", flush=True)
    else:
        mirror()
    if pool is not None:
        pool.close()
        pool.join()
    print(f"[shear] wrote {os.path.join(out, 'mcmc_chain.h5')} "
          f"(original coordinates)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
