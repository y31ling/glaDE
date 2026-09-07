"""Is the likelihood surface smooth at the scale the sampler has to move?

Written because every wide-prior chain shows the same pattern: acceptance falls
monotonically (0.09 -> 0.007 over 1600 steps) while the ensemble is still
inflating.  The usual reading of that is "the proposal is too big", but DE
proposals scale *with* the ensemble, so a cloud that is still growing should be
proposing conservatively, not wildly.  The other explanation is that the target
itself is rough -- that log-prob has structure at scales far below one sigma --
in which case no proposal size rescues acceptance and a longer run does not
either.

That is a real possibility for this system rather than a fishing expedition:
Img1 sits on a fold (lambda_t = -0.0042, magnification ~240), and the two
engines already disagree by 40% in mu there because a 1.5 microarcsec shift in
the root position is enough.  A magnification that hypersensitive makes the
magnitude chi2 a rough function of the lens parameters.

Method: walk a straight line through a posterior draw along a direction the
sampler must move along (a leading principal component of the chain), sampling
it at a sequence of decreasing spacings.  A smooth function's mean |delta logp|
between neighbours shrinks in proportion to the spacing.  A rough one bottoms
out at a noise floor -- and that floor, compared with 1, is exactly the
acceptance ceiling: proposals below it are accepted or rejected by numerical
noise rather than by the data.

usage::

    python3 tools/mcmc_roughness.py runs/mcmc/m3 --dat wide/m3.dat --workers 8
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
    ap.add_argument("--pc", type=int, default=0, help="which principal component to walk")
    ap.add_argument("--npts", type=int, default=41, help="points per scale")
    ap.add_argument("--scales", default="1,0.25,0.0625,0.015625,0.00390625",
                    help="half-widths of the walk, in units of the sigma along --pc")
    ap.add_argument("--discard", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260825)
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
    logp = LogProbability(problem, build_obs(cfg), LossConfig.from_cfg(cfg), "cpu",
                          auto_check=False)

    path = os.path.join(args.run_dir, "mcmc_chain.h5")
    with h5py.File(path, "r") as f:
        g = f[list(f.keys())[0]]
        it = int(g.attrs.get("iteration", 0))
        chain = np.array(g["chain"][:it])                    # (steps, walkers, ndim)
    keep = int(it * args.discard)
    flat = chain[keep:].reshape(-1, chain.shape[2])
    ndim = flat.shape[1]

    # Direction: a principal component of the posterior cloud.  PC0 is the
    # direction the ensemble is widest along, i.e. the one a DE proposal is most
    # likely to be drawn along, so it is where roughness costs the most.
    c = flat - flat.mean(axis=0)
    _, sv, vt = np.linalg.svd(c, full_matrices=False)
    evec = vt[args.pc]
    sd = float(sv[args.pc] / np.sqrt(max(1, c.shape[0] - 1)))

    rng = np.random.default_rng(args.seed)
    x0 = flat[rng.integers(len(flat))].copy()

    scales = [float(s) for s in args.scales.split(",")]
    pts, tags = [], []
    for si, s in enumerate(scales):
        h = s * sd
        ts = np.linspace(-h, h, args.npts)
        for t in ts:
            pts.append(x0 + t * evec)
            tags.append(si)
    pts = np.array(pts)

    ctx = get_pool_context()
    with ctx.Pool(processes=args.workers) as pool:
        vals = np.array(pool.map(logp, list(pts)))

    print(f"\n{os.path.basename(os.path.normpath(args.run_dir))}: "
          f"log-prob along posterior PC{args.pc} of {ndim} dims")
    print(f"  {len(flat)} samples from the last {int(100*(1-args.discard))}% "
          f"of {it} steps;  sigma along this direction = {sd:.6g}")
    print(f"  centre log-prob = {logp(x0):.6g}", flush=True)
    print("\n     halfwidth   spacing h    mean|dlogp|   max|dlogp|  "
          "smooth-predicted   ratio  finite", flush=True)
    ref = None
    for si, s in enumerate(scales):
        v = vals[np.array(tags) == si]
        h = 2.0 * s * sd / (args.npts - 1)
        fin = np.isfinite(v)
        if fin.sum() < 3:
            print(f"  {s:10.3e} {h:11.3e}   (only {fin.sum()} finite points)")
            continue
        d = np.abs(np.diff(v[fin]))
        d = d[np.isfinite(d)]
        md, xd = float(np.mean(d)), float(np.max(d))
        # A smooth function sampled at spacing h has |dlogp| ~ h*|grad|; halving
        # the spacing halves it.  Extrapolate that from the widest scale.
        if ref is None:
            ref = (md, h)
            pred = md
        else:
            pred = ref[0] * (h / ref[1])
        print(f"  {s:10.3e} {h:11.3e}   {md:11.4g}  {xd:11.4g}  "
              f"{pred:15.4g}  {md/pred if pred > 0 else np.inf:7.1f}  "
              f"{fin.sum()}/{len(v)}", flush=True)

    # The acceptance consequence, stated directly.
    v_fine = vals[np.array(tags) == len(scales) - 1]
    v_fine = v_fine[np.isfinite(v_fine)]
    if len(v_fine) > 3:
        floor = float(np.mean(np.abs(np.diff(v_fine))))
        print(f"\n  noise floor at the finest spacing: mean |dlogp| = {floor:.4g}", flush=True)
        if floor > 0.5:
            print("  -> the surface is ROUGH: neighbouring points a tiny fraction of a", flush=True)
            print("     sigma apart differ by more than a 1-sigma worth of log-prob.", flush=True)
            print("     Acceptance is then set by this noise, not by the proposal size,", flush=True)
            print("     and running longer cannot fix it.", flush=True)
        else:
            print("  -> the surface is SMOOTH at this scale; low acceptance is the", flush=True)
            print("     proposal/geometry, not the likelihood.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
