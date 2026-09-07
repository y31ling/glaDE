"""The exact source-plane posterior for a pinned macro model.

Report appendix A shows that the same pinned macro model gives two completely
different triptychs depending on where the source is put, and that the two
source positions differ by 0.023 mas -- under 6% of Img1's positional error --
yet change chi2_pos by a factor of 42.  That figure has no MCMC in the usual
sense because every macro parameter is fixed.

But with the macro pinned the problem is two-dimensional, and in two dimensions
a grid *is* the posterior: no sampler, no autocorrelation, no convergence
question.  So this evaluates the loss over a grid in the source plane and
reports the map directly -- including where the true optimum sits relative to
the position the report used, which was fit to the four image positions only
while this loss also carries the magnitudes.

usage::

    python3 tools/source_plane_map.py --dat wide/m2.dat --seed wide/m2.seed \
        --half-mas 5 --n 121 --workers 12
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dat", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--half-mas", type=float, default=5.0)
    ap.add_argument("--n", type=int, default=121)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--npy", default="", help="also save the raw grid here")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)

    from core.format import load_config
    from core.mcmc.log_prob import LogProbability
    from core.optimize.loss import LossConfig
    from core.optimize.problem import OptProblem
    from core.optimize.scene import build_obs
    from core.parallel import get_pool_context
    from webui.runjob import _seed_from_params

    cfg, _ = load_config([args.dat], backend="cpu", with_defaults=True)
    p = OptProblem(cfg)
    lp = LogProbability(p, build_obs(cfg), LossConfig.from_cfg(cfg), "cpu")
    names = [d.label for d in p.dims]
    ix, iy = names.index("source_x"), names.index("source_y")
    x0 = _seed_from_params(args.seed, p)

    h = args.half_mas / 1000.0
    gx = np.linspace(x0[ix] - h, x0[ix] + h, args.n)
    gy = np.linspace(x0[iy] - h, x0[iy] + h, args.n)
    pts = []
    for yy in gy:
        for xx in gx:
            v = x0.copy()
            v[ix], v[iy] = xx, yy
            pts.append(v)

    with get_pool_context().Pool(args.workers) as pool:
        vals = np.array(pool.map(lp, pts)).reshape(args.n, args.n)
    loss = -2.0 * vals

    j, i = np.unravel_index(np.nanargmin(np.where(np.isfinite(loss), loss, np.inf)),
                            loss.shape)
    seed_loss = float(loss[args.n // 2, args.n // 2]) if args.n % 2 else float("nan")
    print(f"\nsource-plane map, {args.n}x{args.n} over +-{args.half_mas} mas "
          f"about the seed source", flush=True)
    print(f"  finite: {int(np.isfinite(loss).sum())}/{loss.size}", flush=True)
    print(f"  seed source        ({x0[ix]*1000:+.4f}, {x0[iy]*1000:+.4f}) mas   "
          f"loss {seed_loss:.6g}", flush=True)
    print(f"  best on this grid  ({gx[i]*1000:+.4f}, {gy[j]*1000:+.4f}) mas   "
          f"loss {loss[j, i]:.6g}", flush=True)
    print(f"  offset from seed   {1000*np.hypot(gx[i]-x0[ix], gy[j]-x0[iy]):.4f} mas",
          flush=True)

    # How fast does it degrade?  This is the appendix's claim, as a number.
    for r_mas in (0.023, 0.1, 0.5, 1.0, 2.0):
        r = r_mas / 1000.0
        d = np.hypot(gx[None, :] - gx[i], gy[:, None] - gy[j])
        ring = (d >= r * 0.8) & (d <= r * 1.25) & np.isfinite(loss)
        if ring.sum() >= 5:
            print(f"  at {r_mas:6.3f} mas from the optimum: loss "
                  f"{np.nanmin(loss[ring]):10.4g} .. {np.nanmax(loss[ring]):10.4g}"
                  f"   (n={int(ring.sum())})", flush=True)
    if args.npy:
        np.savez(args.npy, loss=loss, gx=gx, gy=gy, x0=x0, ix=ix, iy=iy)
        print(f"  saved {args.npy}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
