"""Zoomed micro-image figure in the triptych image-plane style.

Re-solves a run's best model inside a small box (default: around the image
that the micro audit flagged as an unresolved cluster) at a grid far finer
than the perturber scale, then renders the local critical curve and every
micro-image root in the same visual language as the result figure's rightmost
panel — but zoomed to milliarcseconds.

Usage:
    .venv/bin/python tools/micro_zoom.py --run runs/chiba2002_verify_on \
        --out results/paper/chiba2002/micro_zoom_A.png

    # explicit box (arcsec center, mas half-width) for runs without an audit:
    .venv/bin/python tools/micro_zoom.py --run runs/foo --center 0.39 0.33 \
        --half-mas 6 --out zoom.png

The run directory must contain ``glafic_verify.input`` (the model snapshot
every GLADE run writes) and optionally ``status.json`` / ``glafic_verify_point.dat``
for auto-centering and the coarse-root overlay.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.plot.crit import read_critical_curves  # noqa: E402
from core.verify import _read_glafic_point  # noqa: E402

COMPACT_TYPES = {"point", "anfw", "nfw", "sie", "sis", "king", "hern", "jaffe"}


def parse_verify_input(path: str) -> dict:
    """Read cosmology, lens components and the point source from a
    ``glafic_verify.input`` snapshot."""
    model = {"components": [], "point": None}
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0]
            if key in ("omega", "lambda", "weos", "hubble"):
                model[key] = float(parts[1])
            elif key == "lens":
                model["components"].append(
                    (parts[1], [float(v) for v in parts[2:]]))
            elif key == "point":
                model["point"] = [float(v) for v in parts[1:4]]
    if model["point"] is None:
        raise ValueError(f"no point source found in {path}")
    return model


def pick_cluster_from_status(status_path: str, image_no: int | None):
    """Return ``(center_xy, half_mas, mu_single, sum_abs_mu, trigger)`` for the
    audited image, or None when the status has no multi-root cluster."""
    try:
        status = json.load(open(status_path, encoding="utf-8"))
        per_image = status["glafic_verify"]["micro_audit"]["per_image"]
    except (OSError, KeyError, ValueError):
        return None
    picks = [(i + 1, im) for i, im in enumerate(per_image)
             if im.get("n_micro", 1) > 1]
    if image_no is not None:
        picks = [(n, im) for n, im in picks if n == image_no] or \
            [(image_no, per_image[image_no - 1])]
    if not picks:
        return None
    no, im = picks[0]
    roots = np.asarray(im["roots"], dtype=float)
    w = np.abs(roots[:, 2])
    cx, cy = np.average(roots[:, 0], weights=w), np.average(roots[:, 1], weights=w)
    span = max(np.hypot(roots[:, 0] - cx, roots[:, 1] - cy).max() * 1000.0, 0.5)
    half_mas = max(2.2 * span, 2.0)
    return ((cx, cy), half_mas, im.get("mu_single"), im.get("sum_abs_mu"),
            im.get("trigger"), no)


def solve_zoom(model: dict, cx: float, cy: float, half: float, prefix: str):
    """Fine local solve + local critical curve inside the box. Returns
    ``(roots, crit_segments)``; roots are ``(x, y, mu)`` in arcsec."""
    import glade
    engine = glade.engine("cpu")
    pix_poi = 2.0 * half / 64.0          # finest cell = pix_poi/16 at maxlev 5
    pix_ext = max(2.0 * half / 400.0, 1e-12)
    engine.init(model["omega"], model["lambda"], model["weos"], model["hubble"],
                prefix, cx - half, cy - half, cx + half, cy + half,
                pix_ext, pix_poi, 5, verb=0)
    try:
        engine.startup_setnum(len(model["components"]), 0, 1)
        for k, (gtype, params) in enumerate(model["components"], start=1):
            engine.set_lens(k, gtype, params[0],
                            *(params[1:8] + [0.0] * (7 - len(params[1:8]))))
        zs, sx, sy = model["point"]
        engine.set_point(1, zs, sx, sy)
        engine.model_init(verb=0)
        roots = engine.point_solve(zs, sx, sy, verb=0)
        engine.writecrit(zs)
    finally:
        engine.quit()
    crit, _caus = read_critical_curves(f"{prefix}_crit.dat")
    roots = [] if roots is None else [
        (float(r[0]), float(r[1]), float(r[2])) for r in roots]
    inside = [r for r in roots
              if abs(r[0] - cx) <= half and abs(r[1] - cy) <= half]
    return inside, crit


def perturber_markers(model: dict, cx: float, cy: float, half: float,
                      trigger) -> list:
    """(x, y, label) for compact components inside/near the box, in the
    triptych sub-halo marker convention."""
    marks = []
    for i, (gtype, params) in enumerate(model["components"]):
        if gtype not in COMPACT_TYPES or len(params) < 4:
            continue
        x, y = params[2], params[3]
        if abs(x - cx) < 3 * half and abs(y - cy) < 3 * half:
            label = f"{gtype} #{i + 1}"
            if trigger and trigger.get("comp_index") == i:
                label += " (trigger)"
            marks.append((x, y, label))
    return marks


def plot_zoom(roots, crit, coarse_roots, perturbers, cx, cy, half_mas,
              mu_single, sum_abs_mu, title, output_file):
    """Right-panel style, axes in mas offsets from the box center."""
    to_mas = lambda x, y: ((x - cx) * 1000.0, (y - cy) * 1000.0)  # noqa: E731
    fig, ax = plt.subplots(figsize=(7.2, 6.6))

    for seg in crit or []:
        (x1, y1), (x2, y2) = to_mas(*seg[0]), to_mas(*seg[1])
        ax.plot([x1, x2], [y1, y2], "b-", linewidth=1.2, alpha=0.6)
    if crit:
        ax.plot([], [], "b-", linewidth=1.2, label="Critical curve (local)")

    for (x, y) in coarse_roots:
        mx, my = to_mas(x, y)
        ax.scatter(mx, my, marker="*", s=320, color="gold",
                   edgecolors="black", linewidths=1.5, zorder=5,
                   label="Coarse-grid single root" if "Coarse-grid single root"
                   not in [h.get_label() for h in ax.collections] else None)

    for i, (x, y, mu) in enumerate(sorted(roots, key=lambda r: -abs(r[2])),
                                   start=1):
        mx, my = to_mas(x, y)
        ax.scatter(mx, my, marker="x", s=130, color="red", linewidths=2.5,
                   zorder=6, label="Micro-image root" if i == 1 else None)
        ax.annotate(f"μ={mu:+.3f}", (mx, my), textcoords="offset points",
                    xytext=(7, 5), fontsize=9, fontweight="bold",
                    color="darkred")

    for (x, y, label) in perturbers:
        mx, my = to_mas(x, y)
        if abs(mx) > 1.35 * half_mas or abs(my) > 1.35 * half_mas:
            continue
        ax.scatter(mx, my, marker="D", s=150, color="red", edgecolor="black",
                   linewidth=2, zorder=10, alpha=0.9, label="Sub-halo")
        ax.text(mx, my - 0.05 * half_mas, label, va="top", ha="center",
                fontsize=8, fontweight="bold", color="red",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="red", alpha=0.9))

    if sum_abs_mu is not None and mu_single is not None:
        ax.text(0.02, 0.02,
                f"single root |μ| = {abs(mu_single):.3f}\n"
                f"cluster Σ|μᵢ| = {sum_abs_mu:.3f}   ({len(roots)} roots)",
                transform=ax.transAxes, fontsize=11, fontweight="bold",
                va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                          edgecolor="black", alpha=0.95))

    ax.set_xlim(-half_mas, half_mas)
    ax.set_ylim(-half_mas, half_mas)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Δx [mas]  (center x={cx:+.6f}\")", fontsize=12,
                  fontweight="bold")
    ax.set_ylabel(f"Δy [mas]  (center y={cy:+.6f}\")", fontsize=12,
                  fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=True,
              fontsize=9, facecolor="white", edgecolor="gray",
              framealpha=0.9, ncol=2)
    plt.tight_layout()
    plt.savefig(output_file, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_file


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="run directory")
    ap.add_argument("--out", required=True, help="output PNG path")
    ap.add_argument("--image", type=int, default=None,
                    help="1-based macro image number to zoom (default: first "
                         "image the micro audit flagged)")
    ap.add_argument("--center", type=float, nargs=2, default=None,
                    metavar=("X", "Y"), help="box center in arcsec "
                    "(overrides --image / the audit)")
    ap.add_argument("--half-mas", type=float, default=None,
                    help="box half-width in mas (default: auto from roots)")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    verify_input = os.path.join(args.run, "glafic_verify.input")
    model = parse_verify_input(verify_input)

    mu_single = sum_abs_mu = trigger = None
    image_no = args.image
    if args.center is not None:
        cx, cy = args.center
        half_mas = args.half_mas or 5.0
    else:
        pick = pick_cluster_from_status(os.path.join(args.run, "status.json"),
                                        args.image)
        if pick is None:
            ap.error("no micro-image cluster in status.json; pass --center "
                     "X Y (and optionally --half-mas)")
        (cx, cy), half_mas, mu_single, sum_abs_mu, trigger, image_no = pick
        if args.half_mas:
            half_mas = args.half_mas

    half = half_mas / 1000.0
    prefix = os.path.join(args.run, "micro_zoom_fig")
    roots, crit = solve_zoom(model, cx, cy, half, prefix)

    coarse = _read_glafic_point(
        os.path.join(args.run, "glafic_verify_point.dat")) or []
    coarse_inside = [(x, y) for (x, y, _mu) in coarse
                     if abs(x - cx) <= half and abs(y - cy) <= half]

    if sum_abs_mu is None and roots:
        sum_abs_mu = sum(abs(mu) for (_x, _y, mu) in roots)
    if mu_single is None and coarse:
        near = min(coarse, key=lambda r: (r[0] - cx) ** 2 + (r[1] - cy) ** 2)
        if abs(near[0] - cx) <= half and abs(near[1] - cy) <= half:
            mu_single = near[2]

    title = args.title or (
        f"{os.path.basename(os.path.normpath(args.run))} — "
        f"micro-image zoom{f' (image {image_no})' if image_no else ''}")
    perts = perturber_markers(model, cx, cy, half, trigger)
    out = plot_zoom(roots, crit, coarse_inside, perts, cx, cy, half_mas,
                    mu_single, sum_abs_mu, title, args.out)
    n = len(roots)
    print(f"zoom box: center=({cx:+.6f}, {cy:+.6f}) arcsec, "
          f"half={half_mas:.3f} mas, finest cell="
          f"{2 * half_mas / 64 / 16:.5f} mas")
    for (x, y, mu) in sorted(roots, key=lambda r: -abs(r[2])):
        print(f"  root ({x:+.7f}, {y:+.7f})  mu={mu:+.5f}")
    print(f"  n_roots={n}  sum|mu|="
          f"{sum(abs(m) for (_x, _y, m) in roots):.5f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
