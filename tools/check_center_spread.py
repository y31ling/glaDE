#!/usr/bin/env python3
"""Post-hoc check of an inter-component centring constraint.

A GLADE ``.dat`` can give every component its own ``{lo, hi}`` box, but it has
no way to say "these components' centres must lie within D of EACH OTHER" --
that is a coupling between dimensions, and the format only carries per-
dimension bounds. When a model is built on such a constraint ("the stars and
the dark halo belong to one galaxy, so their centres agree to 20 mas") the
constraint therefore has to be verified after the fit.

usage:
    python tools/check_center_spread.py <best_params.txt> [max_mas] [comp ...]

``comp`` defaults to every component that has an ``.x`` and a ``.y`` entry
EXCEPT those named on the command line after a ``--exclude`` marker. With no
component list the check runs over all of them, which is usually not what you
want for a run that also carries a free satellite -- name the main-lens
components explicitly:

    python tools/check_center_spread.py runs/x/best_params.txt 20 sers1 sers2 anfw1

Exit status is 1 when the constraint is violated, so it can gate a script.
"""
from __future__ import annotations

import math
import re
import sys
from itertools import combinations


def read_params(path: str) -> dict[str, float]:
    """Parse the ``name = value`` body of a GLADE best_params.txt."""
    out: dict[str, float] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            key, _, val = line.partition("=")
            try:
                out[key.strip()] = float(val.strip())
            except ValueError:
                pass
    return out


def centres(params: dict[str, float], names: list[str] | None):
    """[(component, x, y)] for every component carrying both .x and .y."""
    found: dict[str, dict[str, float]] = {}
    for key, val in params.items():
        m = re.fullmatch(r"(.+)\.([xy])", key)
        if m:
            found.setdefault(m.group(1), {})[m.group(2)] = val
    comps = [(n, d["x"], d["y"]) for n, d in found.items()
             if "x" in d and "y" in d]
    if names:
        wanted = set(names)
        missing = wanted - {n for n, _, _ in comps}
        if missing:
            sys.exit(f"no centre found for: {', '.join(sorted(missing))}")
        comps = [c for c in comps if c[0] in wanted]
    return sorted(comps)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        sys.exit(__doc__.strip())
    path = argv[1]
    max_mas = float(argv[2]) if len(argv) > 2 else 20.0
    names = argv[3:] or None

    comps = centres(read_params(path), names)
    if len(comps) < 2:
        sys.exit("need at least two components with a centre to compare")

    print(f"{path}\n  constraint: every pair of centres within {max_mas:g} mas"
          f"  ({len(comps)} components)")
    for name, x, y in comps:
        print(f"    {name:10s} centre = ({x:+.6f}, {y:+.6f}) arcsec")

    worst, ok = 0.0, True
    print()
    for (n1, x1, y1), (n2, x2, y2) in combinations(comps, 2):
        d = math.hypot(x1 - x2, y1 - y2) * 1000.0
        worst = max(worst, d)
        flag = "ok" if d <= max_mas else "*** VIOLATED ***"
        ok &= d <= max_mas
        print(f"    |{n1} - {n2}| = {d:8.3f} mas   {flag}")

    cx = sum(c[1] for c in comps) / len(comps)
    cy = sum(c[2] for c in comps) / len(comps)
    print(f"\n  worst pair = {worst:.3f} mas"
          f"   centroid = ({cx:+.6f}, {cy:+.6f}) arcsec")
    if ok:
        print("  --> CONSTRAINT SATISFIED")
        return 0
    # the box half-width that would GUARANTEE the constraint for the next run
    h = max_mas / (2.0 * math.sqrt(2.0)) / 1000.0
    print("  --> CONSTRAINT VIOLATED")
    print(f"\n  to enforce it by construction, give every one of these "
          f"components\n  the same box of half-width {h*1000:.2f} mas around "
          f"the centroid, i.e.\n"
          f"    x: {{{cx-h:.6f}, {cx+h:.6f}}}   y: {{{cy-h:.6f}, {cy+h:.6f}}}\n"
          f"  (any two points in that box are at most {max_mas:g} mas apart), "
          f"and re-run.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
