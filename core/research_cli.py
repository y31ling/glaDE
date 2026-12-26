"""Headless interface for checked point-source feasibility profiles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    import glade

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--load", type=Path, help="inspect a saved SHAPE file or directory without fitting")
    ap.add_argument("--json", action="store_true", help="also write a human-readable shape.json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    ap.add_argument("--initial", type=glade.read_seed, action="append", default=[],
                    help="fixed GLADE .dat, best_params.txt or JSON search vector / physical mapping")
    ap.add_argument("--mode", choices=("feasibility", "profile", "corner"), default="feasibility")
    ap.add_argument("--axis", action="append", default=[], help="label or label,label")
    ap.add_argument("--grid", type=Path, help="JSON mapping label or label,label to physical grids")
    ap.add_argument("--q-max", type=float, default=3.)
    ap.add_argument("--circle", action="append", nargs=5, default=[],
                    metavar=("X", "Y", "XC", "YC", "R"), help="engine frame, arcsec")
    ap.add_argument("--physical", nargs=3, action="append", default=[],
                    metavar=("NAME", "LOWER", "UPPER"), help="additional joint physical range")
    ap.add_argument("--center-cut", type=float)
    ap.add_argument("--extra-cut", type=float)
    sizes = ("seed", "discovery", "global_budget", "retry_budget", "arc_steps", "refine_2d",
             "particle_rounds", "walk_steps", "maxiter", "top_k", "steps", "bisect", "max_nodes",
             "joint_samples")
    for name in sizes:
        ap.add_argument("--" + name.replace("_", "-"), type=int)
    ap.add_argument("--gpu-zoom", action=argparse.BooleanOptionalAction, default=None,
                    help="use FP64 CUDA zoom proposals and glafic root corrections")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args(argv)
    if args.load and args.files:
        ap.error("use --load or model input files")
    if args.load:
        result = glade.load_shape(args.load)
        args.out.mkdir(parents=True, exist_ok=True)
        if args.load.suffix.lower() == ".json":
            result.save(args.out / "shape.npz")
        if args.json:
            result.save(args.out / "shape.json")
        ids = result.indices(domain="all")
        if len(ids):
            result.corner(args.out / "corner.html", domain="all")
            if args.plot:
                result.corner(args.out / "corner.pdf", domain="all")
        print(f"{len(ids)} joint models, {len(result.labels)} parameters")
        return
    if not args.files:
        ap.error("provide a model file or --load")
    if args.mode == "corner" and (args.axis or args.grid):
        ap.error("use --mode profile to fix specific grid axes")
    cfg, issues = glade.load_config(args.files, backend=args.backend)
    if glade.has_errors(issues):
        ap.error("\n".join(map(str, issues)))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.grid is not None and args.axis:
        ap.error("use --axis or --grid")
    def key(s):
        return tuple(s.split(",")) if "," in s else s
    profiles = [key(s) for s in args.axis] or None
    if args.grid is not None:
        profiles = {key(s): v for s, v in json.loads(args.grid.read_text()).items()}
    circles = [glade.Circle(x, y, (float(a), float(b)), float(r))
               for x, y, a, b, r in args.circle]
    cuts = [glade.ParameterRange(name, float(a), float(b)) for name, a, b in args.physical]
    from .optimize.checkpoint import Checkpointer
    verification = dict(ignore_center_mag=args.center_cut, ignore_global_mag=args.extra_cut)
    if args.gpu_zoom is not None:
        verification["gpu_zoom"] = args.gpu_zoom
    options = {name: vars(args)[name] for name in sizes if vars(args)[name] is not None}
    common = dict(profiles=profiles, seeds=args.initial, constraints=circles,
                  physical_constraints=cuts, verify_options=verification, q_max=args.q_max,
                  checkpoint=Checkpointer(str(args.out / "shape.pkl"), resume=not args.fresh),
                  output=args.out / "shape.npz")
    if args.backend == "auto":
        task = "shape" if profiles is not None or args.mode != "feasibility" else "feasibility"
        if args.mode == "corner":
            common["profiles"] = "corner"
        result = glade.auto(cfg, task=task, options=options, **common)
        print(result.auto_plan.describe())
        (args.out / "auto_plan.json").write_text(
            json.dumps(result.auto_plan.to_dict(), indent=2) + "\n", encoding="utf-8")
    else:
        result = glade.scan_shape(cfg, backend=args.backend, mode=args.mode, **common, **options)
    if args.json:
        result.save(args.out / "shape.json")
    if len(result.indices(domain="all")) and (args.mode != "feasibility" or profiles):
        result.corner(args.out / "corner.html", domain="all")
        if args.plot:
            result.corner(args.out / "corner.pdf", domain="all")
    for name, best in (("base", result.best), ("intersection", (result.intersection or {}).get("best"))):
        if best:
            print(f"{name} best verified q = {best['q']:.8g} ({best['parity']})")
            if best["q"] <= result.q_max:
                result.export_witness(cfg, result.models.index(best), args.out / (name + ".dat"))
    if args.plot and any(p["axes"] for p in result.points):
        result.plot(args.out / "profiles.png")
    print(f"base {result.status}, {result.metadata['profile_nodes']} profile points")
    if result.intersection:
        print("intersection", result.intersection["status"])


if __name__ == "__main__":
    main()
