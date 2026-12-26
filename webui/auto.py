"""Translate FindImage's task inputs to the public GLADE Auto API."""
from __future__ import annotations

import json
from pathlib import Path

from core.optimize.auto import execute_auto, normalize_task, parse_seed, plan_auto
from core.optimize.checkpoint import Checkpointer
from core.optimize.problem import OptProblem
from core.optimize.research import Circle, seed_vector


def center_fields(cfg):
    """Editable macro centers and the observed origin in engine coordinates."""
    from core.format import Bounds, schema
    from core.optimize.fine_tuning import component_role
    from core.optimize.scene import build_obs
    names = []
    for c in cfg.components:
        if component_role(c) != "lens":
            continue
        slots = {s.name: v for s, v in zip(schema.model(c.type).params, c.params)}
        if {"x", "y"} <= slots.keys() and any(isinstance(slots[k], Bounds) for k in ("x", "y")):
            names.append(c.name)
    return {"names": names, "origin": [-v for v in build_obs(cfg).center_offset]}


def resolve_request(cfg, data, backend="auto", *, preview=False):
    """Return a plan and a small replayable request. Never take a web seed path."""
    task = normalize_task(data.get("task", "fit"))
    initial = data.get("initial")
    if isinstance(initial, str):
        initial = parse_seed(initial)
    if initial is None and task == "refine" and not preview:
        raise ValueError("REFINE requires a previous fit. Load a fixed .dat, best_params.txt or JSON.")
    if initial is not None:
        initial = seed_vector(OptProblem(cfg), initial).tolist()
    axes = data.get("axes") or []
    if not isinstance(axes, list) or not all(isinstance(a, str) for a in axes):
        raise ValueError("axes must be a list of free parameter names")
    q_max = float(data.get("q_max", 3.))
    circles = [Circle(x, y, (float(a), float(b)), float(radius))
               for x, y, a, b, radius in data.get("circles", [])]
    corner = bool(data.get("corner"))
    if corner and (task != "shape" or axes):
        raise ValueError("choose a joint SHAPE corner map or specific profile axes")
    options = {}
    if data.get("joint_samples") is not None:
        if task != "shape":
            raise ValueError("joint_samples requires SHAPE")
        options["joint_samples"] = data["joint_samples"]
    profiles = "corner" if corner else [tuple(axes)] if axes else None
    plan = plan_auto(cfg, task=task, backend=backend, profiles=profiles, options=options,
                     q_max=q_max, seeds=[] if initial is None else [initial], constraints=circles)
    request = dict(task=task, backend=backend, initial=initial,
                   circles=[[c.x, c.y, *c.center, c.radius] for c in circles],
                   corner=corner, joint_samples=plan.options.get("joint_samples"),
                   axes=list(plan.profiles[0]) if plan.profiles else [],
                   q_max=plan.q_max if plan.q_max is not None else 3.)
    return plan, request


def execute(args, cfg, **kwargs):
    initial = args.auto_request["initial"]
    return execute_auto(cfg, args.auto_plan, seeds=[] if initial is None else [initial], **kwargs)


def run_shape(args, cfg, checkpoint_path, write_status):
    """Save the verified q report and expose range/figure/witness in FindImage."""
    out = Path(args.out)
    write_status(state="running")

    def progress(snapshot):
        print(f"  [autosave] {snapshot.iteration} nodes, best q = {snapshot.best_f:.6g}",
              flush=True)
        write_status(autosave={"algorithm": "SHAPE", "iteration": int(snapshot.iteration),
                               "checkpoint": "autosave/checkpoint.pkl",
                               "complete": bool(snapshot.complete)})

    ck = Checkpointer(checkpoint_path, resume=not args.fresh, on_save=progress)
    result = execute(args, cfg, checkpoint=ck, output=out / "shape.npz")
    count = len(result.indices(domain="all"))
    summary = dict(status=result.status, q_max=result.q_max,
                   nodes=result.metadata["profile_nodes"], intervals=result.intervals,
                   branches=len(result.branches), report="shape.npz", samples=count,
                   joint_checks=result.metadata.get("joint_checks", 0))
    best = result.best
    if best:
        summary["q"] = best["q"]
        print(f"  best q = {best['q']:.8g}  (limit {result.q_max:g})", flush=True)
        if best["q"] <= result.q_max:
            result.export_witness(cfg, result.models.index(best), out / "witness.dat")
            summary["witness"] = "witness.dat"
            write_status(fitted=best["fitted"])
            (out / "best_params.txt").write_text(
                "".join(f"{name} = {value:.17g}\n" for name, value in best["fitted"].items()),
                encoding="utf-8")
    if any(p["axes"] for p in result.points):
        result.plot(out / "profiles.png")
        summary["plot"] = "profiles.png"
    if count and args.auto_plan.task == "shape":
        result.corner(out / "corner.html", domain="all")
        summary["corner"] = "corner.html"
        print(f"  {count} distinct models · {len(result.labels)} dimensions · corner.html",
              flush=True)
    print(f"  {result.status} · {summary['nodes']} profile nodes · {summary['branches']} branches",
          flush=True)
    for key, rows in result.intervals.items():
        for row in rows:
            print(f"  {key} = [{row['lower']:.7g}, {row['upper']:.7g}]  {row['parity']}")
    write_status(state="done", shape=summary, autosave={
        "algorithm": "SHAPE", "iteration": len(result.points),
        "checkpoint": "autosave/checkpoint.pkl", "complete": True})
    print("RUN_COMPLETE", flush=True)
    return 0


def save_plan(plan, out):
    (Path(out) / "auto_plan.json").write_text(
        json.dumps(plan.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
