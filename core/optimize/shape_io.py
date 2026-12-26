"""Portable joint models, with numeric columns readable independently of the audit."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path

import numpy as np

from .shape import ShapeResult, _json

_FORMAT = "GLADE.shape/1"


def domains(result):
    """One domain per model, also for reports generated before compact storage."""
    tags = np.full(len(result.models), "base", dtype="U12")
    for node in result.points:
        if node.get("domain") == "intersection":
            tags[node["models"] + node.get("samples", [])] = "intersection"
    return tags


def columns(result, labels):
    if labels is None:
        return list(range(len(result.labels)))
    if isinstance(labels, str):
        labels = [labels]
    names = list(labels)
    if not names or len(set(names)) != len(names):
        raise ValueError("select at least one distinct parameter")
    missing = [k for k in names if k not in result.labels]
    if missing:
        raise ValueError(f"unknown SHAPE parameters: {missing}")
    return [result.labels.index(k) for k in names]


def sample_matrix(result, ids, labels=None, space="physical"):
    if space not in ("physical", "search"):
        raise ValueError("space must be 'physical' or 'search'")
    selection = columns(result, labels)
    if not len(ids):
        return np.empty((0, len(selection)), dtype=np.float64)
    X = np.asarray([result.models[i]["x"] for i in ids], dtype=np.float64)[:, selection]
    if space == "physical":
        log = np.asarray(result.metadata["log10"], dtype=bool)[selection]
        X[:, log] = 10. ** X[:, log]
    return X


def select_indices(result, domain, q_max, parity, where):
    if domain not in {"base", "intersection", "all"}:
        raise ValueError("domain must be base, intersection or all")
    cutoff = result.q_max if q_max is None else float(q_max)
    if not 0 < cutoff <= result.q_max:
        raise ValueError("q_max must be positive and no larger than the saved threshold")
    tagged = domains(result)
    seen = set()
    ids = []
    for i, m in enumerate(result.models):
        if (not m["valid"] or m["q"] is None or not m["q"] <= cutoff
                or (domain != "all" and tagged[i] != domain)
                or (parity is not None and m["parity"] != parity)):
            continue
        # Repeated visits to an identical solution do not add information.
        key = tuple(m["x"])
        if key not in seen:
            ids.append(i)
            seen.add(key)
    ids = np.asarray(ids, dtype=int)
    if where:
        values = sample_matrix(result, ids, list(where))
        ok = np.ones(len(ids), dtype=bool)
        for v, (lo, hi) in zip(values.T, where.values()):
            if lo is not None and hi is not None and lo > hi:
                raise ValueError("physical filter bounds must be ordered")
            if lo is not None:
                ok &= v >= lo
            if hi is not None:
                ok &= v <= hi
        ids = ids[ok]
    return ids


def write_archive(result, stream):
    """Write FP64 coordinates once. No pickled objects or executable model code."""
    rows = result.models
    n, d = len(rows), len(result.labels)
    x = np.asarray([r["x"] for r in rows], dtype=np.float64).reshape(n, d)
    valid = np.array([r["valid"] for r in rows], dtype=bool)
    q = np.array([r["q"] for r in rows], dtype=np.float64)
    loss = np.array([r["verification"].get("loss") for r in rows], dtype=np.float64)
    parity = np.array([r["parity"] for r in rows], dtype=str)
    plan = result.auto_plan
    meta = dict(status=result.status, intervals=result.intervals, branches=result.branches,
                points=result.points, metadata=result.metadata, auto_plan=asdict(plan)
                if is_dataclass(plan) else plan, intersection=result.intersection)
    for section, key in ((meta, result.best), (result.intersection, None)):
        if section is None:
            continue
        if section is not meta:
            section = meta["intersection"] = dict(section)
            key = section.get("best")
        section["best"] = None if key is None else rows.index(key)
    # The audit and continuation information are independently compressed. A
    # NumPy user reading only x, q and the masks never decompresses this block.
    omit = {"x", "fitted", "valid", "q", "parity"}
    meta["models"] = [{k: v for k, v in r.items() if k not in omit} for r in rows]
    data = json.dumps(_json(meta), ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")
    np.savez_compressed(stream, format=_FORMAT, x=x, labels=np.array(result.labels, dtype=str),
                        log10=np.asarray(result.metadata["log10"], dtype=bool),
                        valid=valid, feasible=valid & (q <= result.q_max),
                        q=q, q_max=float(result.q_max), loss=loss, parity=parity,
                        domain=domains(result), report=np.frombuffer(data, dtype=np.uint8))


def _read_archive(stream):
    with np.load(stream, allow_pickle=False) as archive:
        if "format" not in archive or str(archive["format"]) != _FORMAT:
            raise ValueError("unsupported GLADE SHAPE archive")
        meta = json.loads(archive["report"].tobytes())
        meta["q_max"] = float(archive["q_max"])
        X, q, valid, parity = (archive[name] for name in ("x", "q", "valid", "parity"))
        labels = archive["labels"].tolist()
        logs = archive["log10"].tolist()
    rows = meta["models"]
    n = len(rows)
    if (X.shape != (n, len(labels)) or labels != meta["metadata"]["labels"]
            or logs != meta["metadata"]["log10"]
            or any(a.shape != (n,) for a in (valid, q, parity))
            or not np.isfinite(X).all()):
        raise ValueError("inconsistent SHAPE archive columns")
    for i, row in enumerate(rows):
        x = X[i].tolist()
        row.update(x=x, fitted={name: 10.**value if log else value
                                for name, value, log in zip(labels, x, logs)},
                   q=float(q[i]) if np.isfinite(q[i]) else None, valid=bool(valid[i]),
                   parity=str(parity[i]))
    for section in (meta, meta["intersection"]):
        if section is not None and section["best"] is not None:
            section["best"] = rows[section["best"]]
    return meta


def load_shape(path):
    """Restore a .npz / .json, a run directory or a seekable binary stream."""
    if hasattr(path, "read"):
        signature = path.read(4)
        path.seek(0)
        data = _read_archive(path) if signature == b"PK\x03\x04" else json.load(path)
    else:
        path = Path(path)
        if path.is_dir():
            path = path / ("shape.npz" if (path / "shape.npz").is_file() else "shape.json")
        if path.suffix.lower() == ".npz":
            data = _read_archive(path)
        else:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not {"models", "metadata", "q_max", "points"} <= data.keys():
        raise ValueError("expected a GLADE SHAPE report")
    plan = data.get("auto_plan")
    if isinstance(plan, dict):
        from .auto import AutoPlan
        from .research import Circle
        plan["labels"] = tuple(plan["labels"])
        plan["profiles"] = tuple(map(tuple, plan.get("profiles", [])))
        plan["circles"] = tuple(Circle(**{**c, "center": tuple(c["center"])})
                                for c in plan.get("circles", []))
        data["auto_plan"] = AutoPlan(**plan)
    return ShapeResult(**data)
