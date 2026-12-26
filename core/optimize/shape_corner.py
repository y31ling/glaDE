"""Corner maps of joint feasible models. Point counts are sampling counts, not probabilities."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .shape_io import columns, domains, sample_matrix


def _data(result, labels=None, *, domain="base", q_max=None, parity=None, where=None):
    ids = result.indices(domain=domain, q_max=q_max, parity=parity, where=where)
    if not len(ids):
        raise ValueError("no verified models pass the selected SHAPE limits")
    idx = columns(result, labels)
    names = [result.labels[i] for i in idx]
    rows = [result.models[i] for i in ids]
    tags = domains(result)
    return dict(labels=names, log10=[bool(result.metadata["log10"][i]) for i in idx],
                x=sample_matrix(result, ids, names, "search").tolist(), ids=ids.tolist(),
                q=[float(m["q"]) for m in rows],
                loss=[m["verification"].get("loss") for m in rows],
                parity=[m["parity"] for m in rows], domain=tags[ids].tolist(),
                qMax=float(q_max if q_max is not None else result.q_max),
                complete=bool(result.metadata.get("complete", True)),
                fingerprint=result.metadata.get("fingerprint", ""))


def _figure(data):
    # One axes for the entire matrix. Hundreds of subplots would spend most
    # of their time on tick layout and allocate hundreds of tick/axis objects.
    from matplotlib.figure import Figure
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    X, q = np.asarray(data["x"]), np.asarray(data["q"])
    n, d = X.shape
    width = max(7.25, 1.23*d+2.2)
    header = min(2.6, max(1.18, width * .075))
    side = width - 1.7
    height = side + header + 1.23
    fig = Figure(figsize=(width, height), facecolor="#fafbf9")
    ax = fig.add_axes([1.30 / width, 1.18 / height, side / width, side / height])
    ax.set(xlim=(0, d), ylim=(d, 0))
    ax.axis("off")
    teal, ink, muted, border = "#007c78", "#122d40", "#526c80", "#ccdae0"
    cmap = LinearSegmentedColormap.from_list("q", ["#084a67", "#008984", "#e59a32"])
    norm = Normalize(vmin=0., vmax=data["qMax"])
    lo, hi = np.min(X, axis=0), np.max(X, axis=0)
    scaled = np.divide(X-lo, hi-lo, where=(hi > lo), out=np.full_like(X, .5))
    scaled = scaled*.88 + .06
    labels = [("log₁₀ " if log else "")+name
              for log, name in zip(data["log10"], data["labels"])]
    sort = np.argsort(-q)
    bins = min(24, max(6, int(np.sqrt(n))))
    tick = min(11., 6.8 + .38 * (side/d))
    for j, label in enumerate(labels):
        ax.add_patch(Rectangle((j, j), 1, 1, color="#eaf3f2", linewidth=0))
        counts, edges = np.histogram(scaled[:, j], bins=bins, range=(0, 1))
        ax.bar(j+edges[:-1], -.62*counts/max(counts), width=.85/bins, bottom=j+.80,
               color=teal, align="edge", edgecolor="none", zorder=3)
        ax.text(j+.5, j+.09, label, ha="center", va="center", fontsize=tick,
                fontweight="bold", color=ink)
        ax.text(j+.05, j+.91, f"{lo[j]:.4g}", fontsize=tick*.86, ha="left",
                va="center", color=muted)
        ax.text(j+.95, j+.91, f"{hi[j]:.4g}", fontsize=tick*.86, ha="right",
                va="center", color=muted)
        ax.text(-.065, j+.5, label, va="center", ha="right", fontsize=tick, color=ink)
        ax.text(j+.5, d+.07, label, rotation=52, va="top", ha="right",
                fontsize=tick, color=ink, rotation_mode="anchor")
        if j:
            # Plot better q on top. For very large clouds each raster cell
            # retains the best observed q, preserving holes in the projection.
            for k in range(j):
                ids = sort
                if n > 8000:
                    grid = (scaled[:, [k, j]]*110).astype(int)
                    _, back = np.unique(grid[sort[::-1], 0]*111+grid[sort[::-1], 1],
                                        return_index=True)
                    ids = sort[::-1][np.sort(back)[::-1]]
                ax.scatter(k+scaled[ids,k], j+1-scaled[ids,j], s=min(31., max(3., 80/n**.5)),
                           c=q[ids], cmap=cmap, norm=norm, edgecolors="none",
                           alpha=.80, rasterized=(n > 400))
    lines = []
    for j in range(d):
        lines.extend([((0,j),(j+1,j)), ((j,j),(j,d)),
                      ((j+1,j),(j+1,j+1))])
    lines.append(((0,d),(d,d)))
    ax.add_collection(LineCollection(lines, colors=border, linewidths=.65, zorder=4))
    top = 1-header*.24/height
    left = .46/width
    fs = max(11, min(23, width*1.2))
    fig.text(left, top, "GLADE    /    SHAPE", fontsize=fs, weight="bold", va="center", color=ink)
    fig.text(left, top-header*.27/height,
             f"{n:,} joint models    ·    {d} parameters    ·    {d*(d-1)//2} projections    ·    q ≤ {data['qMax']:g}",
             fontsize=fs*.79, color=teal, va="center", weight="bold")
    fig.text(left, top-header*.22*2.35/height,
             "Diagonal: sampled counts.   Each dot is a complete model.   Counts do not give posterior probabilities.",
             va="center", fontsize=min(fs*.76, width*.95), color=muted)
    cbar = fig.add_axes([.74, 1-.38*header/height, .21, .09*header/height])
    cbar.imshow(np.linspace(0,1,256)[None,:], aspect="auto", cmap=cmap, extent=(0,data["qMax"],0,1))
    cbar.set_yticks([])
    cbar.set_xticks([0,data["qMax"]/2,data["qMax"]])
    cbar.tick_params(axis="x", length=0, labelsize=fs*.65, colors=muted, pad=1)
    cbar.set_title("Worst residual q (σ)", fontsize=fs*.70, pad=4, color=ink)
    for spine in cbar.spines.values():
        spine.set_visible(False)
    return fig


def corner_html(result, *, labels=None, focus=None, **filters):
    """A standalone viewer. Embed only inert numeric data and text, never executable code."""
    data = _data(result, labels, **filters)
    if labels is not None:
        # A smaller matrix must still export a complete REFINE starting point.
        data["fitted"] = [result.models[i]["fitted"] for i in data["ids"]]
    elif focus is None:
        focus = result.metadata.get("corner_focus")
    if focus is not None:
        if len(focus) != 2 or len(set(focus)) != 2:
            raise ValueError("focus expects two distinct parameter names")
        data["focus"] = [data["labels"].index(k) for k in focus]
    template = Path(__file__).with_name("shape_corner.html").read_text(encoding="utf-8")
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return template.replace("__GLADE_SHAPE__", encoded.replace("<", "\\u003c"))


def plot_corner(result, path=None, *, labels=None, focus=None, **filters):
    """Write HTML with linked projections, or a Matplotlib figure/PDF/PNG."""
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in (".html", ".htm"):
            path.write_text(corner_html(result, labels=labels, focus=focus, **filters),
                            encoding="utf-8")
            return path
    fig = _figure(_data(result, labels, **filters))
    if path is not None:
        fig.savefig(path, dpi=140, bbox_inches="tight", pad_inches=.15)
    return fig
