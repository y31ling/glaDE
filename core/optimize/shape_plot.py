"""Optional plots for ShapeResult. No interpolation between tested models."""
from __future__ import annotations

from pathlib import Path


def plot_profiles(result, path=None):
    from matplotlib.figure import Figure

    axes = list(dict.fromkeys(tuple(n["axes"]) for n in result.points if n["axes"]))
    if not axes:
        raise ValueError("the result does not contain profiles")
    fig = Figure(figsize=(7, 4 * len(axes)), constrained_layout=True)
    log = dict(zip(result.metadata["labels"], result.metadata["log10"]))
    for index, names in enumerate(axes, 1):
        ax = fig.add_subplot(len(axes), 1, index)
        rows = [n for n in result.points if tuple(n["axes"]) == names]
        if len(names) == 1:
            ax.axhline(result.q_max, ls="--", lw=1, color=".25",
                       label=f"q = {result.q_max:g}")
            ax.set_ylabel("Best verified q")
        else:
            ax.set_ylabel(names[1])
            if log[names[1]]:
                ax.set_yscale("log")
        ax.set_xlabel(names[0])
        if log[names[0]]:
            ax.set_xscale("log")
        for domain, color, marker in (("base", "tab:blue", "o"),
                                      ("intersection", "tab:orange", "s")):
            domain_rows = [n for n in rows if n["domain"] == domain]
            if len(names) == 1:
                groups = {}
                for n in domain_rows:
                    for j in n["models"]:
                        m = result.models[j]
                        if m["valid"]:
                            bucket = groups.setdefault(m["parity"], {})
                            x = n["at"][0]
                            bucket[x] = min(bucket.get(x, m["q"]), m["q"])
                for i, (parity, group) in enumerate(groups.items()):
                    ax.scatter(list(group), list(group.values()), s=24,
                               marker=("o", "^", "D", "v")[i % 4] if i else marker,
                               color=color, label=f"{domain} {parity}")
            else:
                hits = [n["at"] for n in domain_rows if n["status"] == "verified"]
                if hits:
                    ax.scatter(*zip(*hits), facecolors="none" if domain == "base" else color,
                               edgecolors=color, marker=marker,
                               s=66 if domain == "base" else 17, label=domain + " verified")
            for state, symbol, shade in (("not_found", ".", ".6"), ("unstable", "x", "tab:red"),
                                         ("unexplored", "+", ".82")):
                where = [n["at"] for n in domain_rows
                         if n["status"] == state and (len(names) == 2 or n["q"] is None)]
                if not where:
                    continue
                label = domain + " " + state.replace("_", " ")
                if len(names) == 1:
                    # Place missing q marks in a margin, never at a fictitious q.
                    ax.scatter([p[0] for p in where], [.03] * len(where),
                               transform=ax.get_xaxis_transform(), marker=symbol,
                               color=shade, label=label)
                else:
                    ax.scatter(*zip(*where), color=shade, marker=symbol, s=14, label=label)
        if len(names) == 2:
            ax.legend(fontsize="small", loc="lower center", bbox_to_anchor=(.5, 1), ncol=2)
        else:
            ax.legend(fontsize="small")
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    return fig
