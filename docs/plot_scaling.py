"""Draw web/img/scaling.svg from docs/scaling.json, which `geoml bench` writes."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline

DOCS = Path(__file__).parent
SURFACE, LINE, TEXT, MUTED, BLUE = "#121922", "#243142", "#e6edf3", "#93a1b0", "#3987e5"
WIDTH = 0.42  # column width, in slots


def style(ax, title: str, subtitle: str, xlabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.text(0, 1.17, title, transform=ax.transAxes, color=TEXT, fontsize=12.5, weight="bold")
    ax.text(0, 1.075, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9.5)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9.5)
    ax.tick_params(colors=MUTED, length=0, labelsize=9.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE)


def columns(ax, labels: list[int], values: list[float], text: list[str]) -> None:
    """Columns with a rounded top, square at the baseline, and the value on the cap."""
    top = 1.12 * max(values)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(0, top)
    for i, (value, label) in enumerate(zip(values, text, strict=True)):
        left, right, rx = i - WIDTH / 2, i + WIDTH / 2, 0.05
        ry = rx * top / (len(labels) + 0.2) * ax.bbox.width / ax.bbox.height
        points = [(left, 0), (left, value - ry), (left, value), (left + rx, value)]
        points += [(right - rx, value), (right, value), (right, value - ry), (right, 0), (left, 0)]
        codes = [Outline.MOVETO, Outline.LINETO, *[Outline.CURVE3] * 2, Outline.LINETO]
        codes += [*[Outline.CURVE3] * 2, Outline.LINETO, Outline.CLOSEPOLY]
        ax.add_patch(PathPatch(Outline(points, codes), facecolor=BLUE, linewidth=0))
        ax.text(i, value + 0.025 * top, label, ha="center", color=TEXT, fontsize=10.5)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks([])


def main() -> None:
    d = json.loads((DOCS / "scaling.json").read_text())
    batch, api, auto = d["batch"], d["api"], d["autoscale"]
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(12, 3.9), facecolor=SURFACE, width_ratios=[1, 1, 1.35]
    )
    fig.subplots_adjust(left=0.03, right=0.975, top=0.76, bottom=0.15, wspace=0.16)

    style(a, "Batch jobs on Dask", "Full LiCSAR frames per hour", "Workers")
    columns(
        a,
        [r["workers"] for r in batch],
        [r["frames_per_hour"] for r in batch],
        [f"{r['frames_per_hour']:,}" for r in batch],
    )
    style(b, "API", f"p95 response time, {api[0]['clients']} clients at once", "Replicas")
    columns(
        b,
        [r["replicas"] for r in api],
        [r["p95_ms"] / 1000 for r in api],
        [f"{r['p95_ms'] / 1000:.1f} s" for r in api],
    )

    style(c, "Workers follow the load", f"{auto['frames']} frames arrive at once", "Seconds")
    t = [s["t"] for s in auto["samples"]]
    workers = [s["workers"] for s in auto["samples"]]
    end = max(t[-1] + 6, 10)
    c.step([0, *t, end], [1, *workers, workers[-1]], where="post", color=BLUE, linewidth=2)
    c.fill_between(
        [0, *t, end], [1, *workers, workers[-1]], step="post", color=BLUE, alpha=0.12, linewidth=0
    )
    c.set_xlim(0, end)
    c.set_ylim(0, auto["max_workers"] + 0.9)
    c.set_yticks(range(0, auto["max_workers"] + 1, 2))
    c.grid(axis="y", color=LINE, linewidth=1)
    c.set_axisbelow(True)
    c.text(
        (auto["submitted_at"] + auto["finished_at"]) / 2,
        auto["max_workers"] + 0.25,
        f"{auto['max_workers']} workers while there is work",
        ha="center",
        color=TEXT,
        fontsize=9.5,
    )
    out = DOCS.parent / "web" / "img" / "scaling.svg"
    fig.savefig(out, facecolor=SURFACE, metadata={"Date": None})


if __name__ == "__main__":
    main()
