"""Animated mechanism diagrams for the post (schematic, no measured data in them).

program_boundaries_anim: the static program_boundaries diagram, set in motion on one shared clock.
A block of data moves through the same three operations as one XLA program and as three. The one
program reads its input once, keeps intermediates in VMEM and is done; the three programs each wait
for a launch and make a round trip through HBM. Elapsed-time bars under each side end at the
schematic total, so the last frame (the poster) shows the conclusion without the motion.

  uv run python analysis/animations.py   # docs/figures/program_boundaries_anim[-dark].{mp4,webm,png}
"""
import os

import plotkit as pk
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")

# schematic durations, in clock units: a launch, an HBM read or write, one operation, a VMEM hop
LAUNCH, IO, OP, HOP = 6, 6, 8, 2
FRAMES_PER_UNIT = 2
OPS = ["matmul", "bias + GELU", "matmul"]


def _label(ax, x, y, s, t, size=9, color=None, **kw):
    return ax.text(x, y, s, fontsize=pk.fs(size), color=color or t.ink, **kw)


def _arrow(ax, x0, y0, x1, y1, t):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color=t.ink2, lw=1.1, shrinkA=0, shrinkB=0))  # fmt: skip


def _segments_one(lx, x1, bw):
    """(duration, (x0, y0), (x1, y1), lit op index or None, launch index or None) for one program."""
    bx = [lx + 1.5 + i * (bw + 1.5) for i in range(3)]
    rx, wx = lx + 2.5, x1 - 2.0
    segs = [(LAUNCH, (rx, 1.35), (rx, 1.35), None, 0), (IO, (rx, 1.35), (rx, 5.0), None, None)]
    x = rx
    for i in range(3):
        end = bx[i] + bw if i < 2 else wx
        segs.append((OP, (x, 5.0), (end, 5.0), i, None))
        if i < 2:
            segs.append((HOP, (end, 5.0), (bx[i + 1], 5.0), None, None))
            x = bx[i + 1]
    segs.append((IO, (wx, 5.0), (wx, 1.35), None, None))
    return segs


def _segments_three(lx, bw):
    segs = []
    for i in range(3):
        bx = lx + 0.5 + i * (bw + 1.5)
        rx, wx = bx + 1.5, bx + bw - 1.5
        segs += [(LAUNCH, (rx, 1.35), (rx, 1.35), None, i), (IO, (rx, 1.35), (rx, 5.0), None, None),
                 (OP, (rx, 5.0), (wx, 5.0), i, None), (IO, (wx, 5.0), (wx, 1.35), None, None)]  # fmt: skip
    return segs


def _at(segs, clock):
    """Where the data is at ``clock``: (x, y, lit op, launch, finished)."""
    t0 = 0
    for dur, (xa, ya), (xb, yb), op, launch in segs:
        if clock < t0 + dur:
            f = (clock - t0) / dur
            return xa + (xb - xa) * f, ya + (yb - ya) * f, op, launch, False
        t0 += dur
    _, _, (xb, yb), _, _ = segs[-1]
    return xb, yb, None, None, True


def program_boundaries_anim():
    t = pk.current()
    fig, ax = pk.canvas(
        "wide", height=5.2, title="Every program boundary costs a launch and a trip through HBM",
        subtitle="The same three operations (matmul, bias + GELU, matmul) as one XLA program and as "
                 "three, on one clock (schematic)",
        bottom=0.2,
    )  # fmt: skip
    ax.set_ylim(-2.2, 10)
    panels = []
    for panel, (x0, x1, title) in enumerate([(3, 47, "One program"), (53, 97, "Three programs")]):
        _label(ax, x0, 9.55, title, t, size=10.5, va="top", weight="semibold")
        _label(ax, x0, 8.15, "host", t, size=8.5, color=t.ink2, va="center")
        _label(ax, x0, 5.0, "TPU", t, size=8.5, color=t.ink2, va="center")
        _label(ax, x0, 1.35, "HBM", t, size=8.5, color=t.ink2, va="center")
        _label(ax, x0, -1.2, "time", t, size=8.5, color=t.ink2, va="center")
        lx = x0 + 6.0
        w = x1 - lx
        pk.tile(ax, lx, 0.85, w, 1.0, t.gray, alpha=0.35)
        ax.plot([lx, x1], [8.15, 8.15], color=t.grid, lw=1, zorder=1)
        ax.plot([lx, x1], [-1.2, -1.2], color=t.grid, lw=1, zorder=1)
        color = t.blue if panel == 0 else t.gray
        tiles, ticks = [], []
        if panel == 0:
            pk.tile(ax, lx + 0.5, 3.4, w - 1.0, 3.2, t.blue, alpha=0.18)
            ax.plot([lx + 0.5, lx + 0.5], [8.15, 6.6], color=t.ink2, lw=1.1, zorder=2)
            ticks.append(Rectangle((lx + 0.2, 7.85), 0.6, 0.6, color=t.ink2, zorder=3))
            bw = (w - 6.0) / 3
            for i, op in enumerate(OPS):
                bx = lx + 1.5 + i * (bw + 1.5)
                tiles.append(Rectangle((bx, 4.2), bw, 1.6, color=color, zorder=3))
                _label(ax, bx + bw / 2, 5.0, op, t, size=8.5, color=pk.text_on(color), ha="center",
                       va="center", zorder=4)  # fmt: skip
                if i:
                    _arrow(ax, bx - 1.5, 5.0, bx, 5.0, t)
            _arrow(ax, lx + 2.5, 1.85, lx + 2.5, 4.2, t)
            _arrow(ax, x1 - 2.0, 4.2, x1 - 2.0, 1.85, t)
            segs = _segments_one(lx, x1, bw)
        else:
            bw = (w - 4.0) / 3
            for i, op in enumerate(OPS):
                bx = lx + 0.5 + i * (bw + 1.5)
                pk.tile(ax, bx, 3.4, bw, 3.2, t.gray, alpha=0.25)
                tiles.append(Rectangle((bx + 0.7, 4.2), bw - 1.4, 1.6, color=color, zorder=3))
                _label(ax, bx + bw / 2, 5.0, op, t, size=8.5, color=pk.text_on(color), ha="center",
                       va="center", zorder=4)  # fmt: skip
                ax.plot([bx, bx], [8.15, 6.6], color=t.ink2, lw=1.1, zorder=2)
                ticks.append(Rectangle((bx - 0.3, 7.85), 0.6, 0.6, color=t.ink2, zorder=3))
                _arrow(ax, bx + 1.5, 1.85, bx + 1.5, 3.4, t)
                _arrow(ax, bx + bw - 1.5, 3.4, bx + bw - 1.5, 1.85, t)
            segs = _segments_three(lx, bw)
        for p in tiles + ticks:
            ax.add_patch(p)
        (dot,) = ax.plot([0], [0], "o", ms=pk.fs(9), color=t.orange, zorder=6)  # round on screen
        bar = Rectangle((lx, -1.6), 0, 0.8, color=color, zorder=3)
        ax.add_patch(bar)
        done = _label(ax, lx, -1.2, "", t, size=8.5, va="center", ha="right", weight="semibold",
                      color=pk.text_on(color), zorder=4)  # fmt: skip
        panels.append(dict(lx=lx, w=w, segs=segs, tiles=tiles, ticks=ticks, dot=dot, bar=bar,
                           done=done, total=sum(s[0] for s in segs)))  # fmt: skip
    longest = max(p["total"] for p in panels)
    unit_w = min(p["w"] for p in panels) / longest  # the same clock scale on both sides

    def update(i):
        clock = i / FRAMES_PER_UNIT
        for p in panels:
            x, y, op, launch, finished = _at(p["segs"], clock)
            p["dot"].set_data([x], [y])
            p["dot"].set_visible(not finished)
            for k, tile in enumerate(p["tiles"]):
                tile.set_alpha(1.0 if k == op else 0.45)
            for k, tick in enumerate(p["ticks"]):
                tick.set_color(t.orange if k == launch else t.ink2)
            el = min(clock, p["total"])
            p["bar"].set_width(el * unit_w)
            if finished:
                p["done"].set_text("done")
                p["done"].set_x(p["lx"] + p["total"] * unit_w - 0.8)  # inside the bar's end
                for tile in p["tiles"]:
                    tile.set_alpha(1.0)

    return fig, update


def frames():
    return round(max(sum(s[0] for s in _segments_three(0, 1)), 1) * FRAMES_PER_UNIT) + 1


if __name__ == "__main__":
    a = pk.animate(
        program_boundaries_anim, "program_boundaries_anim", OUT, frames=frames(), fps=30, hold=2.0,
        alt="On one clock, one XLA program reads its input once, runs the three operations through "
            "VMEM and finishes first; three programs each wait for a launch and a round trip through "
            "HBM and finish later (schematic)",
    )  # fmt: skip
    for p in a:
        print("wrote", p, os.path.getsize(p) // 1024, "KB")
