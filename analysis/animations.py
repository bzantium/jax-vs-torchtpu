"""Animated mechanism diagrams for the post (schematic, no measured data in them).

program_boundaries_anim: the static program_boundaries diagram, set in motion on one shared clock.
The same three operations run as one XLA program and as three. Each step lights up while it runs (a
launch, a trip drawn along its arrow, an operation filling its tile) and then settles into the
finished diagram. The one program reads its input once, keeps intermediates in VMEM and is done;
the three programs each wait for a launch and make a round trip through HBM. Elapsed-time bars
under each side end at the schematic total, so the last frame (the poster) shows the conclusion
without the motion.

  uv run python analysis/animations.py   # docs/figures/program_boundaries_anim[-dark].{mp4,webm,png}
"""
import os

import matplotlib.pyplot as plt
import plotkit as pk
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")

# schematic durations, in clock units: a launch, an HBM read or write, one operation, a VMEM hop
LAUNCH, IO, OP, HOP = 6, 6, 8, 2
FRAMES_PER_UNIT = 2
OPS = ["matmul", "bias + GELU", "matmul"]


SETTLE = 6  # frames for the accent to settle back to the diagram's ink


def _label(ax, x, y, s, t, size=9, color=None, **kw):
    return ax.text(x, y, s, fontsize=pk.fs(size), color=color or t.ink, **kw)


def _arrow(ax, x0, y0, x1, y1, t):
    """A static arrow, drawn faint until the data has made that trip."""
    a = ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color=t.ink2, lw=1.1, shrinkA=0, shrinkB=0))  # fmt: skip
    a.arrow_patch.set_alpha(0.25)
    return a


class Step:
    """One beat on a panel's clock: a launch (the tick lights up), a trip (its arrow is drawn on) or
    an operation (its tile fills). Launches and trips, the overhead, light up in the accent while
    they run and settle into the diagram's ink; the work fills in its own color."""

    def __init__(self, kind, dur, artist, **kw):
        self.kind, self.dur, self.artist, self.kw, self.start = kind, dur, artist, kw, 0

    def show(self, frame, t):
        a, kw = self.artist, self.kw
        s, n = self.start * FRAMES_PER_UNIT, self.dur * FRAMES_PER_UNIT
        f = pk.beat(frame, s, n)  # eased progress of this step
        settle = pk.beat(frame, s + n, SETTLE, "out")  # 0 while running, 1 once settled
        if self.kind == "launch":
            on = pk.beat(frame, s, n * 0.4, "out")
            a.set_color(pk.mix(t.ink2, t.orange, on * (1 - settle)))
        elif self.kind == "trip":
            (x0, y0), (x1, y1) = kw["path"]
            a.set_data([x0, x0 + (x1 - x0) * f], [y0, y0 + (y1 - y0) * f])
            a.set_color(pk.mix(t.orange, t.ink2, settle))
            a.set_visible(f > 0)
            kw["arrow"].arrow_patch.set_alpha(0.25 + 0.75 * settle)
        else:  # an operation: the tile fills left to right in its own color
            a.set_width(kw["w"] * f)
            kw["text"].set_color(pk.text_on(kw["color"]) if f > 0.55 else t.ink)
        return f >= 1 and settle >= 1


def _trip(ax, t, x0, y0, x1, y1, arrow, dur):
    (ln,) = ax.plot([x0, x0], [y0, y0], color=t.orange, lw=2.0, zorder=5, solid_capstyle="round")
    return Step("trip", dur, ln, path=((x0, y0), (x1, y1)), arrow=arrow)


def _op(ax, t, bx, y, bw, h, color, name, dur):
    base = Rectangle((bx, y), bw, h, facecolor=pk.mix(t.bg, color, 0.22), lw=0, zorder=3)
    fill = Rectangle((bx, y), 0, h, facecolor=color, lw=0, zorder=3.5)
    ax.add_patch(base)
    ax.add_patch(fill)
    text = _label(ax, bx + bw / 2, y + h / 2, name, t, size=8.5, ha="center", va="center", zorder=4)
    return Step("op", dur, fill, w=bw, color=color, text=text)


def _launch(ax, t, x, dur):
    ax.plot([x + 0.3, x + 0.3], [8.15, 6.6], color=t.ink2, lw=1.1, zorder=2)
    tick = Rectangle((x, 7.85), 0.6, 0.6, color=t.ink2, lw=0, zorder=3)
    ax.add_patch(tick)
    return Step("launch", dur, tick)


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
        for y, s in [(8.15, "host"), (5.0, "TPU"), (1.35, "HBM"), (-1.2, "time")]:
            _label(ax, x0, y, s, t, size=8.5, color=t.ink2, va="center")
        lx = x0 + 6.0
        w = x1 - lx
        pk.tile(ax, lx, 0.85, w, 1.0, t.gray, alpha=0.35)
        ax.plot([lx, x1], [8.15, 8.15], color=t.grid, lw=1, zorder=1)
        ax.plot([lx, x1], [-1.2, -1.2], color=t.grid, lw=1, zorder=1)
        color = t.blue if panel == 0 else t.gray
        steps = []
        if panel == 0:
            pk.tile(ax, lx + 0.5, 3.4, w - 1.0, 3.2, t.blue, alpha=0.12)
            bw = (w - 6.0) / 3
            bxs = [lx + 1.5 + i * (bw + 1.5) for i in range(3)]
            rx, wx = lx + 2.5, x1 - 2.0
            steps.append(_launch(ax, t, lx + 0.2, LAUNCH))
            steps.append(_trip(ax, t, rx, 1.85, rx, 4.2, _arrow(ax, rx, 1.85, rx, 4.2, t), IO))
            for i, op in enumerate(OPS):
                if i:
                    hop = _arrow(ax, bxs[i] - 1.5, 5.0, bxs[i], 5.0, t)
                    steps.append(_trip(ax, t, bxs[i] - 1.5, 5.0, bxs[i], 5.0, hop, HOP))
                steps.append(_op(ax, t, bxs[i], 4.2, bw, 1.6, color, op, OP))
            steps.append(_trip(ax, t, wx, 4.2, wx, 1.85, _arrow(ax, wx, 4.2, wx, 1.85, t), IO))
        else:
            bw = (w - 4.0) / 3
            for i, op in enumerate(OPS):
                bx = lx + 0.5 + i * (bw + 1.5)
                pk.tile(ax, bx, 3.4, bw, 3.2, t.gray, alpha=0.18)
                rx, wx = bx + 1.5, bx + bw - 1.5
                steps.append(_launch(ax, t, bx - 0.3, LAUNCH))
                steps.append(_trip(ax, t, rx, 1.85, rx, 3.4, _arrow(ax, rx, 1.85, rx, 3.4, t), IO))
                steps.append(_op(ax, t, bx + 0.7, 4.2, bw - 1.4, 1.6, color, op, OP))
                steps.append(_trip(ax, t, wx, 3.4, wx, 1.85, _arrow(ax, wx, 3.4, wx, 1.85, t), IO))
        clock = 0
        for s in steps:
            s.start, clock = clock, clock + s.dur
        bar = Rectangle((lx, -1.6), 0, 0.8, color=color, zorder=3)
        ax.add_patch(bar)
        done = _label(ax, lx, -1.2, "", t, size=8.5, va="center", ha="right", weight="semibold",
                      color=pk.text_on(color), zorder=4)  # fmt: skip
        panels.append(dict(lx=lx, w=w, steps=steps, bar=bar, done=done, total=clock))
    longest = max(p["total"] for p in panels)
    unit_w = min(p["w"] for p in panels) / longest  # the same clock scale on both sides

    def update(i):
        for p in panels:
            for s in p["steps"]:
                s.show(i, t)
            el = min(i / FRAMES_PER_UNIT, p["total"])  # the clock runs at constant speed
            p["bar"].set_width(el * unit_w)
            finished = i / FRAMES_PER_UNIT >= p["total"]
            p["done"].set_text("done" if finished else "")
            p["done"].set_x(p["lx"] + p["total"] * unit_w - 0.8)  # inside the bar's end
            p["done"].set_alpha(pk.beat(i, p["total"] * FRAMES_PER_UNIT, 8, "out"))

    update.frames = max(p["total"] for p in panels) * FRAMES_PER_UNIT + SETTLE + 8
    return fig, update


def frames():
    """Long enough for the slower panel's last step to settle and its "done" to fade in."""
    with pk.theme("light"):
        fig, update = program_boundaries_anim()
    plt.close(fig)
    return update.frames


if __name__ == "__main__":
    a = pk.animate(
        program_boundaries_anim, "program_boundaries_anim", OUT, frames=frames(), fps=30, hold=2.0, fade=0.6,
        alt="On one clock, one XLA program reads its input once, runs the three operations through "
            "VMEM and finishes first; three programs each wait for a launch and a round trip through "
            "HBM and finish later (schematic)",
    )  # fmt: skip
    for p in a:
        print("wrote", p, os.path.getsize(p) // 1024, "KB")
