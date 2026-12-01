"""Mechanism diagrams for the post, drawn with plotkit (no measured data in them).

  uv run python analysis/diagrams.py     # docs/figures/{program_boundaries,fuse_split}[-dark].png
"""
import os

import plotkit as pk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")


def _arrow(ax, x0, y0, x1, y1, t, lw=1.1, style="->"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=t.ink2, lw=lw, shrinkA=0, shrinkB=0))


def _label(ax, x, y, s, t, size=9, color=None, **kw):
    ax.text(x, y, s, fontsize=pk.fs(size), color=color or t.ink, **kw)


def program_boundaries():
    """The same three operations as one program and as three programs."""
    t = pk.current()
    fig, ax = pk.canvas(
        "wide", height=4.6, title="Every program boundary costs a launch and a trip through HBM",
        subtitle="The same three operations (matmul, bias + GELU, matmul) as one XLA program and as three",
        bottom=0.55,
    )  # fmt: skip
    ops = ["matmul", "bias + GELU", "matmul"]
    for panel, (x0, x1, title) in enumerate([(3, 47, "One program"), (53, 97, "Three programs")]):
        _label(ax, x0, 9.55, title, t, size=10.5, va="top", weight="semibold")
        # lanes
        _label(ax, x0, 8.15, "host", t, size=8.5, color=t.ink2, va="center")
        _label(ax, x0, 5.0, "TPU", t, size=8.5, color=t.ink2, va="center")
        _label(ax, x0, 1.35, "HBM", t, size=8.5, color=t.ink2, va="center")
        lx = x0 + 6.0
        pk.tile(ax, lx, 0.85, x1 - lx, 1.0, t.gray, alpha=0.35)       # HBM strip
        ax.plot([lx, x1], [8.15, 8.15], color=t.grid, lw=1, zorder=1)    # host timeline
        w = x1 - lx
        if panel == 0:
            pk.tile(ax, lx + 0.5, 3.4, w - 1.0, 3.2, t.blue, alpha=0.18)  # the one program
            ax.plot([lx + 0.5, lx + 0.5], [8.15, 6.6], color=t.ink2, lw=1.1, zorder=2)
            pk.tile(ax, lx + 0.2, 7.85, 0.6, 0.6, t.ink2)                # one launch
            _label(ax, lx + 1.2, 8.55, "1 launch", t, size=8.5, va="bottom")
            bw = (w - 6.0) / 3
            for i, op in enumerate(ops):
                bx = lx + 1.5 + i * (bw + 1.5)
                pk.tile(ax, bx, 4.2, bw, 1.6, t.blue)
                _label(ax, bx + bw / 2, 5.0, op, t, size=8.5, color=pk.text_on(t.blue), ha="center", va="center")
                if i:
                    _arrow(ax, bx - 1.5, 5.0, bx, 5.0, t)
            _label(ax, lx + 1.5 + bw + 0.75, 6.05, "VMEM", t, size=7.5, color=t.ink2, ha="center")
            _label(ax, lx + 1.5 + 2 * bw + 2.25, 6.05, "VMEM", t, size=7.5, color=t.ink2, ha="center")
            _arrow(ax, lx + 2.5, 1.85, lx + 2.5, 4.2, t)                 # read input
            _arrow(ax, x1 - 2.0, 4.2, x1 - 2.0, 1.85, t)                 # write output
            _label(ax, lx + w / 2, 0.2, "inputs read once, the result written once", t, size=8.5,
                   color=t.ink2, ha="center", va="center")  # fmt: skip
        else:
            bw = (w - 4.0) / 3
            for i, op in enumerate(ops):
                bx = lx + 0.5 + i * (bw + 1.5)
                pk.tile(ax, bx, 3.4, bw, 3.2, t.gray, alpha=0.25)
                pk.tile(ax, bx + 0.7, 4.2, bw - 1.4, 1.6, t.gray)
                _label(ax, bx + bw / 2, 5.0, op, t, size=8.5, color=pk.text_on(t.gray), ha="center", va="center")
                ax.plot([bx, bx], [8.15, 6.6], color=t.ink2, lw=1.1, zorder=2)
                pk.tile(ax, bx - 0.3, 7.85, 0.6, 0.6, t.ink2)            # a launch per program
                _arrow(ax, bx + 1.5, 1.85, bx + 1.5, 3.4, t)              # read
                _arrow(ax, bx + bw - 1.5, 3.4, bx + bw - 1.5, 1.85, t)    # write
            _label(ax, lx + 1.0, 8.55, "3 launches", t, size=8.5, va="bottom")
            _label(ax, lx + w / 2, 0.2, "every intermediate written to HBM and read back", t, size=8.5,
                   color=t.ink2, ha="center", va="center")  # fmt: skip
    return fig


def _node(ax, x, y, text, color, t, w=11.0, h=1.5):
    pk.tile(ax, x - w / 2, y - h / 2, w, h, color)
    _label(ax, x, y, text, t, size=8.5, color=pk.text_on(color), ha="center", va="center")


def fuse_split():
    """DeferAndFuse: a deferred tensor shared by two separate results ends a graph."""
    t = pk.current()
    fig, ax = pk.canvas(
        "wide", height=4.4, title="DeferAndFuse cuts the graph where two results share a deferred tensor",
        subtitle="h = x @ w1 is deferred. Colors are the XLA programs TorchTPU compiled (counted in a profile)",
        bottom=0.35,
    )  # fmt: skip
    # Left: h feeds two separate results -> 3 programs.
    _label(ax, 3, 9.55, "h feeds two results: 3 programs", t, size=10.5, va="top", weight="semibold")
    _node(ax, 25, 7.3, "h = x @ w1", t.blue, t)
    _node(ax, 13, 4.6, "gelu(h)", t.orange, t)
    _node(ax, 37, 4.6, "h * 2", t.aqua, t)
    _node(ax, 13, 1.9, "sum: result 1", t.orange, t)
    _node(ax, 37, 1.9, "sum: result 2", t.aqua, t)
    for (a, b, c, d) in [(25, 6.55, 13, 5.35), (25, 6.55, 37, 5.35), (13, 3.85, 13, 2.65), (37, 3.85, 37, 2.65)]:
        _arrow(ax, a, b, c, d, t)
    # Right: the branches rejoin into one result -> 1 program.
    _label(ax, 53, 9.55, "branches rejoin into one result: 1 program", t, size=10.5, va="top", weight="semibold")
    _node(ax, 75, 7.6, "h = x @ w1", t.blue, t)
    _node(ax, 63, 5.5, "gelu(h)", t.blue, t)
    _node(ax, 87, 5.5, "h * 2", t.blue, t)
    _node(ax, 75, 3.4, "add", t.blue, t)
    _node(ax, 75, 1.4, "sum: the result", t.blue, t)
    for (a, b, c, d) in [(75, 6.85, 63, 6.25), (75, 6.85, 87, 6.25), (63, 4.75, 75, 4.15), (87, 4.75, 75, 4.15),
                         (75, 2.65, 75, 2.15)]:
        _arrow(ax, a, b, c, d, t)
    ax.plot([50, 50], [0.6, 9.6], color=t.grid, lw=1)
    return fig


if __name__ == "__main__":
    for fn, name, alt in [
        (program_boundaries, "program_boundaries",
         "The same three operations as one XLA program, with one launch and intermediates kept in VMEM, "
         "and as three programs, with three launches and every intermediate written to HBM and read back"),
        (fuse_split, "fuse_split",
         "DeferAndFuse: when a deferred tensor h feeds two separate results it becomes its own program "
         "and each result gets one, three programs; when the branches rejoin into one result, one program"),
    ]:
        for p in pk.render_both(fn, name, OUT, alt=alt):
            print("wrote", p)
