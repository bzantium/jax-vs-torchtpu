"""Cover candidates for the post (1600 x 900, one image), drawn with plotkit's cover API (v0.3.0).

The post's one idea: the same training step, as one XLA program or as many. Three candidates that
differ in layout and surface (plotkit's rule: don't reuse the last post's night + panel):

  split        indigo | ink   one block against the 438 programs of strict eager
  hero_number  paper          438, the number the reader will repeat
  isometric    mint           four stacks of the same height (same math), cut into 1, 5, 154, 438
                              (above 40 programs one slab per 4, so the slabs stay visible)
                              (chosen: the post's cover.png)

Program counts come from results/train.tsv (the GPT step, bf16, batch order 1). JAX's count
there is 2 because of a tiny input-staging module; the step itself is one program, as in the post.

  uv run python analysis/cover.py      # docs/figures/cover_<name>.png, cover_header.png (the
                                       # chosen cover without its title) and cover_sheet.png
"""
import csv
import os

import numpy as np
import plotkit as pk
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")
TITLE = ["Same Math,", "Different Programs"]
SUB = "JAX and TorchTPU on one TPU v5e chip"


def programs():
    """Programs per GPT step by mode, from results/train.tsv."""
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "train.tsv")), delimiter="\t"))
    pick = {r["framework"]: r for r in rows
            if r["dtype"] == "bf16" and r["data_seed"] == "1" and r["variant"] == "-"}  # fmt: skip
    n = {k: round(float(pick[k]["modules_per_step"])) for k in
         ("torch.compile", "torch fuse", "torch strict")}  # fmt: skip
    n["JAX jit"] = 1  # 2 in the profile: the step plus a tiny input-staging module
    return n


def split():
    """Two halves on two surfaces: one block on indigo, many tiles on ink."""
    n = programs()["torch strict"]
    fig, ax, s = pk.cover_canvas("ink")
    left = pk.get_surface("indigo")
    ax.add_patch(Rectangle((0, 0), 80, 90, color=left.bg, zorder=0))
    # left: the whole step as one program
    ax.add_patch(FancyBboxPatch((14, 34), 52, 26, boxstyle="round,pad=0,rounding_size=2.5",
                                facecolor=left.ink, lw=0, zorder=2))  # fmt: skip
    # right: the same step as n programs, one tile each, in reading order
    cols = 24
    rows = -(-n // cols)
    x0, y0, c = 92.5, 24, 2.45
    rng = np.random.default_rng(3)
    for k in range(n):
        i, j = k % cols, k // cols
        ax.add_patch(Rectangle((x0 + i * c, y0 + (rows - 1 - j) * c), c - 0.75, c - 0.75, color=s.accent2,
                               alpha=0.55 + 0.45 * rng.random(), lw=0, zorder=2))  # fmt: skip
    ax.text(40, 76, TITLE[0], fontsize=24, weight="bold", color=left.ink, fontfamily=pk.SANS,
            ha="center", va="center")  # fmt: skip
    ax.text(120, 76, TITLE[1], fontsize=24, weight="bold", color=s.ink, fontfamily=pk.SANS,
            ha="center", va="center")  # fmt: skip
    pk.cover_label(ax, left, 40, 17, "jax.jit:  1 program per step", ha="center", size=11, color=left.ink)
    pk.cover_label(ax, s, 122, 17, f"TorchTPU eager:  {n} programs", ha="center", size=11, color=s.ink)
    pk.cover_label(ax, left, 40, 9, "one TPU v5e chip", ha="center", size=9)
    pk.cover_label(ax, s, 122, 9, "the same training step", ha="center", size=9)
    return fig


def hero_number():
    """The number fills the cover; the title is the caption."""
    n = programs()["torch strict"]
    fig, ax, s = pk.cover_canvas("paper")
    ax.text(6, 44, f"{n}", fontsize=165, weight="bold", color=s.ink, fontfamily=pk.SANS,
            va="center", ha="left", zorder=2)  # fmt: skip
    ax.add_patch(Rectangle((112, 62), 38, 1.2, color=s.accent, zorder=3))
    pk.cover_title(ax, s, ["Same Math,", "Different", "Programs"], x=112, y=46, size=22)
    pk.cover_label(ax, s, 112, 26, "XLA programs in one", size=10, color=s.ink)
    pk.cover_label(ax, s, 112, 21.5, "TorchTPU training step.", size=10, color=s.ink)
    pk.cover_label(ax, s, 112, 15, "jax.jit: 1", size=10, color=s.accent2)
    return fig


def isometric(title=True):
    """Four stacks of the same height (the same math), each cut into its programs.

    title=False draws the stacks alone, centered: the cover shown above the post, under the
    page's own title (the titled one stays for cards and link previews)."""
    n = programs()
    fig, ax, s = pk.cover_canvas("mint")
    stacks = [("jax.jit", n["JAX jit"]), ("torch.compile", n["torch.compile"]),
              ("DeferAndFuse", n["torch fuse"]), ("strict eager", n["torch strict"])]  # fmt: skip
    w, d, H = (7, 7, 32) if title else (9, 9, 42)
    c30 = 0.866
    for k, (name, m) in enumerate(stacks):
        x, y = (104 + k * 14.5, 18 + k * 2.6) if title else (51.5 + k * 19, 14 + k * 3.4)
        col = s.accent2 if k == 0 else s.accent
        # one slab per program; above 40 programs one slab per 4 (a slab under 1 px wouldn't show),
        # always with a visible gap, so the stack reads finer as the count grows
        slabs = m if m <= 40 else -(-m // 4)
        gap = 0 if slabs == 1 else (1.0 if slabs <= 10 else max(0.09, 0.3 * H / slabs))
        h = (H - gap * (slabs - 1)) / slabs
        for i in range(slabs):
            pk.iso_box(ax, x, y + i * (h + gap), w, d, h, top=pk.shade(col, 0.4),
                       left=pk.shade(col, -0.15), right=col, zorder=3 + k)  # fmt: skip
        big = 1 if title else 1.25
        pk.cover_label(ax, s, x, y - 4.5 * big, name, size=8.5 * big, ha="center", color=s.ink)
        pk.cover_label(ax, s, x, y + H + w + 4, f"{m}", size=12 * big, ha="center", color=s.ink,
                       weight="bold")  # fmt: skip
    if title:
        pk.cover_title(ax, s, TITLE, sub=SUB, size=25, y=52)
        pk.cover_label(ax, s, 10, 16, "XLA programs per training step,", size=10)
        pk.cover_label(ax, s, 10, 11.5, "the same stack height: the same math", size=10)
    return fig


CANDIDATES = {"split": split, "hero_number": hero_number, "isometric": isometric}

if __name__ == "__main__":
    paths = []
    for name, fn in CANDIDATES.items():
        paths.append(pk.save_cover(fn(), os.path.join(OUT, f"cover_{name}.png")))
        print("wrote", paths[-1])
    # the chosen cover without its title, for the top of the post
    print("wrote", pk.save_cover(isometric(title=False), os.path.join(OUT, "cover_header.png")))
    old = os.path.join(OUT, "cover_a.png")   # the current cover, for comparison
    sheet = pk.contact_sheet(paths + ([old] if os.path.exists(old) else []), os.path.join(OUT, "cover_sheet.png"))
    print("wrote", sheet)
