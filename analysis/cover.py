"""Cover candidates for the post (1600 x 900, one image), drawn with plotkit's cover API.

The cover carries no title: the title is printed next to it on the post, on cards and in link
previews. It draws the post's one idea as a relation the title doesn't say: the same training
step (the same math) becomes 1 XLA program in jax.jit and 444 in TorchTPU's strict eager mode.

  isometric    mint          five stacks of the same height (same math), cut into 1, 1, 6, 169, 444
                             (jax.jit, SingleTraceTrainer, torch.compile, DeferAndFuse, strict
                             eager) on one baseline, each labeled with its ms per step (12.7, 14.7,
                             46.9, 23.4, 39.3), so the 6-program stack shows as the slowest
                             (above 40 programs one slab per 4, so the slabs stay visible)
                             (chosen: also written to cover.png, the post's cover-programs.png)
  split        indigo | ink  one block against 444 tiles, one per program
  hero_number  paper         444 with a small drawing: one block, then the same block in slivers

Program counts come from results/train.tsv (the GPT step, bf16, batch order 1). JAX's count
there is 2 because of a tiny input-staging module; the step itself is one program, as in the post.
ms per step come from the same file: JAX's default step and the TorchTPU modes with the
non_blocking batch copy (variant h2dnb), the rows of the post's GPT table, read from the raw JSON.

  uv run python analysis/cover.py      # docs/figures/cover_<name>.png and cover_sheet.png
"""
import csv
import json
import os

import numpy as np
import plotkit as pk
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")
TITLE = "Same Math, Different Programs: JAX and TorchTPU on a TPU"  # card preview only, not drawn


def programs():
    """Programs per GPT step by mode, from results/train.tsv."""
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "train.tsv")), delimiter="\t"))
    pick = {r["framework"]: r for r in rows
            if r["dtype"] == "bf16" and r["data_seed"] == "1" and r["variant"] == "-"}  # fmt: skip
    n = {k: round(float(pick[k]["modules_per_step"])) for k in
         ("torch.compile", "torch fuse", "torch strict")}  # fmt: skip
    n["JAX jit"] = 1  # 2 in the profile: the step plus a tiny input-staging module
    n["torch trainer"] = round(float(pick["torch trainer"]["modules_per_step"]))
    return n


def step_ms():
    """ms per GPT step by mode, as in the post's table: JAX's default step and the TorchTPU modes
    with the non_blocking batch copy (variant h2dnb), batch order 1. Read from the raw JSON, not
    results/train.tsv, whose two decimals round 39.346 up to 39.4."""
    raw = os.path.join(ROOT, "results", "raw", "v5e-torchtpu030-2026-12-02", "train")
    files = {"JAX jit": "train_jax_seed1.json", "torch.compile": "train_torch_compile_seed1_h2dnb.json",
             "torch fuse": "train_torch_fuse_seed1_h2dnb.json",
             "torch trainer": "train_torch_trainer_seed1_h2dnb.json",
             "torch strict": "train_torch_strict_seed1_h2dnb.json"}  # fmt: skip
    return {k: json.load(open(os.path.join(raw, f)))["step_ms"] for k, f in files.items()}


def isometric():
    """Four stacks of the same height (the same math), each cut into its programs, on one
    baseline, each labeled with its ms per step: the stack in 6 programs is the slowest, so the
    count alone doesn't order the modes."""
    n, ms = programs(), step_ms()
    fig, ax, s = pk.cover_canvas("mint")
    keys = ["JAX jit", "torch trainer", "torch.compile", "torch fuse", "torch strict"]
    names = ["jax.jit", "SingleTraceTrainer", "torch.compile", "DeferAndFuse", "strict eager"]
    w, d, H = 12, 12, 28
    for k, (key, name) in enumerate(zip(keys, names)):
        m = n[key]
        x, y = 22 + k * 29, 25
        col = s.accent2 if k == 0 else s.accent
        # one slab per program; above 40 programs one slab per 4 (a slab under 1 px wouldn't show),
        # always with a visible gap, so the stack reads finer as the count grows
        slabs = m if m <= 40 else -(-m // 4)
        gap = 0 if slabs == 1 else (1.3 if slabs <= 10 else max(0.1, 0.3 * H / slabs))
        h = (H - gap * (slabs - 1)) / slabs
        for i in range(slabs):
            pk.iso_box(ax, x, y + i * (h + gap), w, d, h, top=pk.shade(col, 0.4),
                       left=pk.shade(col, -0.15), right=col, zorder=3 + k)  # fmt: skip
        ax.text(x, y + H + w + 3, f"{m}", fontsize=22, weight="bold", color=s.ink,
                fontfamily=pk.SANS, ha="center", va="center", zorder=6)  # fmt: skip
        pk.cover_label(ax, s, x, y - 8.5, name, size=9.5, ha="center", color=s.ink)
        ax.text(x, y - 13.5, f"{ms[key]:.1f} ms", fontsize=17, weight="bold", color=s.ink,
                fontfamily=pk.SANS, ha="center", va="center", zorder=6)  # fmt: skip
    pk.cover_message(ax, s, 10, 83, "1 program or 444, yet 6 ran slowest", size=20, va="top")
    return fig


def split():
    """Two halves on two surfaces: one block on indigo, one tile per program on ink."""
    n = programs()["torch strict"]
    fig, ax, s = pk.cover_canvas("ink")
    left = pk.get_surface("indigo")
    ax.add_patch(Rectangle((0, 0), 80, 90, color=left.bg, zorder=0))
    # left: the whole step as one program
    ax.add_patch(FancyBboxPatch((16, 22), 48, 48, boxstyle="round,pad=0,rounding_size=2.5",
                                facecolor=left.ink, lw=0, zorder=2))  # fmt: skip
    # right: the same area cut into n programs, one tile each, in reading order
    cols = 21  # 21 x 21 = 441 cells, the same square as the left block
    rows = -(-n // cols)
    c = 48 / cols
    x0, y0 = 96, 22 + 48 - rows * c
    rng = np.random.default_rng(3)
    for k in range(n):
        i, j = k % cols, k // cols
        ax.add_patch(Rectangle((x0 + i * c, y0 + (rows - 1 - j) * c), c - 0.6, c - 0.6,
                               color=s.accent2, alpha=0.55 + 0.45 * rng.random(), lw=0,
                               zorder=2))  # fmt: skip
    pk.cover_label(ax, left, 40, 78, "jax.jit   1 program", ha="center", size=13, color=left.ink)
    pk.cover_label(ax, s, 120, 78, f"strict eager   {n} programs", ha="center", size=13,
                   color=s.ink)  # fmt: skip
    return fig


def hero_number():
    """The number fills the left; a small drawing shows what it counts."""
    n = programs()["torch strict"]
    fig, ax, s = pk.cover_canvas("paper")
    ax.text(6, 48, f"{n}", fontsize=190, weight="bold", color=s.ink, fontfamily=pk.SANS,
            va="center", ha="left", zorder=2)  # fmt: skip
    pk.cover_label(ax, s, 10, 15, "XLA programs per training step", size=13)
    # the same step: one program on top, n slivers under it, both the same width
    x0, w, hb = 120, 30, 9
    ax.add_patch(FancyBboxPatch((x0, 58), w, hb, boxstyle="round,pad=0,rounding_size=1",
                                facecolor=s.accent2, lw=0, zorder=2))  # fmt: skip
    per_row = 30  # 444 in rows of 30 (15 rows): each sliver is a few pixels, not a sub-pixel moire
    step, rh = w / per_row, hb / 15
    for k in range(n):
        r, c = divmod(k, per_row)
        ax.add_patch(Rectangle((x0 + c * step, 34 + hb - (r + 1) * rh), step * 0.6, rh * 0.7,
                               color=s.accent, lw=0, zorder=2))  # fmt: skip
    pk.cover_label(ax, s, x0, 72, "jax.jit", size=11, color=s.ink)
    pk.cover_label(ax, s, x0, 48, "strict eager", size=11, color=s.ink)
    return fig


CANDIDATES = {"isometric": isometric, "split": split, "hero_number": hero_number}
CHOSEN = "isometric"  # the post's cover, also written to cover.png

if __name__ == "__main__":
    paths = []
    for name, fn in CANDIDATES.items():
        paths.append(pk.save_cover(fn(), os.path.join(OUT, f"cover_{name}.png")))
        print("wrote", paths[-1])
    print("wrote", pk.save_cover(CANDIDATES[CHOSEN](), os.path.join(OUT, "cover.png")))
    sheet = pk.contact_sheet(paths, os.path.join(OUT, "cover_sheet.png"), title=TITLE)
    print("wrote", sheet)
