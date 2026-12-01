"""Count copy / as_strided instructions in the entry computation of optimized HLO dumps, by the
op_name in their metadata (which PyTorch op they came from). Standard library only.

  python analysis/hlo_copies.py DUMP_DIR [DUMP_DIR ...]

For each dump directory it reads the largest *after_optimizations.txt modules (the train step's
forward/backward or the whole step) and prints one line per (instruction, op_name) with its count.
"""
import collections
import glob
import os
import re
import sys


def entry_copies(path):
    t = open(path).read()
    ent = t[t.index("ENTRY"):]
    ent = ent[:ent.index("\n}\n")]
    c = collections.Counter()
    for line in ent.splitlines()[1:]:
        m = re.match(r"\s*(ROOT )?%(\S+) =", line)
        if not m:
            continue
        name = re.sub(r"[.\d]+$", "", m.group(2))
        if name in ("copy", "as_strided", "transpose"):
            op = re.search(r'op_name="([^"]*)"', line)
            c[(name, op.group(1) if op else "(no op_name)")] += 1
    return c


def main(dirs, top=3):
    for d in dirs:
        files = sorted(glob.glob(os.path.join(d, "*after_optimizations.txt")), key=os.path.getsize)[-top:]
        for f in reversed(files):
            c = entry_copies(f)
            if not c:
                continue
            print(f"## {os.path.basename(d)}  {os.path.basename(f).split('.cl_')[0]}")
            for (name, op), n in c.most_common():
                print(f"  {n:4d}  {name:10s}  {op}")


if __name__ == "__main__":
    main(sys.argv[1:])
