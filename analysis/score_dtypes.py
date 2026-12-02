"""Count instructions on the attention-score tensor ([B, H, T, T] or a permutation with two T's) by
result dtype and opcode in the largest optimized module of each dump directory, plus custom calls.

    python analysis/score_dtypes.py DUMP_DIR [DUMP_DIR ...]   # T defaults to 256 (env SEQ)
"""
import collections
import glob
import os
import re
import sys

T = os.environ.get("SEQ", "256")
INST = re.compile(r"^\s*(?:ROOT )?%?\S+ = (\w+)\[([\d,]*)\]\{?[^ ]* (\w[\w-]*)\(")


def main():
    for d in sys.argv[1:]:
        fs = glob.glob(os.path.join(d, "**", "*after_optimizations.txt"), recursive=True)
        if not fs:
            print(f"## {d}: no after_optimizations module")
            continue
        f = max(fs, key=os.path.getsize)
        c = collections.Counter()
        calls = 0
        for line in open(f):
            if "custom_call_target=\"tpu_custom_call\"" in line:
                calls += 1
            m = INST.match(line)
            if not m:
                continue
            dt, dims, op = m.groups()
            if dims.split(",").count(T) >= 2 and len(dims.split(",")) >= 3:
                c[(dt, op)] += 1
        print(f"## {os.path.basename(d)}  {os.path.basename(f)}  tpu_custom_call={calls}")
        for (dt, op), n in sorted(c.items()):
            print(f"{n:6d}  {dt:5s} {op}")


if __name__ == "__main__":
    main()
