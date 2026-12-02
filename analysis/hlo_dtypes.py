"""C5: dot / convolution instructions by output dtype in the largest optimized HLO module of each
dump directory (the whole train step for jax.jit and SingleTraceTrainer). Standard library only.

  python analysis/hlo_dtypes.py DUMP_DIR [DUMP_DIR ...]

Counts every instruction in the module text, fusion bodies included. JAX's default
jax.nn.dot_product_attention keeps the attention scores in fp32, which shows up as fp32-output
matmuls; TorchTPU's SDPA keeps them in bf16.
"""
import collections
import glob
import os
import re
import sys

PAT = re.compile(r"= (\w+)\[[^\]]*\]\S* (dot|convolution)\(")


def count(path):
    return collections.Counter(m.group(1) for m in PAT.finditer(open(path).read()))


def main(dirs):
    for d in dirs:
        fs = sorted(glob.glob(os.path.join(d, "*after_optimizations.txt")), key=os.path.getsize)
        if not fs:
            print(f"{os.path.basename(d)}\t(no dump)")
            continue
        c = count(fs[-1])
        print(f"{os.path.basename(d)}\t{os.path.basename(fs[-1]).split('.cl_')[0]}\t" +
              " ".join(f"{k}={v}" for k, v in sorted(c.items())))


if __name__ == "__main__":
    main(sys.argv[1:])
