"""C2: one row per upstream finding / known issue, from a run's issues/, logs and HLO dumps.
Standard library only.

  python analysis/issue_checks.py results/raw/RUN      # prints and writes results/issue_checks.tsv

holds = yes: the finding still reproduces on this run; no: it doesn't (then a positive control on
the older version decides "fixed" against "the check is broken"); ? : the input is missing.
"""
import collections
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from hlo_copies import entry_copies  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "results")


def biggest(d, n=1):
    return sorted(glob.glob(os.path.join(d, "*after_optimizations.txt")), key=os.path.getsize)[-n:]


def status(raw):
    p = os.path.join(raw, "issues", "status.tsv")
    return dict(line.rstrip("\n").split("\t") for line in open(p)) if os.path.exists(p) else {}


def last_error(log):
    if not os.path.exists(log):
        return ""
    lines = [x.strip() for x in open(log, errors="replace") if re.search(r"(Error|ERROR|Exception)\b", x)]
    return lines[-1][:200] if lines else ""


def chain_ms(raw, sub):
    p = os.path.join(raw, "issues", sub, "torch_compile_chain.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))["tensor/large"]["ms_pipe"]


def check_7280(raw):
    off, on, warm = (chain_ms(raw, s) for s in ("7280_cold_off", "7280_cold_on", "7280_warm_on"))
    if None in (off, on, warm):
        return ["7280", "?", "missing chain runs", ""]
    # control: the flag must matter cold (on clearly faster); bug: warm-on looks like cold-off
    control = on < 0.8 * off
    holds = control and abs(warm - off) < abs(warm - on)
    ev = f"cold off {off:.3f} ms, cold on {on:.3f} ms, warm on (cold-off cache) {warm:.3f} ms"
    return ["7280", "yes" if holds else ("no" if control else "? (flag has no cold effect)"), ev,
            "torch.compile chain tensor/large, ms per queued call"]


def check_7277(raw):
    rows = []
    for d in sorted(glob.glob(os.path.join(raw, "dumps*", "mlp_*"))):
        if "jax" in d:
            continue
        c = collections.Counter()
        for f in glob.glob(os.path.join(d, "*after_optimizations.txt")):
            c.update(re.findall(r"\b(tanh|exponential|divide)\(", open(f).read()))
        if c or glob.glob(os.path.join(d, "*after_optimizations.txt")):
            rows.append((os.path.basename(d), c))
    if not rows:
        return ["7277", "?", "no TorchTPU MLP dumps", ""]
    holds = all(c["tanh"] == 0 and c["exponential"] > 0 for _, c in rows)
    ev = "; ".join(f"{n}: tanh {c['tanh']}, exp {c['exponential']}, divide {c['divide']}" for n, c in rows)
    return ["7277", "yes" if holds else "no", ev, "all optimized modules of the MLP forward dump"]


def check_7279(raw):
    d = os.path.join(raw, "dumps_checks", "gpt_compile_sdpa")
    fs = biggest(d, 3)
    if not fs:
        return ["7279", "?", "no torch.compile GPT dump", ""]
    cudnn = sum(len(re.findall(r'op_name="[^"]*cudnn[^"]*"', open(f).read())) for f in fs)
    cp = collections.Counter()
    for f in fs:
        cp.update(entry_copies(f))
    tot = sum(n for (k, _), n in cp.items() if k == "copy")
    sdpa = sum(n for (k, op), n in cp.items() if k == "copy" and ("attention" in op or "sdpa" in op))
    holds = cudnn > 0 and sdpa > tot / 2
    return ["7279", "yes" if holds else "no",
            f"instructions with a cudnn op_name: {cudnn}; copies {tot}, tied to attention {sdpa}",
            "3 largest optimized modules of the torch.compile GPT step"]


def check_status(raw, key, issue, ok_means_fixed, log, note):
    s = status(raw).get(key)
    if s is None:
        return [issue, "?", "not run", note]
    failed = s != "0"
    holds = failed if ok_means_fixed else not failed
    return [issue, "yes" if holds else "no", f"exit {s}" + (f": {last_error(log)}" if failed else ""), note]


def main(raw):
    L = os.path.join(raw, "logs")
    rows = [check_7277(raw),
            check_status(raw, "7278_trainer_splash", "7278", True, os.path.join(L, "issue_7278_trainer_splash.log"),
                         "ATTN=splash MODE=trainer, 8 GPT steps"),
            check_7279(raw), check_7280(raw),
            check_status(raw, "sgd_trainer", "sgd_in_trainer", True, os.path.join(L, "issue_sgd.log"),
                         "torch.tpu.optimizers.Sgd in SingleTraceTrainer"),
            [*check_status(raw, "trainer_exit", "trainer_exit_139", True, os.path.join(L, "issue_trainer_exit.log"),
                           "exit code after a normal SingleTraceTrainer run")]]
    # the exit check holds only for 139 specifically
    s = status(raw).get("trainer_exit")
    if s is not None:
        rows[-1][1] = "yes" if s == "139" else "no"
    out = os.path.join(RES, "issue_checks.tsv")
    # HLO dumps are not committed: off the TPU host the dump-based checks come back "?", so keep
    # the row built where the dumps were (results/raw/<tag>/analysis/issue_checks.tsv) instead.
    built = os.path.join(raw, "analysis", "issue_checks.tsv")
    if os.path.exists(built):
        old = {l.split("\t")[0]: l.rstrip("\n").split("\t") for l in open(built)}
        rows = [old.get(r[0], r) if r[1].startswith("?") else r for r in rows]
    with open(out, "w") as f:
        f.write("issue\tholds\tevidence\tcheck\n")
        for r in rows:
            f.write("\t".join(str(x).replace("\t", " ") for x in r) + "\n")
            print("\t".join(map(str, r)))
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) < 2 or not os.path.isdir(os.path.join(sys.argv[1], "logs")):
        sys.exit("pass a run directory with logs/: results/raw/<run>")
    main(sys.argv[1])
