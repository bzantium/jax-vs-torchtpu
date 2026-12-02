"""The committed tables regenerate from the committed raw JSON, and they back the post's claims."""
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = "v5e-torchtpu030-2026-12-02"


def _copy(tmp):
    dst = Path(tmp) / "repo"
    for d in ("analysis", "results", "docs"):
        shutil.copytree(os.path.join(ROOT, d), dst / d, ignore=shutil.ignore_patterns("figures", "__pycache__"))
    return dst


def _summary(repo, raw):
    return subprocess.run([sys.executable, "analysis/summary.py", raw], cwd=repo, capture_output=True, text=True)


def _train_rows():
    with open(os.path.join(ROOT, "results", "train.tsv")) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return {(r["framework"], r["variant"]): r for r in rows if r["dtype"] == "bf16" and r["data_seed"] == "1"}


class Pipeline(unittest.TestCase):
    def test_summary_regenerates_committed_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _copy(tmp)
            r = _summary(repo, f"results/raw/{TAG}")
            self.assertEqual(r.returncode, 0, r.stderr)
            for name in ("train.tsv", "train_scale.tsv", "block.tsv", "chain.tsv", "mlp.tsv", "env.tsv"):
                with open(os.path.join(ROOT, "results", name)) as f:
                    self.assertEqual((repo / "results" / name).read_text(), f.read(), name)
            with open(os.path.join(ROOT, "docs", "results.md")) as f:
                self.assertEqual((repo / "docs" / "results.md").read_text(), f.read())

    def test_summary_refuses_a_non_run_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _copy(tmp)
            before = (repo / "results" / "train.tsv").read_text()
            self.assertNotEqual(_summary(repo, "results/raw/").returncode, 0)
            self.assertEqual((repo / "results" / "train.tsv").read_text(), before)


    def test_partial_run_keeps_other_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _copy(tmp)
            part = repo / "results" / "raw" / "partial"
            shutil.copytree(repo / "results" / "raw" / TAG / "train", part / "train")
            before = (repo / "results" / "env.tsv").read_text().count("\nmlp/")
            self.assertEqual(_summary(repo, "results/raw/partial").returncode, 0)
            self.assertEqual((repo / "results" / "env.tsv").read_text().count("\nmlp/"), before)


class Claims(unittest.TestCase):
    def test_programs_per_step_and_order(self):
        t = _train_rows()
        keys = [("JAX jit", "-"), ("torch trainer", "h2dnb"), ("torch fuse", "h2dnb"),
                ("torch strict", "h2dnb"), ("torch.compile", "h2dnb")]
        # JAX: the step plus a tiny input-staging program
        self.assertEqual([float(t[k]["modules_per_step"]) for k in keys], [2, 1, 169, 444, 6])
        ms = [float(t[k]["step_ms"]) for k in keys]
        self.assertEqual(ms, sorted(ms))  # fastest to slowest in this order
        # libtpu's softmax rewrite off puts the trainer ahead of JAX's default
        self.assertLess(float(t[("torch trainer", "noflash_h2dnb")]["step_ms"]), ms[0])


if __name__ == "__main__":
    unittest.main()
