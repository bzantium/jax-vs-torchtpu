"""FLOP and HBM-byte models used for TFLOP/s, roofline and MFU numbers."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
import mlp_common as M  # noqa: E402


class MlpModel(unittest.TestCase):
    def test_fwd_flops(self):
        # two matmuls of N x D x 4D, 2 flops per MAC
        self.assertEqual(M.flops(256, "fwd"), 2 * 256 * M.D * M.F * 2)

    def test_train_is_three_forwards(self):
        self.assertEqual(M.flops(1024, "train"), 3 * M.flops(1024, "fwd"))

    def test_min_bytes_fwd(self):
        w = 2 * M.D * M.F * 2
        self.assertEqual(M.min_bytes(1, "fwd"), w + 2 * M.D * 2)

    def test_intensity_crosses_ridge(self):
        # small-N train sits below the v5e ridge (~240 FLOP/B); the docs must not claim "always compute-bound"
        r = M.derive({"ms": 1.0, "ms_pipe": 1.0}, 256, "train")
        self.assertLess(r["intensity"], r["ridge"])
        r = M.derive({"ms": 1.0, "ms_pipe": 1.0}, 65536, "train")
        self.assertGreater(r["intensity"], r["ridge"])

    def test_roofline_pct(self):
        r = M.derive({"ms": 2.0, "ms_pipe": 1.0}, 16384, "train")
        self.assertAlmostEqual(r["pct_of_roofline"], 100 * r["roofline_ms"] / 2.0)
        self.assertAlmostEqual(r["tflops_pipe"], 2 * r["tflops"])


if __name__ == "__main__":
    unittest.main()
