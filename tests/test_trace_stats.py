"""trace_stats on synthetic traces: step split, busy time, within/between-step gaps."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
import trace_stats  # noqa: E402


def trace(modules, extra_ops=()):
    """modules: [(ts_us, dur_us, name)] on the device 'XLA Modules' thread."""
    ev = [{"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "/device:TPU:0"}},
          {"ph": "M", "name": "thread_name", "pid": 1, "tid": 1, "args": {"name": "XLA Modules"}},
          {"ph": "M", "name": "thread_name", "pid": 1, "tid": 2, "args": {"name": "XLA Ops"}},
          {"ph": "M", "name": "process_name", "pid": 2, "args": {"name": "/host:CPU"}}]
    ev += [{"ph": "X", "pid": 1, "tid": 1, "ts": t, "dur": d, "name": n} for t, d, n in modules]
    ev += [{"ph": "X", "pid": 1, "tid": 2, "ts": t, "dur": d, "name": n} for t, d, n in extra_ops]
    ev += [{"ph": "X", "pid": 2, "tid": 9, "ts": 0, "dur": 10_000, "name": "host"}]
    f = tempfile.NamedTemporaryFile("w", suffix=".trace.json", delete=False)
    json.dump({"traceEvents": ev}, f)
    f.close()
    return f.name


class TraceStats(unittest.TestCase):
    def test_two_modules_per_step(self):
        # step 0: 0-100, gap 20, 120-200; step 1 starts after a 500us host gap
        mods = [(0, 100, "a(1)"), (120, 80, "b(2)"), (700, 100, "a(1)"), (820, 80, "b(2)")]
        s = trace_stats.stats(trace(mods, extra_ops=[(0, 100, "fusion")]), 2)
        self.assertFalse(s["uneven_steps"])
        self.assertEqual(s["modules_per_step"], 2)
        self.assertAlmostEqual(s["device_ms_per_step"], 0.18)
        self.assertAlmostEqual(s["step_span_ms"], 0.2)
        self.assertAlmostEqual(s["gaps_in_step_ms"], 0.02)
        self.assertAlmostEqual(s["gap_between_ms"], 0.5)   # host time between steps is not "busy" loss
        self.assertAlmostEqual(s["busy_pct"], 90.0)
        self.assertEqual(s["top_modules"][0][:2], ("a", 1.0))  # launches per step, not raw counts

    def test_overlapping_modules_counted_once(self):
        mods = [(0, 100, "a"), (50, 100, "b")]
        s = trace_stats.stats(trace(mods), 1)
        self.assertAlmostEqual(s["device_ms_per_step"], 0.15)
        self.assertAlmostEqual(s["busy_pct"], 100.0)

    def test_uneven_steps_split_at_largest_gaps(self):
        mods = [(0, 10, "a"), (20, 10, "b"), (30, 10, "c"), (1000, 10, "a"), (1020, 10, "b")]
        s = trace_stats.stats(trace(mods), 2)
        self.assertTrue(s["uneven_steps"])
        self.assertEqual(s["steps"], 2)
        self.assertAlmostEqual(s["gap_between_ms"], 0.96)

    def test_no_device_events(self):
        f = trace([])
        self.assertIn("error", trace_stats.stats(f, 1))


if __name__ == "__main__":
    unittest.main()
