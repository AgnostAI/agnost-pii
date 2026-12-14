"""Very large documents through the real model: correctness and bounded
memory. Latency grows linearly with size (no hard input cap); see the
skipped multi-megabyte case."""
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from agnost_pii import Redactor
from agnost_pii.sibling_context import redact_tree_sibling_context

_SHARED_REDACTOR = Redactor()


class TestLargeDocumentDegradesGracefully(unittest.TestCase):
    def test_large_single_string_value_no_hang_scales_roughly_linearly(self):
        """~500KB and ~1.5MB single strings must both complete (no hang,
        no exception) within a generous absolute bound, and the larger one
        must not take a wildly disproportionate (super-linear) amount of
        time relative to the smaller one -- confirms "slow but
        proportional", not "blows up"."""
        unit = "x" * 500 + " ordinary trace text, no PII here "
        small_val = (unit * 300)[:500_000]
        big_val = (unit * 900)[:1_500_000]

        t0 = time.time()
        _out_small, stats_small = redact_tree_sibling_context(
            _SHARED_REDACTOR, {"tool": "x", "note": small_val, "recipient": "Jane"},
            variant="per_level_path_gated")
        small_elapsed = time.time() - t0

        t0 = time.time()
        _out_big, stats_big = redact_tree_sibling_context(
            _SHARED_REDACTOR, {"tool": "x", "note": big_val, "recipient": "Jane"},
            variant="per_level_path_gated")
        big_elapsed = time.time() - t0

        self.assertLess(small_elapsed, 60, "500KB value should not take over a minute")
        self.assertLess(big_elapsed, 120, "1.5MB value should not take over two minutes")
        # ~3x the chars should cost well under, say, 10x the time (a loose
        # bound -- this is checking for pathological super-linear blowup,
        # not benchmarking precise throughput).
        ratio_chars = stats_big.chars / max(stats_small.chars, 1)
        ratio_time = big_elapsed / max(small_elapsed, 0.001)
        self.assertLess(ratio_time, ratio_chars * 4,
                         f"time scaled {ratio_time:.1f}x for a {ratio_chars:.1f}x larger "
                         f"document -- looks super-linear, not just slow-but-proportional")

    def test_many_small_sibling_values_also_no_hang(self):
        """A document with many (thousands) of small sibling leaves at one
        JSON level -- a different large-document shape than "one huge
        string" -- also completes without hanging."""
        obj = {"tool": "x", "recipient": "Jane"}
        for i in range(3000):
            obj[f"field_{i}"] = f"value {i}"
        t0 = time.time()
        out, stats = redact_tree_sibling_context(_SHARED_REDACTOR, obj, variant="per_level_path_gated")
        elapsed = time.time() - t0
        self.assertLess(elapsed, 60)
        self.assertEqual(len(out), len(obj))


if __name__ == "__main__":
    unittest.main()
