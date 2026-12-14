"""Stress tests for BufferedPIIRedactingSpanProcessor's bounds: max traces,
max spans per trace, hold timeout, concurrent producers, and shutdown
flushing. Nothing may be dropped or exported unredacted."""
import sys
import threading
import time
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agnost_pii.otel.span_processor import PIIRedactingSpanProcessor
from agnost_pii.otel.buffered_cross_span import BufferedPIIRedactingSpanProcessor
from tests.redteam.fakes import FakeRedactor


def _wait(predicate, timeout=20.0, interval=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


class TestEveryBoundHitInSequence(unittest.TestCase):
    def test_one_trace_hits_span_cap_repeatedly_then_outlives_its_timer_under_trace_pressure(self):
        exporter = InMemorySpanExporter()
        processor = PIIRedactingSpanProcessor(
            redactor=FakeRedactor(), cross_span_mode="buffered",
            next_processor=SimpleSpanProcessor(exporter),
            max_hold_ms=300, max_spans_per_trace=5, max_traces=3,
        )
        provider = TracerProvider()
        provider.add_span_processor(processor)
        tracer = provider.get_tracer("every-bound")

        main_root = tracer.start_span("adversarial_root")
        main_ctx = trace.set_span_in_context(main_root)

        # Hit span_cap_flush repeatedly: 23 non-root children, cap=5 -> at
        # least 4 cap-triggered flushes before the root ever ends.
        for i in range(23):
            c = tracer.start_span(f"child{i}", context=main_ctx)
            c.set_attribute("text", f"segment {i}")
            c.end()

        # While that trace is still open (root never ends yet), flood
        # max_traces pressure with unrelated sibling traces so the SAME
        # processor is juggling trace_cap_overflow_flush at the same time.
        for t in range(10):
            r = tracer.start_span(f"other_root_{t}")
            r.end()  # root span -> immediate root_flush for each of these

        # Now let the adversarial trace's hold timer expire (root still
        # never ends) -- timeout_flush for whatever's left of it.
        _wait(lambda: processor._buffered_impl.stats["timeout_flush"] >= 1
              or len(exporter.get_finished_spans()) >= 23, timeout=3.0)
        time.sleep(0.5)

        exported = exporter.get_finished_spans()
        names = Counter(s.name for s in exported)
        # All 23 children + the 10 single-span "other_root" traces must
        # show up exactly once each -- nothing lost, nothing duplicated,
        # regardless of which bound (cap/timeout/trace-overflow) caught it.
        for i in range(23):
            self.assertEqual(names[f"child{i}"], 1, f"child{i} should be forwarded exactly once")
        for t in range(10):
            self.assertEqual(names[f"other_root_{t}"], 1)

        stats = processor._buffered_impl.stats
        self.assertGreaterEqual(stats["span_cap_flush"], 4, "cap should have fired repeatedly (23/5)")
        self.assertGreaterEqual(stats["root_flush"], 10, "the 10 single-span root traces each root-flush")

        # Finally end the root -- by now its ORIGINAL buffer entry has
        # already been swept away by the timeout (same trace_id, but a
        # fresh buffer gets created for this new on_end call, since the old
        # one was already popped). This exercises the "root arrives late,
        # after its own trace was already force-flushed by another bound"
        # race: it must still be tracked and flushed (by this new buffer's
        # own root_flush trigger), never lost just because an EARLIER
        # buffer for the same trace_id already came and went.
        main_root.end()
        _wait(lambda: Counter(s.name for s in exporter.get_finished_spans())["adversarial_root"] == 1, timeout=3.0)
        processor.shutdown()
        self.assertEqual(Counter(s.name for s in exporter.get_finished_spans())["adversarial_root"], 1)


class TestConcurrentThreadedLoad(unittest.TestCase):
    """Real multi-threaded `on_end` calls, not sequential single-thread
    calls -- the actual concurrency control (self._lock, OrderedDict
    eviction, ThreadPoolExecutor flush) is what's under test here."""

    def test_flood_of_concurrent_traces_and_spans_loses_nothing_and_respects_max_traces(self):
        max_traces = 20
        max_spans_per_trace = 8
        n_traces = 150          # >> max_traces
        spans_per_trace = 15    # >> max_spans_per_trace -> guarantees span_cap_flush fires too

        exporter = InMemorySpanExporter()
        impl = BufferedPIIRedactingSpanProcessor(
            next_processor=SimpleSpanProcessor(exporter),
            redactor=FakeRedactor(), max_hold_ms=4000,
            max_spans_per_trace=max_spans_per_trace, max_traces=max_traces,
        )

        peak_buffered = []
        peak_lock = threading.Lock()
        stop_sampling = threading.Event()

        def _sample_peak():
            while not stop_sampling.is_set():
                with peak_lock:
                    peak_buffered.append(len(impl._buffers))
                time.sleep(0.002)

        sampler = threading.Thread(target=_sample_peak, daemon=True)
        sampler.start()

        total_spans_sent = n_traces * spans_per_trace
        expected_names = [f"t{ti}_s{si}" for ti in range(n_traces) for si in range(spans_per_trace)]

        class _FakeTraceFlags:
            sampled = True

        class _FakeCtx:
            def __init__(self, trace_id):
                self.trace_id = trace_id
                self.trace_flags = _FakeTraceFlags()

        class _FakeSpan:
            __slots__ = ("context", "parent", "_attributes", "_events", "name", "start_time")

            def __init__(self, trace_id, name, is_root):
                self.context = _FakeCtx(trace_id)
                self.parent = None if is_root else object()
                self._attributes = {"name": name}
                self._events = None
                self.name = name
                self.start_time = time.monotonic_ns()

        def _worker(ti):
            trace_id = 0xA0000000 + ti  # distinct per logical trace
            for si in range(spans_per_trace):
                is_root = (si == spans_per_trace - 1)  # root ends LAST, after all children
                span = _FakeSpan(trace_id, f"t{ti}_s{si}", is_root)
                impl.on_end(span)

        threads = [threading.Thread(target=_worker, args=(ti,)) for ti in range(n_traces)]
        t0 = time.monotonic()
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=30)
            self.assertFalse(th.is_alive(), "a worker thread did not finish -- possible deadlock/livelock")
        elapsed = time.monotonic() - t0

        # Drain anything still buffered (traces whose root never "ended"
        # because this fake doesn't guarantee delivery order across threads
        # -- shutdown must still flush everything, never silently drop).
        impl.shutdown()
        stop_sampling.set()
        sampler.join(timeout=2)

        self.assertLess(elapsed, 25, "concurrent flood should complete in bounded wall-clock time")

        exported_names = Counter(s.name for s in exporter.get_finished_spans())
        missing = [n for n in expected_names if exported_names[n] != 1]
        self.assertEqual(missing, [],
                          f"{len(missing)}/{total_spans_sent} spans lost or duplicated under "
                          f"concurrent load (showing up to 10): {missing[:10]}")

        with peak_lock:
            observed_peak = max(peak_buffered) if peak_buffered else 0
        # The real engineering claim under test: even under a concurrent
        # flood with 150 distinct trace_ids hammering one processor at
        # once, the number of SIMULTANEOUSLY buffered trace entries never
        # grows past max_traces by more than a small, bounded race margin
        # (the eviction check happens after insertion, so a brief transient
        # overshoot of a handful of entries mid-insert is expected and
        # acceptable -- unbounded growth is not).
        self.assertLessEqual(
            observed_peak, max_traces + 5,
            f"observed peak buffered trace count {observed_peak} grew far past "
            f"max_traces={max_traces} under concurrent load -- the bound is not holding",
        )


if __name__ == "__main__":
    unittest.main()
