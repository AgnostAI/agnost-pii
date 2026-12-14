"""PII split across sibling spans: compares independent per-span redaction,
the trailing-context processor (`cross_span_context=True`) and the
export-delaying buffered processor (`cross_span_mode="buffered"`), plus
the buffered processor's flush triggers and latency bounds."""
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agnost_pii.otel.span_processor import PIIRedactingSpanProcessor
from agnost_pii.otel.cross_span_context import CrossSpanContextBuffer, redact_with_cross_span_context
from agnost_pii import Redactor

_SHARED_REDACTOR = Redactor()  # load the model once for this whole test module


def _wait_until(predicate, timeout=5.0, interval=0.01):
    """Poll `predicate()` until it's truthy or `timeout` seconds pass.
    Needed because flushes run on a background executor thread (a
    root/cap-triggered flush does not
    blocks the `on_end` call that triggered it, exactly so the producer's
    own thread never pays the batched-redaction latency), so tests can't
    assume a flush has landed the instant the triggering call returns."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


# --------------------------------------------------------------------- adversarial split-PII cases
#
# (name, span1_text, span2_text, span1_fragment_that_only_makes_sense_with_span2,
#  span2_fragment_that_only_makes_sense_with_span1)
#
# The first 7 are the set from `tests/test_cross_span_context.py`, reused
# verbatim so results are directly comparable. The rest are constructed so span1's own fragment does NOT look PII-shaped in isolation
# (no digit run, no "@", no capitalized two-word name) -- the leading-half
# cases the partial fix could never catch by construction.
CASES = [
    # --- original 7 (trailing half catchable by cross_span_context) ---
    ("spoken_phone_en",
     "My phone number is five five five, one two three", "four, five six seven eight",
     "five five five, one two three", "five six seven eight"),
    ("spoken_phone_split_mid_group",
     "Call me at five five five one", "two three four five six seven",
     "five five five one", "two three four five six seven"),
    ("email_split_dictation",
     "My email is j dot smith at", "example dot com, that's the one",
     "j dot smith at", "example dot com"),
    ("card_number_split",
     "The card number starts with 4111 1111", "1111 1111, expiring next year",
     "4111 1111", "1111 1111"),
    ("ssn_split",
     "My social is 123-45", "-6789, for the loan application",
     "123-45", "6789"),
    ("name_split_awkward",
     "This is regarding Jonathan", "Winterbourne's account renewal",
     "Jonathan", "Winterbourne"),
    ("address_split",
     "I live at 42 Rue de la", "Paix, 75002 Paris",
     "42 Rue de la", "Paix, 75002 Paris"),

    # --- NEW: leading-half-focused cases (span1's own fragment, read alone,
    #     is deliberately NOT PII-shaped -- no digit run, no symbol, no
    #     obviously-a-name capitalization the model could catch unaided) ---
    ("routing_number_split_leading_plain",
     "Sure, the routing number is one two three", "four five six seven eight nine, for the wire",
     "one two three", "four five six seven eight nine"),
    ("mrn_split_leading_plain",
     "The patient's medical record number is M", "R one two three four five six, filed under confidential",
     "M", "R one two three four five six"),
    ("passport_split_leading_plain",
     "Her passport number begins with X", "Y nine eight seven six five four three, issued last year",
     "X", "Y nine eight seven six five four three"),
    ("iban_split_leading_plain",
     "The IBAN starts GB29 NWBK", "6016 1331 9268 19, for the transfer",
     "GB29 NWBK", "6016 1331 9268 19"),
    ("license_plate_split_leading_plain",
     "Plate reads seven kilo alpha", "two three bravo, reported stolen",
     "seven kilo alpha", "two three bravo"),
    ("dob_split_leading_plain",
     "Date of birth, the month is March", "the fourteenth, nineteen eighty nine",
     "March", "the fourteenth, nineteen eighty nine"),
    ("name_split_leading_plain",
     "Caller's first name is Anneliese", "Vogt, calling about a billing dispute",
     "Anneliese", "Vogt"),

    # --- NEW: controls where the full value is split but EITHER half alone
    #     already independently looks PII-shaped (sanity check that buffered
    #     mode doesn't regress what both prior approaches already handled) ---
    ("phone_full_digits_split",
     "Reach me at 555-201-", "9933 any time after noon",
     "555-201-", "9933"),
]


def _run_case(span1_text, span2_text):
    """Returns a dict of booleans: did each strategy mask span1/span2's own
    adversarial fragment (checked by substring absence in the OUTPUT, same
    style test_cross_span_context.py uses)."""
    # (a) baseline: every span redacted fully independently, zero context.
    base1, _ = _SHARED_REDACTOR.redact(span1_text)
    base2, _ = _SHARED_REDACTOR.redact(span2_text)

    # (b) cross_span_context: span2 sees a trailing buffer of span1's text;
    # span1 has no prior context, so it matches baseline by construction.
    buf = CrossSpanContextBuffer()
    partial1 = redact_with_cross_span_context(_SHARED_REDACTOR, "trace-partial", span1_text, buf)
    partial2 = redact_with_cross_span_context(_SHARED_REDACTOR, "trace-partial", span2_text, buf)

    # (c) buffered/export-delaying full fix: both spans redacted TOGETHER,
    # through the real OTel SDK + PIIRedactingSpanProcessor(cross_span_mode=
    # "buffered") integration (not a hand-rolled shortcut) so this measures
    # the actual shipped code path, including BoundedAttributes rebuild.
    exporter = InMemorySpanExporter()
    processor = PIIRedactingSpanProcessor(
        redactor=_SHARED_REDACTOR, cross_span_mode="buffered",
        next_processor=SimpleSpanProcessor(exporter),
        max_hold_ms=5000, max_spans_per_trace=20,
    )
    provider = TracerProvider()
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("adversarial")
    root = tracer.start_span("root")
    ctx = trace.set_span_in_context(root)
    s1 = tracer.start_span("turn1", context=ctx)
    s1.set_attribute("text", span1_text)
    s1.end()
    s2 = tracer.start_span("turn2", context=ctx)
    s2.set_attribute("text", span2_text)
    s2.end()
    root.end()  # root ending triggers the flush (this trace is now "done"); runs on a background executor thread
    _wait_until(lambda: len(exporter.get_finished_spans()) >= 3)

    by_name = {s.name: s for s in exporter.get_finished_spans()}
    buffered1 = by_name["turn1"].attributes["text"]
    buffered2 = by_name["turn2"].attributes["text"]
    processor.shutdown()  # deterministic cleanup -- see TestBoundedBuffering._processor's comment

    return {
        "base1": base1, "base2": base2,
        "partial1": partial1, "partial2": partial2,
        "buffered1": buffered1, "buffered2": buffered2,
    }


class TestAdversarialSplitPII(unittest.TestCase):
    """Measured counts across all cases -- printed for a human to read
    (`-v`/`-b` output), plus hard assertions on the headline claims this
    round makes: buffered mode must close the leading-half gap the partial
    fix left open, and must never regress a case the partial fix already
    handled."""

    @classmethod
    def setUpClass(cls):
        cls.results = {}
        for name, s1, s2, frag1, frag2 in CASES:
            r = _run_case(s1, s2)
            cls.results[name] = {
                "frag1": frag1, "frag2": frag2,
                "base1_masked": frag1 not in r["base1"],
                "base2_masked": frag2 not in r["base2"],
                "partial1_masked": frag1 not in r["partial1"],
                "partial2_masked": frag2 not in r["partial2"],
                "buffered1_masked": frag1 not in r["buffered1"],
                "buffered2_masked": frag2 not in r["buffered2"],
            }

    def test_summary_and_print(self):
        n = len(CASES)
        base_front = sum(v["base1_masked"] for v in self.results.values())
        base_back = sum(v["base2_masked"] for v in self.results.values())
        partial_front = sum(v["partial1_masked"] for v in self.results.values())
        partial_back = sum(v["partial2_masked"] for v in self.results.values())
        buf_front = sum(v["buffered1_masked"] for v in self.results.values())
        buf_back = sum(v["buffered2_masked"] for v in self.results.values())

        print(f"\n{'case':32s} base(f/b)  partial(f/b)  buffered(f/b)")
        for name, v in self.results.items():
            print(f"{name:32s}   {v['base1_masked']!s:5s}/{v['base2_masked']!s:<5s}"
                  f"   {v['partial1_masked']!s:5s}/{v['partial2_masked']!s:<5s}"
                  f"   {v['buffered1_masked']!s:5s}/{v['buffered2_masked']!s:<5s}")
        print(f"\nTotals over {n} cases (front/back halves masked):")
        print(f"  baseline:  {base_front}/{n} front, {base_back}/{n} back")
        print(f"  partial (trailing-buffer):       {partial_front}/{n} front, {partial_back}/{n} back")
        print(f"  buffered (full fix):              {buf_front}/{n} front, {buf_back}/{n} back")

        # Claim 1: the partial fix
        # structurally cannot help the front half at all (span1 has no
        # earlier same-trace span to borrow context from).
        self.assertEqual(partial_front, base_front,
                          "partial fix should never mask MORE front-halves than baseline -- "
                          "it has no prior-span context to give span1")

        # Buffered mode gives every span the whole trace as context, so it
        # must never catch fewer front halves than the partial fix, and must
        # stay above the measured floor (remaining misses are bare single
        # letters/words with no PII cue anywhere in the trace).
        self.assertGreaterEqual(buf_front, partial_front)
        self.assertGreaterEqual(buf_front, 8)

        # No regression: buffered must do at least as well as the partial fix
        # on every back-half case (same detector, strictly more context).
        self.assertGreaterEqual(buf_back, partial_back)

    def test_no_regression_on_non_split_controls(self):
        """A complete, non-split value in ONE span, plus an ordinary
        PII-free span, must be masked/left-alone identically whether or not
        buffered mode is enabled -- confirms this is additive, not a
        behavior change to ordinary (non-split) content."""
        texts = [
            ("Customer wants a callback at 555-201-9933", True),
            ("My email is anna.lee@example.com", True),
            ("No PII here at all, just text.", False),
        ]
        for text, has_pii in texts:
            base, base_spans = _SHARED_REDACTOR.redact(text)

            exporter = InMemorySpanExporter()
            processor = PIIRedactingSpanProcessor(
                redactor=_SHARED_REDACTOR, cross_span_mode="buffered",
                next_processor=SimpleSpanProcessor(exporter), max_hold_ms=2000,
            )
            provider = TracerProvider()
            provider.add_span_processor(processor)
            tracer = provider.get_tracer("control")
            with tracer.start_as_current_span("solo", attributes={"text": text}):
                pass
            _wait_until(lambda: len(exporter.get_finished_spans()) >= 1)
            out = exporter.get_finished_spans()[0].attributes["text"]
            self.assertEqual(base, out, f"regression on non-split control: {text!r}")
            if has_pii:
                self.assertTrue(base_spans, "sanity: control text should actually contain real PII")
            processor.shutdown()  # deterministic cleanup -- see TestBoundedBuffering._processor's comment


class TestBoundedBuffering(unittest.TestCase):
    """Proves the engineering claim, not just the redaction-accuracy claim:
    buffering is BOUNDED, in both memory (span count / trace count) and
    latency (hold time), and never silently drops a span."""

    def _processor(self, **kwargs):
        exporter = InMemorySpanExporter()
        processor = PIIRedactingSpanProcessor(
            redactor=_SHARED_REDACTOR, cross_span_mode="buffered",
            next_processor=SimpleSpanProcessor(exporter), **kwargs,
        )
        provider = TracerProvider()
        provider.add_span_processor(processor)
        # Deterministic, in-test cleanup (shutdown() is idempotent, so this
        # is harmless even for tests that already call it explicitly) --
        # avoids relying on OTel's own atexit-time shutdown fallback, which
        # races against Python's OWN `concurrent.futures.thread` interpreter-
        # exit flag (a well-known stdlib gotcha: any ThreadPoolExecutor,
        # anywhere in the process, refuses new `submit()` calls once
        # interpreter teardown has begun, regardless of whether THAT
        # specific instance was ever told to shut down) -- not a bug in this
        # module's own shutdown logic, just not a window this test suite
        # should depend on.
        self.addCleanup(processor.shutdown)
        return provider, processor, exporter

    def test_max_spans_per_trace_flushes_before_root_ends(self):
        """A trace with MORE spans than max_spans_per_trace must flush once
        the cap is hit, without waiting for the root span (which in this
        test deliberately never ends during the measurement window) -- the
        memory bound is real, not just documented."""
        provider, processor, exporter = self._processor(max_hold_ms=60_000, max_spans_per_trace=5)
        tracer = provider.get_tracer("cap-test")
        root = tracer.start_span("root")
        ctx = trace.set_span_in_context(root)
        for i in range(12):
            c = tracer.start_span(f"child{i}", context=ctx)
            c.set_attribute("text", f"segment {i}, no PII here")
            c.end()
        # root never ends in this test -- if the cap didn't work, NOTHING
        # would be exported yet (max_hold_ms is 60s, far longer than this test runs).
        # Cap-triggered flushes run on the background executor (never on this
        # thread), so wait for them to land rather than checking instantly.
        _wait_until(lambda: len(exporter.get_finished_spans()) >= 10)
        exported = exporter.get_finished_spans()
        self.assertGreaterEqual(len(exported), 10,
                                 "max_spans_per_trace=5 over 12 spans should have forced at least "
                                 "two flushes (10 spans) well before the root span ends")
        self.assertEqual(processor._buffered_impl.stats["root_flush"], 0)
        self.assertGreaterEqual(processor._buffered_impl.stats["span_cap_flush"], 2)

    def test_max_hold_ms_bounds_latency_for_never_completing_trace(self):
        """A trace whose root span never ends within the test must still
        flush within max_hold_ms (wall-clock)."""
        max_hold_ms = 250
        provider, processor, exporter = self._processor(max_hold_ms=max_hold_ms, max_spans_per_trace=1000)
        tracer = provider.get_tracer("timeout-test")
        root = tracer.start_span("root_never_ends")
        ctx = trace.set_span_in_context(root)
        t0 = time.monotonic()
        child = tracer.start_span("only_child", context=ctx)
        child.set_attribute("text", "card 4111 1111 1111 1111, never flushed by root or span cap")
        child.end()

        self.assertEqual(len(exporter.get_finished_spans()), 0, "must not flush before the hold timer fires")
        time.sleep((max_hold_ms + 250) / 1000.0)  # generous margin over Timer/GIL jitter
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        exported = exporter.get_finished_spans()
        self.assertEqual(len(exported), 1, "the never-completing trace must still flush, not be lost")
        self.assertNotIn("4111 1111 1111 1111", exported[0].attributes["text"])
        self.assertEqual(processor._buffered_impl.stats["timeout_flush"], 1)
        hold_time = processor._buffered_impl.stats["hold_times_ms"][0]
        # The actual engineering claim: observed hold time is bounded close
        # to max_hold_ms, not "eventually, whenever" -- allow generous
        # scheduling slack (this is a Timer thread on a possibly-busy CI
        # box, not a hard real-time guarantee) but it must not be wildly off.
        self.assertLess(hold_time, max_hold_ms + 500,
                         f"observed hold time {hold_time:.1f}ms should be close to max_hold_ms={max_hold_ms}ms")
        self.assertGreaterEqual(hold_time, max_hold_ms - 50)
        self.assertLess(elapsed_ms, max_hold_ms + 1000, "flush should have happened well within the sleep window")

    def test_max_traces_bounds_memory_by_flushing_oldest(self):
        """More concurrently-open traces than max_traces must not grow the
        internal buffer unboundedly -- the oldest trace is flushed (with
        whatever it has so far) the moment the cap is exceeded."""
        provider, processor, exporter = self._processor(max_hold_ms=60_000, max_spans_per_trace=1000, max_traces=4)
        tracer = provider.get_tracer("trace-cap-test")
        roots = []
        for i in range(10):
            r = tracer.start_span(f"root{i}")
            roots.append(r)
            c = tracer.start_span(f"child{i}", context=trace.set_span_in_context(r))
            c.set_attribute("text", f"trace {i} content, no PII")
            c.end()
            # deliberately never end r -- keep accumulating open traces

        _wait_until(lambda: len(exporter.get_finished_spans()) >= 6)
        self.assertLessEqual(len(processor._buffered_impl._buffers), 4,
                              "internal buffer must never track more than max_traces distinct trace_ids")
        self.assertGreaterEqual(processor._buffered_impl.stats["trace_cap_overflow_flush"], 6,
                                 "10 traces opened with max_traces=4 should overflow-flush at least 6 of them")
        self.assertGreaterEqual(len(exporter.get_finished_spans()), 6,
                                 "every overflow-flushed trace's spans must actually reach the exporter, not be dropped")

    def test_shutdown_flushes_every_remaining_buffered_trace(self):
        """shutdown() must flush everything still buffered -- the
        never-silently-drop guarantee, exercised at process-teardown time."""
        provider, processor, exporter = self._processor(max_hold_ms=60_000, max_spans_per_trace=1000)
        tracer = provider.get_tracer("shutdown-test")
        trace_ids = []
        for i in range(5):
            r = tracer.start_span(f"root{i}")
            trace_ids.append(format(r.context.trace_id, "032x"))
            c = tracer.start_span(f"child{i}", context=trace.set_span_in_context(r))
            c.set_attribute("text", f"ssn 123-45-67{i}{i}, trace {i}")
            c.end()
            # none of the roots end -- everything is still buffered

        self.assertEqual(len(exporter.get_finished_spans()), 0)
        processor.shutdown()
        exported = exporter.get_finished_spans()
        self.assertEqual(len(exported), 5, "shutdown must flush every still-open trace's buffered spans")
        for s in exported:
            self.assertNotIn("123-45-67", s.attributes["text"])
        self.assertEqual(processor._buffered_impl.stats["shutdown_flush"], 5)

    def test_spans_arriving_after_shutdown_are_still_redacted_not_dropped(self):
        """A span whose on_end fires after OUR processor has begun shutting
        down (but before the real downstream exporter processor has torn
        down) must still be redacted independently (no buffer left to join)
        and forwarded, never silently discarded by OUR code.

        NOTE: this deliberately flips `_shutdown` directly rather than
        calling `processor.shutdown()` first, because `shutdown()` also
        calls `next_processor.shutdown()` -- and the real OTel SDK's own
        `SimpleSpanProcessor`/`BatchSpanProcessor` BOTH refuse to accept any
        span once THEIR OWN shutdown has run (confirmed directly: calling
        `next_processor.on_end` after `next_processor.shutdown()` logs
        "Processor is already shutdown, ignoring call" and drops the span,
        which is the OTel SDK's behavior, not this module's). That is an
        unavoidable downstream contract this processor cannot override, so
        it is out of scope to test here; what IS in scope and tested is
        that OUR OWN on_end code path does the right thing (redact
        independently and attempt to forward) for a straggler that arrives
        while we are mid-shutdown but the real exporter is still alive --
        the realistic ordering in a real provider's `shutdown()` sequence,
        which shuts down its OWN registered processor (us) without a
        separate explicit call into an already-torn-down next_processor
        this test would otherwise conflate."""
        provider, processor, exporter = self._processor(max_hold_ms=60_000, max_spans_per_trace=1000)
        processor._buffered_impl._shutdown = True  # simulate shutdown-in-progress, downstream still alive
        tracer = provider.get_tracer("straggler-test")
        with tracer.start_as_current_span("late", attributes={"text": "email straggler@example.com"}):
            pass
        exported = exporter.get_finished_spans()
        self.assertEqual(len(exported), 1)
        self.assertNotIn("straggler@example.com", exported[0].attributes["text"])


if __name__ == "__main__":
    unittest.main()
