"""Fail-closed guarantees when redaction itself fails.

If redaction raises (deep nesting, validator bugs, anything), the OTel
processors must never export raw content and the buffered processor must
never silently drop a trace. Covers the depth caps in every JSON walker and
the layered fallbacks in `span_processor.on_end` and
`buffered_cross_span._flush_spans`."""
import json
import logging
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agnost_pii.otel.span_processor import PIIRedactingSpanProcessor, _REDACTION_FAILED_PLACEHOLDER
from tests.redteam.fakes import BoomRedactor, FakeRedactor, deep_json_string, make_deeply_nested


def _wait(predicate, timeout=5.0, interval=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


class TestBufferedModeFailsClosedOnException(unittest.TestCase):
    """cross_span_mode='buffered': an exception during one span's flush must
    NOT destroy the whole trace's buffered spans -- it must fall back to
    independent per-span redaction (loudly logged), never silent loss."""

    def test_exception_during_flush_falls_back_instead_of_silent_drop(self):
        exporter = InMemorySpanExporter()
        processor = PIIRedactingSpanProcessor(
            redactor=BoomRedactor(trigger="BOOM"), cross_span_mode="buffered",
            next_processor=SimpleSpanProcessor(exporter),
            max_hold_ms=2000, max_spans_per_trace=20,
        )
        provider = TracerProvider()
        provider.add_span_processor(processor)
        tracer = provider.get_tracer("crash-test")

        root = tracer.start_span("root")
        ctx = trace.set_span_in_context(root)
        benign = tracer.start_span("benign_child", context=ctx)
        benign.set_attribute("note", "ordinary span, nothing weird, no PII")
        benign.end()
        evil = tracer.start_span("evil_child", context=ctx)
        evil.set_attribute("payload", "trigger BOOM here")
        evil.end()

        with self.assertLogs("agnost_pii.otel.buffered_cross_span", level="ERROR") as cap:
            root.end()  # triggers root_flush on the background executor
            self.assertTrue(_wait(lambda: len(exporter.get_finished_spans()) >= 3))

        exported = exporter.get_finished_spans()
        names = {s.name for s in exported}

        # THE FIX: every span -- including the one that never touched the
        # trigger, and the root -- is still forwarded exactly once. Nothing
        # silently vanishes anymore.
        self.assertEqual(len(exported), 3, "all 3 spans must be forwarded, not dropped")
        self.assertEqual(names, {"root", "benign_child", "evil_child"})

        # The failure was LOUD, not silent: something was logged about it,
        # mentioning the fallback path, not swallowed into an unretrieved Future.
        self.assertTrue(
            any("falling back to independent" in msg or "fallback" in msg.lower() for msg in cap.output),
            f"expected a loud log about the fallback, got: {cap.output}",
        )

        by_name = {s.name: s for s in exported}
        # The benign span, which never touched the trigger, must still have
        # its (harmless) content -- untouched by the trigger, so no reason to
        # mask it.
        self.assertIn("ordinary span", by_name["benign_child"].attributes["note"])
        # The evil span's triggering content must NEVER be forwarded raw --
        # either redacted normally or masked by the deeper per-span fallback,
        # but never the literal raw trigger text.
        evil_payload = by_name["evil_child"].attributes["payload"]
        self.assertNotIn("trigger BOOM here", evil_payload,
                          "the exact raw triggering content must never reach the exporter")

        result = processor.shutdown()
        # shutdown() still completes without raising; the important
        # assertion is that data wasn't lost (above), not this value.
        self.assertIsNone(result)
        self.assertEqual(len(exporter.get_finished_spans()), 3)

    def test_recursion_error_no_longer_crashes_the_buffered_path(self):
        """Deeply nested JSON in one span attribute (un-mocked): the depth cap
        in `_decode_json_strings` must prevent any RecursionError, and every
        span must be forwarded."""
        exporter = InMemorySpanExporter()
        processor = PIIRedactingSpanProcessor(
            redactor=BoomRedactor(trigger="__never_matches__"),  # real code path, never raises itself
            cross_span_mode="buffered",
            next_processor=SimpleSpanProcessor(exporter),
            max_hold_ms=2000, max_spans_per_trace=20,
        )
        provider = TracerProvider()
        provider.add_span_processor(processor)
        tracer = provider.get_tracer("crash-test-recursion")

        deep_json = deep_json_string(3000)  # well past the measured ~485-996 crash range
        root = tracer.start_span("root")
        ctx = trace.set_span_in_context(root)
        benign = tracer.start_span("benign_child", context=ctx)
        benign.set_attribute("note", "ordinary span")
        benign.end()
        evil = tracer.start_span("evil_child", context=ctx)
        evil.set_attribute("payload", deep_json)
        evil.end()
        root.end()

        self.assertTrue(_wait(lambda: len(exporter.get_finished_spans()) >= 3))
        exported = exporter.get_finished_spans()
        self.assertEqual(len(exported), 3,
                          "the depth cap must prevent the RecursionError entirely -- "
                          "all 3 spans (no crash, no fallback needed) must be forwarded")
        # stats should show a normal root_flush with NO fallback invoked
        # (the batched path itself must have succeeded, not merely recovered).
        self.assertEqual(processor._buffered_impl.stats["root_flush"], 1)

    def test_general_exception_not_just_recursion_falls_back_cleanly(self):
        """Proves the exception-handling fix is general, not special-cased to
        RecursionError: an arbitrary exception type (unrelated to recursion
        or to the specific SSN/BOOM substrings used elsewhere) raised deep
        inside redaction still triggers the independent-per-span fallback,
        and still forwards every span."""
        class WeirdFailure(Exception):
            pass

        exporter = InMemorySpanExporter()
        processor = PIIRedactingSpanProcessor(
            redactor=BoomRedactor(trigger="ZZZTRIGGERZZZ", exc_type=WeirdFailure),
            cross_span_mode="buffered",
            next_processor=SimpleSpanProcessor(exporter),
            max_hold_ms=2000, max_spans_per_trace=20,
        )
        provider = TracerProvider()
        provider.add_span_processor(processor)
        tracer = provider.get_tracer("crash-test-generic")

        root = tracer.start_span("root")
        ctx = trace.set_span_in_context(root)
        ok1 = tracer.start_span("ok_sibling_1", context=ctx)
        ok1.set_attribute("data", "nothing interesting here")
        ok1.end()
        bad = tracer.start_span("bad_sibling", context=ctx)
        bad.set_attribute("data", "ZZZTRIGGERZZZ causes a weird failure")
        bad.end()
        ok2 = tracer.start_span("ok_sibling_2", context=ctx)
        ok2.set_attribute("data", "also nothing interesting")
        ok2.end()
        root.end()

        self.assertTrue(_wait(lambda: len(exporter.get_finished_spans()) >= 4))
        exported = exporter.get_finished_spans()
        self.assertEqual(len(exported), 4, "an arbitrary custom exception type must not change the outcome: "
                                            "all 4 spans must still be forwarded")
        by_name = {s.name: s for s in exported}
        self.assertNotIn("ZZZTRIGGERZZZ causes a weird failure", by_name["bad_sibling"].attributes["data"])
        self.assertIn("nothing interesting", by_name["ok_sibling_1"].attributes["data"])
        self.assertIn("nothing interesting", by_name["ok_sibling_2"].attributes["data"])


class TestDefaultModeFailsClosedOnException(unittest.TestCase):
    """Default (non-buffered, independent-span) mode: an exception during
    redaction must mask the span's content, not export it raw."""

    def test_exception_during_redact_masks_instead_of_leaking_raw(self):
        exporter = InMemorySpanExporter()
        processor = PIIRedactingSpanProcessor(redactor=BoomRedactor(trigger="SENSITIVE_SSN_078051120"))
        provider = TracerProvider()
        provider.add_span_processor(processor)       # redactor registered FIRST, per the documented contract
        provider.add_span_processor(SimpleSpanProcessor(exporter))

        tracer = provider.get_tracer("crash-test-leak")
        with self.assertLogs("agnost_pii.otel.span_processor", level="ERROR") as cap:
            s = tracer.start_span("leaky_span")
            s.set_attribute("payload", "contains SENSITIVE_SSN_078051120 unredacted")
            s.set_attribute("harmless", 42)  # non-string, structural-adjacent: must survive untouched
            s.end()
            time.sleep(0.3)

        exported = exporter.get_finished_spans()
        self.assertEqual(len(exported), 1, "the span still gets exported (not dropped)")
        # THE FIX: the raw SSN must never reach the exporter -- the whole
        # string attribute is masked instead.
        self.assertNotIn("SENSITIVE_SSN_078051120", exported[0].attributes["payload"])
        self.assertEqual(exported[0].attributes["payload"], _REDACTION_FAILED_PLACEHOLDER)
        # Non-string attributes are left alone even in the failure fallback.
        self.assertEqual(exported[0].attributes["harmless"], 42)
        # The failure must be loud (logged), not silent.
        self.assertTrue(
            any("failing CLOSED" in msg or "redaction raised" in msg for msg in cap.output),
            f"expected a loud log about the masked fallback, got: {cap.output}",
        )

    def test_exception_in_one_event_does_not_leak_that_events_content(self):
        """A second, independent exercise of the same fix: the trigger lives
        inside an EVENT's attributes (not the span's own attributes) -- the
        masking fallback must cover events too, since `on_end` rebuilds both
        together in one try block."""
        exporter = InMemorySpanExporter()
        processor = PIIRedactingSpanProcessor(redactor=BoomRedactor(trigger="EVENT_SECRET_XYZ"))
        provider = TracerProvider()
        provider.add_span_processor(processor)
        provider.add_span_processor(SimpleSpanProcessor(exporter))

        tracer = provider.get_tracer("crash-test-event-leak")
        s = tracer.start_span("span_with_event")
        s.add_event("tool_call", attributes={"args": "payload has EVENT_SECRET_XYZ in it"})
        s.end()
        time.sleep(0.3)

        exported = exporter.get_finished_spans()
        self.assertEqual(len(exported), 1)
        event = exported[0].events[0]
        self.assertNotIn("EVENT_SECRET_XYZ", event.attributes["args"])


class TestRecursionErrorDepthCapPreventsCrash(unittest.TestCase):
    """The depth caps prevent RecursionError far past the depths where the
    uncapped walkers used to crash (~485 and ~996 levels)."""

    def test_sibling_context_walker_no_longer_crashes_past_old_threshold(self):
        from agnost_pii.sibling_context import redact_tree_sibling_context
        fr = FakeRedactor()
        # Uncapped, this walker crashed at ~485-600 levels; go far deeper.
        result, stats = redact_tree_sibling_context(fr, make_deeply_nested(5000), variant="per_level_path_gated")
        self.assertIsNotNone(result)
        # A depth well below the cap must still behave exactly as before
        # (structural redaction, not the opaque-blob fallback).
        shallow_result, _ = redact_tree_sibling_context(fr, make_deeply_nested(10), variant="per_level_path_gated")
        self.assertIsInstance(shallow_result, dict)

    def test_redact_value_walker_no_longer_crashes_past_old_threshold(self):
        from agnost_pii import Redactor
        fr = Redactor.__new__(Redactor)
        fr.use_int8_onnx = False
        from tests.redteam.fakes import FakeValidators
        fr.validators = FakeValidators()
        fr._model_spans = lambda text: []
        # Uncapped, this walker crashed at ~996-1500 levels; go far deeper.
        result = fr.redact_value(make_deeply_nested(5000))
        self.assertIsNotNone(result)
        shallow = fr.redact_value(make_deeply_nested(10))
        self.assertIsInstance(shallow, dict)

    def test_otel_span_processor_json_walker_no_longer_crashes(self):
        """The OTel processor's own JSON walker has an independent depth cap
        (`_MAX_JSON_DEPTH`)."""
        from agnost_pii.otel.span_processor import _redact_value
        deep_json_str = deep_json_string(3000)
        result = _redact_value(lambda text: text, deep_json_str)
        self.assertIsInstance(result, str)
        self.assertTrue(result)


if __name__ == "__main__":
    unittest.main()
