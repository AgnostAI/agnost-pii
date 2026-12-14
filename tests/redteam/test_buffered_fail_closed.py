"""The buffered cross-span processor must never export raw values, even when
every redaction path raises."""
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agnost_pii.otel.buffered_cross_span import BufferedPIIRedactingSpanProcessor
from agnost_pii.otel.span_processor import PIIRedactingSpanProcessor
from tests.redteam.fakes import FakeRedactor

SECRET = "jane.doe@acme.com"


class BufferedFailClosedTest(unittest.TestCase):
    def test_all_layers_raise_no_raw_export(self):
        exporter = InMemorySpanExporter()
        processor = PIIRedactingSpanProcessor(
            redactor=FakeRedactor({SECRET: "EMAIL"}), cross_span_mode="buffered",
            next_processor=SimpleSpanProcessor(exporter), max_hold_ms=5000)
        provider = TracerProvider()
        provider.add_span_processor(processor)
        tracer = provider.get_tracer("t")

        boom = RuntimeError("forced failure")
        with mock.patch.object(BufferedPIIRedactingSpanProcessor, "_flush_spans_batched", side_effect=boom), \
             mock.patch.object(BufferedPIIRedactingSpanProcessor, "_flush_spans_fallback_independent", side_effect=boom):
            root = tracer.start_span("root")
            child = tracer.start_span("child", context=trace.set_span_in_context(root))
            child.set_attribute("gen_ai.prompt", f"contact {SECRET}")
            child.add_event("msg", {"content": f"email {SECRET}"})
            child.end()
            root.end()
            deadline = time.time() + 10
            while len(exporter.get_finished_spans()) < 2 and time.time() < deadline:
                time.sleep(0.05)

        exported = exporter.get_finished_spans()
        self.assertEqual(len(exported), 2)
        for span in exported:
            self.assertNotIn(SECRET, str(dict(span.attributes or {})))
            for ev in span.events:
                self.assertNotIn(SECRET, str(dict(ev.attributes or {})))


if __name__ == "__main__":
    unittest.main()
