"""Span status descriptions (often exception messages) must be redacted too."""
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Status, StatusCode

from agnost_pii.otel.span_processor import PIIRedactingSpanProcessor
from tests.redteam.fakes import FakeRedactor

SECRET = "john@example.com"


def _export_one(**kwargs):
    exp = InMemorySpanExporter()
    tp = TracerProvider()
    redactor = FakeRedactor({SECRET: "EMAIL"})
    if kwargs:
        tp.add_span_processor(PIIRedactingSpanProcessor(
            redactor=redactor, next_processor=SimpleSpanProcessor(exp), **kwargs))
    else:
        tp.add_span_processor(PIIRedactingSpanProcessor(redactor=redactor))
        tp.add_span_processor(SimpleSpanProcessor(exp))
    with tp.get_tracer("t").start_as_current_span("tool") as span:
        span.set_status(Status(StatusCode.ERROR, f"lookup failed for {SECRET}"))
    deadline = time.time() + 5
    while not exp.get_finished_spans() and time.time() < deadline:
        time.sleep(0.02)
    return exp.get_finished_spans()[0]


class StatusMessageTest(unittest.TestCase):
    def test_default_mode(self):
        self.assertNotIn(SECRET, _export_one().status.description)

    def test_buffered_mode(self):
        out = _export_one(cross_span_mode="buffered", max_hold_ms=100)
        self.assertNotIn(SECRET, out.status.description)


if __name__ == "__main__":
    unittest.main()
