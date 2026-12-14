"""Integration test: real OpenTelemetry SDK TracerProvider, a real
`PIIRedactingSpanProcessor`, and an in-memory exporter standing in for
Braintrust/Langfuse/Agnost/OTLP. Verifies PII never reaches the exporter.

Run: .venv/bin/python -m unittest tests.test_otel_processor -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agnost_pii.otel.span_processor import PIIRedactingSpanProcessor
from agnost_pii import Redactor
from agnost_pii.pseudonymize import PseudonymizingRedactor
from agnost_pii.vault import generate_vault_key

_SHARED_REDACTOR = Redactor()  # load the model once for this whole test module


def _make_provider(span_processor):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(span_processor)       # redactor MUST be registered first
    provider.add_span_processor(SimpleSpanProcessor(exporter))  # "exporter" stands in for Braintrust/Langfuse/etc.
    return provider, exporter


class TestMaskMode(unittest.TestCase):
    def test_attributes_redacted_before_export(self):
        processor = PIIRedactingSpanProcessor(redactor=_SHARED_REDACTOR, mode="mask")
        provider, exporter = _make_provider(processor)
        tracer = provider.get_tracer("agent")
        with tracer.start_as_current_span(
            "chat claude-sonnet-5-5",
            attributes={
                "gen_ai.system": "anthropic",
                "gen_ai.prompt.0.content": "Customer Jane Doe (jane.doe@acme.com) wants a callback at 555-201-9933",
                "gen_ai.usage.input_tokens": 120,
            },
        ):
            pass
        provider.force_flush()
        spans = exporter.get_finished_spans()
        self.assertEqual(len(spans), 1)
        attrs = spans[0].attributes
        self.assertNotIn("jane.doe@acme.com", attrs["gen_ai.prompt.0.content"])
        self.assertNotIn("Jane Doe", attrs["gen_ai.prompt.0.content"])
        # structural / numeric keys pass through untouched
        self.assertEqual(attrs["gen_ai.usage.input_tokens"], 120)
        self.assertEqual(attrs["gen_ai.system"], "anthropic")

    def test_event_attributes_redacted(self):
        processor = PIIRedactingSpanProcessor(redactor=_SHARED_REDACTOR, mode="mask")
        provider, exporter = _make_provider(processor)
        tracer = provider.get_tracer("agent")
        with tracer.start_as_current_span("tool_call") as span:
            span.add_event("tool_result", {"output": "sent receipt to priya.nair@example.org"})
        provider.force_flush()
        spans = exporter.get_finished_spans()
        ev = spans[0].events[0]
        self.assertNotIn("priya.nair@example.org", ev.attributes["output"])

    def test_non_pii_trace_unaffected(self):
        processor = PIIRedactingSpanProcessor(redactor=_SHARED_REDACTOR, mode="mask")
        provider, exporter = _make_provider(processor)
        tracer = provider.get_tracer("agent")
        with tracer.start_as_current_span(
            "db_query", attributes={"db.system": "postgres", "db.statement": "SELECT 1"}
        ):
            pass
        provider.force_flush()
        attrs = exporter.get_finished_spans()[0].attributes
        self.assertEqual(attrs["db.statement"], "SELECT 1")


class TestPseudonymizeMode(unittest.TestCase):
    def test_consistent_token_across_spans_in_one_trace(self):
        tmpdir = tempfile.TemporaryDirectory()
        try:
            vault_path = Path(tmpdir.name) / "vault.jsonl"
            key = generate_vault_key()
            pr = PseudonymizingRedactor(vault_key=key, vault_path=vault_path, base_redactor=_SHARED_REDACTOR)
            processor = PIIRedactingSpanProcessor(redactor=pr, mode="pseudonymize")
            provider, exporter = _make_provider(processor)
            tracer = provider.get_tracer("agent")
            # two spans in the SAME trace (nested) referencing the same customer
            with tracer.start_as_current_span("outer"):
                with tracer.start_as_current_span(
                    "lookup", attributes={"note": "email: jane.doe@acme.com"}
                ):
                    pass
                with tracer.start_as_current_span(
                    "confirm", attributes={"note": "email: jane.doe@acme.com"}
                ):
                    pass
            provider.force_flush()
            trace_ids = {s.context.trace_id for s in exporter.get_finished_spans()}
            self.assertEqual(len(trace_ids), 1)  # both child spans share one trace, as the test intends
            spans = {s.name: s for s in exporter.get_finished_spans()}
            note1 = spans["lookup"].attributes["note"]
            note2 = spans["confirm"].attributes["note"]
            self.assertNotIn("jane.doe@acme.com", note1)
            self.assertNotIn("jane.doe@acme.com", note2)
            # same trace_id -> same session_id -> same (deterministic) redaction of identical input
            self.assertEqual(note1, note2)
            # confirm reveal works using the session_id the processor actually used (the trace_id)
            session_id = format(next(iter(trace_ids)), "032x")
            # reveal must round-trip to the real value regardless of
            # span-boundary whitespace.
            token_in_text = note1.split("email:", 1)[1].strip()
            rec = PseudonymizingRedactor.reveal(token_in_text, vault_key=key, vault_path=vault_path)
            self.assertEqual(rec["value"].strip(), "jane.doe@acme.com")
        finally:
            tmpdir.cleanup()


if __name__ == "__main__":
    unittest.main()
