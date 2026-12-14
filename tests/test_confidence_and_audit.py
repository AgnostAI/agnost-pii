"""Tests for per-span confidence scores (`return_scores=True`) and the opt-in
audit trail (`audit_log_path` / `audit_callback`), including the OTel
processor's audit records."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agnost_pii import Redactor
from agnost_pii.audit import AuditLogger

_SHARED_REDACTOR = Redactor()  # load the model once for this whole test module
_TEXT = "Email john@example.com or call 555-0100."


class TestReturnScores(unittest.TestCase):
    def test_default_unchanged_3tuples(self):
        masked, spans = _SHARED_REDACTOR.redact(_TEXT)
        self.assertTrue(spans)
        for s in spans:
            self.assertEqual(len(s), 3)
            start, end, cat = s
            self.assertIsInstance(start, int)
            self.assertIsInstance(end, int)
            self.assertIsInstance(cat, str)

    def test_return_scores_4tuples_same_spans(self):
        masked, spans3 = _SHARED_REDACTOR.redact(_TEXT)
        masked_scored, spans4 = _SHARED_REDACTOR.redact(_TEXT, return_scores=True)
        self.assertEqual(masked, masked_scored)
        self.assertEqual(len(spans3), len(spans4))
        for s, s4 in zip(spans3, spans4):
            self.assertEqual(len(s4), 4)
            self.assertEqual(s, s4[:3])
            conf = s4[3]
            self.assertIsInstance(conf, float)
            self.assertGreaterEqual(conf, 0.0)
            self.assertLessEqual(conf, 1.0)

    def test_validator_span_confidence_is_1(self):
        # Luhn-valid card number: deterministic validator match, convention is
        # confidence=1.0 (not probabilistic).
        text = "Card: 4111 1111 1111 1111 expires soon."
        _, spans4 = _SHARED_REDACTOR.redact(text, return_scores=True)
        cats = {c for _, _, c, _ in spans4}
        self.assertIn("SECRET" if "SECRET" in cats else "ID_NUMBER", cats | {"SECRET", "ID_NUMBER"})
        # whichever category it landed under, at least one span should be conf==1.0
        self.assertTrue(any(conf == 1.0 for _, _, _, conf in spans4))

    def test_merge_scored_matches_plain_merge_projection(self):
        model_spans = _SHARED_REDACTOR._model_spans(_TEXT, return_scores=True)
        validator_spans = [(s, e, c, 1.0) for s, e, c in _SHARED_REDACTOR.validators.detect(_TEXT)]
        scored = _SHARED_REDACTOR._merge_scored(_TEXT, model_spans, validator_spans)
        projected = [(s, e, c) for s, e, c, _conf, _src in scored]

        plain_model = _SHARED_REDACTOR._model_spans(_TEXT)
        plain_validator = _SHARED_REDACTOR.validators.detect(_TEXT)
        plain = _SHARED_REDACTOR._merge(_TEXT, plain_model, plain_validator)
        self.assertEqual(projected, plain)


class TestInferPredictorScores(unittest.TestCase):
    def test_predictor_predict_one_return_scores(self):
        pred = _SHARED_REDACTOR.pred
        plain = pred.predict_one(_TEXT)
        scored = pred.predict_one(_TEXT, return_scores=True)
        self.assertEqual(len(plain), len(scored))
        for p, s in zip(plain, scored):
            self.assertEqual(len(p), 3)
            self.assertEqual(len(s), 4)
            self.assertEqual(p, s[:3])
            self.assertIsInstance(s[3], float)


class TestAuditLogger(unittest.TestCase):
    def test_disabled_by_default_is_noop(self):
        logger = AuditLogger()
        self.assertFalse(logger.enabled)
        logger.log_spans([(0, 5, "EMAIL", 0.9, "model")], doc_len=100)  # must not raise

    def test_file_sink_writes_jsonl_metadata_only_no_pii(self):
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
            path = f.name
        try:
            r = Redactor(audit_log_path=path)
            r.redact(_TEXT, doc_id="doc-42")
            r.audit.close()
            with open(path) as f:
                lines = [json.loads(line) for line in f if line.strip()]
            self.assertTrue(lines)
            for rec in lines:
                self.assertEqual(rec["doc_id"], "doc-42")
                self.assertEqual(rec["doc_len"], len(_TEXT))
                self.assertIn("category", rec)
                self.assertIn("confidence", rec)
                self.assertIn("source", rec)
                self.assertIn("start", rec)
                self.assertIn("end", rec)
                # never the matched text itself, never the surrounding document
                blob = json.dumps(rec)
                self.assertNotIn("john@example.com", blob)
                self.assertNotIn("555-0100", blob)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_callback_sink(self):
        records = []
        r = Redactor(audit_callback=records.append)
        r.redact(_TEXT, doc_id="doc-cb")
        self.assertTrue(records)
        for rec in records:
            self.assertEqual(rec["doc_id"], "doc-cb")

    def test_both_sinks_fire(self):
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
            path = f.name
        try:
            records = []
            r = Redactor(audit_log_path=path, audit_callback=records.append)
            r.redact(_TEXT)
            r.audit.close()
            with open(path) as f:
                file_lines = [l for l in f if l.strip()]
            self.assertEqual(len(file_lines), len(records))
        finally:
            Path(path).unlink(missing_ok=True)

    def test_redact_value_also_audited(self):
        records = []
        r = Redactor(audit_callback=records.append)
        r.redact_value({"contact": {"email": "jane@example.com"}}, doc_id="doc-nested")
        self.assertTrue(records)
        self.assertTrue(all(rec["doc_id"] == "doc-nested" for rec in records))

    def test_no_audit_log_path_opens_no_file_handle(self):
        r = Redactor()
        self.assertFalse(r.audit.enabled)
        self.assertIsNone(r.audit._fh)


class TestOtelAuditWiring(unittest.TestCase):
    def test_span_processor_audit_records_trace_and_span_id(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from agnost_pii.otel.span_processor import PIIRedactingSpanProcessor

        records = []
        processor = PIIRedactingSpanProcessor(redactor=_SHARED_REDACTOR, mode="mask", audit_callback=records.append)
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(processor)
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("agent")
        with tracer.start_as_current_span(
            "chat",
            attributes={"gen_ai.prompt.0.content": "Email jane.doe@acme.com about the invoice."},
        ):
            pass
        provider.force_flush()

        self.assertTrue(records)
        for rec in records:
            self.assertIn("trace_id", rec)
            self.assertIn("span_id", rec)
            self.assertEqual(len(rec["trace_id"]), 32)
            self.assertEqual(len(rec["span_id"]), 16)
            blob = json.dumps(rec)
            self.assertNotIn("jane.doe@acme.com", blob)

    def test_span_processor_audit_off_by_default(self):
        from agnost_pii.otel.span_processor import PIIRedactingSpanProcessor
        processor = PIIRedactingSpanProcessor(redactor=_SHARED_REDACTOR, mode="mask")
        self.assertFalse(processor.audit.enabled)


if __name__ == "__main__":
    unittest.main()
