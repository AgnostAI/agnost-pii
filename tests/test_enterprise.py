"""Non-blocking OTel processor, stats, customization, model checksum
verification and vault hardening."""
import json
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Status, StatusCode

from agnost_pii import Redactor
from agnost_pii._model.validators import Validators
from agnost_pii.otel import PIIRedactingSpanProcessor
from agnost_pii.pseudonymize import PseudonymizingRedactor
from agnost_pii.vault import Vault, generate_vault_key, rotate_key

SECRET = "jane.doe@acme.com"


class SlowRedactor:
    """Masks SECRET after a delay; optionally raises."""

    def __init__(self, delay=0.0, fail=False):
        self.delay, self.fail = delay, fail

    def redact(self, text, field=None, parent=None, **_):
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("boom")
        if SECRET in text:
            i = text.index(SECRET)
            return text.replace(SECRET, "[EMAIL_1]"), [(i, i + len(SECRET), "EMAIL")]
        return text, []


def _provider(processor):
    tp = TracerProvider()
    tp.add_span_processor(processor)
    return tp


def _end_span(tp, value=f"contact {SECRET}"):
    with tp.get_tracer("t").start_as_current_span("tool") as span:
        span.set_attribute("gen_ai.prompt", value)
        span.set_attribute("gen_ai.usage.input_tokens", 12)
        span.add_event("msg", {"content": value})
        span.set_status(Status(StatusCode.ERROR, f"failed for {SECRET}"))


def _assert_no_raw(test, spans):
    for span in spans:
        test.assertNotIn(SECRET, json.dumps(dict(span.attributes or {})))
        for ev in span.events:
            test.assertNotIn(SECRET, json.dumps(dict(ev.attributes or {})))
        test.assertNotIn(SECRET, span.status.description or "")


class AsyncProcessorTest(unittest.TestCase):
    def test_on_end_does_not_block_and_nothing_raw_is_exported(self):
        exp = InMemorySpanExporter()
        proc = PIIRedactingSpanProcessor(redactor=SlowRedactor(delay=0.05), next_processor=SimpleSpanProcessor(exp))
        tp = _provider(proc)
        tracer = tp.get_tracer("t")
        span = tracer.start_span("tool")
        span.set_attribute("gen_ai.prompt", f"contact {SECRET}")
        t0 = time.perf_counter()
        span.end()
        self.assertLess((time.perf_counter() - t0) * 1000, 5.0)
        for _ in range(4):
            _end_span(tp)
        self.assertTrue(proc.force_flush(10000))
        spans = exp.get_finished_spans()
        self.assertEqual(len(spans), 5)
        _assert_no_raw(self, spans)
        self.assertEqual(spans[1].attributes["gen_ai.usage.input_tokens"], 12)
        self.assertIn("[EMAIL_1]", spans[1].attributes["gen_ai.prompt"])
        st = proc.stats()
        self.assertEqual(st["spans_processed"], 5)
        self.assertEqual(st["spans_with_redactions"], 5)
        self.assertGreaterEqual(st["redactions_by_category"]["EMAIL"], 5)
        self.assertEqual(st["queue_depth"], 0)
        self.assertGreater(st["latency_ms"]["p50"], 0)
        proc.shutdown()

    def test_overflow_mask(self):
        exp = InMemorySpanExporter()
        proc = PIIRedactingSpanProcessor(redactor=SlowRedactor(delay=0.2), next_processor=SimpleSpanProcessor(exp),
                                         max_queue_size=1)
        tp = _provider(proc)
        for _ in range(6):
            _end_span(tp)
        proc.force_flush(10000)
        spans = exp.get_finished_spans()
        self.assertEqual(len(spans), 6)
        _assert_no_raw(self, spans)
        st = proc.stats()
        self.assertGreaterEqual(st["overflow_masked"], 1)
        self.assertEqual(st["spans_processed"], 6)
        masked = [s for s in spans if s.attributes["gen_ai.prompt"] == "[REDACTION_FAILED]"]
        self.assertEqual(len(masked), st["overflow_masked"])
        self.assertEqual(masked[0].attributes["gen_ai.usage.input_tokens"], 12)
        proc.shutdown()

    def test_overflow_drop(self):
        exp = InMemorySpanExporter()
        proc = PIIRedactingSpanProcessor(redactor=SlowRedactor(delay=0.2), next_processor=SimpleSpanProcessor(exp),
                                         max_queue_size=1, on_overflow="drop")
        tp = _provider(proc)
        for _ in range(6):
            _end_span(tp)
        proc.force_flush(10000)
        st = proc.stats()
        self.assertGreaterEqual(st["overflow_dropped"], 1)
        self.assertEqual(len(exp.get_finished_spans()), 6 - st["overflow_dropped"])
        _assert_no_raw(self, exp.get_finished_spans())
        proc.shutdown()

    def test_shutdown_drains_queue(self):
        exp = InMemorySpanExporter()
        nxt = SimpleSpanProcessor(exp)
        proc = PIIRedactingSpanProcessor(redactor=SlowRedactor(delay=0.02), next_processor=nxt)
        tp = _provider(proc)
        for _ in range(10):
            _end_span(tp)
        with mock.patch.object(nxt, "shutdown", wraps=nxt.shutdown) as next_shutdown:
            proc.shutdown()
            next_shutdown.assert_called_once()
        self.assertEqual(len(exp.get_finished_spans()), 10)
        _assert_no_raw(self, exp.get_finished_spans())
        self.assertFalse(proc._worker.is_alive())

    def test_redaction_failure_is_masked_and_counted(self):
        exp = InMemorySpanExporter()
        proc = PIIRedactingSpanProcessor(redactor=SlowRedactor(fail=True), next_processor=SimpleSpanProcessor(exp))
        tp = _provider(proc)
        _end_span(tp)
        proc.force_flush(10000)
        [span] = exp.get_finished_spans()
        _assert_no_raw(self, [span])
        self.assertEqual(span.attributes["gen_ai.prompt"], "[REDACTION_FAILED]")
        self.assertEqual(proc.stats()["failures"], 1)
        proc.shutdown()

    def test_on_start_is_forwarded(self):
        nxt = SimpleSpanProcessor(InMemorySpanExporter())
        proc = PIIRedactingSpanProcessor(redactor=SlowRedactor(), next_processor=nxt)
        with mock.patch.object(nxt, "on_start") as on_start:
            _end_span(_provider(proc))
            on_start.assert_called_once()
        proc.shutdown()

    def test_sync_mode_without_next_processor(self):
        exp = InMemorySpanExporter()
        proc = PIIRedactingSpanProcessor(redactor=SlowRedactor())
        tp = TracerProvider()
        tp.add_span_processor(proc)
        tp.add_span_processor(SimpleSpanProcessor(exp))
        _end_span(tp)
        _assert_no_raw(self, exp.get_finished_spans())
        self.assertEqual(proc.stats()["spans_processed"], 1)


def _stub_redactor(**config):
    """Redactor with a fake model (finds `Jane Doe`) and the real validators."""
    r = Redactor.__new__(Redactor)
    r.validators = Validators(enabled=Validators.ALL)

    def model_spans(text, return_scores=False):
        out = []
        i = text.find("Jane Doe")
        if i >= 0:
            out.append((i, i + 8, "NAME", 0.9) if return_scores else (i, i + 8, "NAME"))
        return out
    r._model_spans = model_spans
    r._configure(**config)
    return r


class CustomizationTest(unittest.TestCase):
    def test_redact_fields_and_keep_fields(self):
        r = _stub_redactor(keep_fields=["gen_ai.*", "agnost.session_id"], redact_fields={"*.internal_ref": "ID_NUMBER"})
        self.assertEqual(r.redact("call me", field="gen_ai.prompt")[0], "call me")
        self.assertEqual(r.redact("abc-123", field="agnost.session_id")[0], "abc-123")
        self.assertEqual(r.redact("R-77", field="order.internal_ref")[0], "[ID_1]")
        # a kept field still redacts hard evidence (validator match)
        self.assertNotIn(SECRET, r.redact(SECRET, field="gen_ai.prompt")[0])

    def test_redact_fields_beats_keep_fields_and_builtin_rules(self):
        r = _stub_redactor(keep_fields=["tool_call_id"], redact_fields={"tool_call_id": "SECRET"})
        self.assertEqual(r.redact("call_8f2k1x", field="tool_call_id")[0], "[SECRET_1]")

    def test_globs_match_parent_dot_key_in_nested_json(self):
        r = _stub_redactor(redact_fields={"custom.*": "ID_NUMBER"})
        out = r.redact_value({"custom": {"ref": "R-77"}, "other": {"ref": "R-77"}})
        self.assertEqual(out["custom"]["ref"], "[ID_1]")
        self.assertEqual(out["other"]["ref"], "R-77")

    def test_deny_and_allow_terms(self):
        r = _stub_redactor(deny_terms={"Project Falcon": "SECRET"}, allow_terms=["jane doe"])
        masked, spans = r.redact("Jane Doe is on project falcon; Project Falconry is fine.")
        self.assertEqual(masked, "Jane Doe is on [SECRET_1]; Project Falconry is fine.")
        scored = r._detect_scored("on Project Falcon")
        self.assertEqual(scored[0][4], "deny_term")

    def test_deny_terms_apply_inside_kept_values(self):
        r = _stub_redactor(deny_terms={"Falcon": "SECRET"})
        self.assertEqual(r.redact("Falcon-run", field="run_id")[0], "[SECRET_1]-run")

    def test_pseudonymizer_passes_customization_to_base(self):
        with tempfile.TemporaryDirectory() as d:
            base = _stub_redactor(allow_terms=["Jane Doe"])
            p = PseudonymizingRedactor(generate_vault_key(), Path(d) / "v.jsonl", base_redactor=base)
            text, spans = p.redact("Hi Jane Doe")
            self.assertEqual(text, "Hi Jane Doe")
            self.assertEqual(spans, [])


class ChecksumTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import agnost_pii
        cls.agnost_pii = agnost_pii
        cls.tmp = tempfile.mkdtemp()
        cls.model_dir = Path(cls.tmp) / "model"
        from agnost_pii.__main__ import main
        with mock.patch("sys.stdout"):
            main(["download", str(cls.model_dir)])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_cli_download_layout_and_offline_load(self):
        for f in ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "thresholds.json"]:
            self.assertTrue((self.model_dir / f).exists(), f)
        with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
            r = Redactor(model_dir=str(self.model_dir))
        self.assertEqual(r.redact("Email john.smith@example.com now.")[0], "Email [EMAIL_1] now.")

    def test_tampered_file_is_rejected(self):
        bad = Path(self.tmp) / "tampered"
        bad.mkdir(exist_ok=True)
        for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "thresholds.json"]:
            shutil.copy(self.model_dir / f, bad / f)
        thresholds = json.loads((bad / "thresholds.json").read_text())
        thresholds["NAME"] = 0.99
        (bad / "thresholds.json").write_text(json.dumps(thresholds))
        with mock.patch.dict(os.environ, {"AGNOST_PII_SKIP_VERIFY": ""}):
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                self.agnost_pii._resolve_model_dir(str(bad))
        with mock.patch.dict(os.environ, {"AGNOST_PII_SKIP_VERIFY": "1"}):
            self.assertEqual(self.agnost_pii._resolve_model_dir(str(bad)), str(bad))


class VaultTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = Path(self.tmp) / "vault.jsonl"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_new_vault_file_is_owner_only(self):
        key = generate_vault_key()
        Vault(key, self.path).store("tok", "value", "NAME", "s1")
        Vault(key, self.path).store("tok2", "value2", "NAME", "s2")
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)
        self.assertEqual(Vault(key, self.path).delete_by_session("s1"), 1)
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)

    def test_rotate_key_roundtrip(self):
        old, new = generate_vault_key(), generate_vault_key()
        base = _stub_redactor()
        p = PseudonymizingRedactor(old, self.path, base_redactor=base)
        _, spans = p.redact("Hi Jane Doe", session_id="s1")
        token = spans[0]["token"]
        self.assertEqual(rotate_key(self.path, old, new), 1)
        self.assertEqual(PseudonymizingRedactor.reveal(token, new, self.path)["value"], "Jane Doe")
        with self.assertRaises(ValueError):
            PseudonymizingRedactor.reveal(token, old, self.path)
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)
        self.assertEqual(PseudonymizingRedactor.delete_subject("s1", new, self.path), 1)

    def test_custom_backend(self):
        class DictVault:
            def __init__(self):
                self.rows, self.lock = {}, threading.Lock()

            def store(self, token, value, cat, session_id):
                self.rows[token] = {"value": value, "cat": cat, "session_id": session_id}

            def get(self, token):
                return self.rows.get(token)

            def delete_by_session(self, session_id):
                gone = [t for t, r in self.rows.items() if r["session_id"] == session_id]
                for t in gone:
                    del self.rows[t]
                return len(gone)

        backend = DictVault()
        p = PseudonymizingRedactor(generate_vault_key(), base_redactor=_stub_redactor(), vault=backend)
        _, spans = p.redact("Hi Jane Doe", session_id="s1")
        self.assertEqual(p.reveal_token(spans[0]["token"])["value"], "Jane Doe")
        self.assertEqual(p.forget("s1"), 1)
        with self.assertRaises(KeyError):
            p.reveal_token(spans[0]["token"])
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
