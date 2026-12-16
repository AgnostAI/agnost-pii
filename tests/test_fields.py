"""Field-name rules: system IDs/metrics kept, person fields fully redacted."""
import json
import unittest

from agnost_pii.fields import KEEP, field_rule


class FieldRuleTest(unittest.TestCase):
    def test_rule_table(self):
        cases = [
            ("gen_ai.tool.call.id", "call_8f2k1x", KEEP), ("toolCallId", "toolu_01ABC", KEEP),
            ("response_id", "resp_123", KEEP), ("id", "msg_abc", KEEP), ("itemId", "8538875209", KEEP),
            ("langfuse.trace_id", "abc123", KEEP), ("tokens.input", "1532", KEEP),
            ("ai.response.msToFirstChunk", "843.2", KEEP), ("model_id", "gpt-4o", KEEP),
            ("agnost.user_id", "a7f3e2", "ID_NUMBER"), ("email", "jane@acme.com", "EMAIL"),
            ("customer_email", "x@y.z", "EMAIL"), ("phone_number", "+1 415 555 0100", "PHONE"),
            ("first_name", "Jane", "NAME"), ("customerName", "Jane Doe", "NAME"),
            ("ip_address", "10.0.0.1", "ONLINE_ID"), ("username", "jdoe", "ONLINE_ID"),
            # ambiguous or risky: left to the model
            ("session_id", "abc", None), ("code", "4821", None), ("input", "4155550199", None),
            ("name", "Jane Doe", None), ("address", "1 Main St", None), ("api_key", "sk-xxx", None),
            ("password", "hunter2", None), ("user_id", "anonymous", None),
            ("trace_id", "has spaces in it", None), ("content", "hello", None),
        ]
        for field, value, expected in cases:
            with self.subTest(field=field):
                self.assertEqual(field_rule(field, value), expected)

    def test_real_trace_id_fields(self):
        for field, value in [("trackId", "Zg92pJkCsDua3xqyFFJ7y"), ("mediaId", "BUHd3g-Hj13k"), ("items.id", "x7Zqz"),
                             ("turnId", "902ca7b7-72f5-4841-9bbe-50ebbc0ed04e"), ("sub_tenant_ids", "6a998c6b7a02"),
                             ("session.id", "dc9fd5d4-d658-46ce-a8ae-4b50b78e4b82"),
                             ("ai.response.msToFirstChunk", "1733.8531280001625")]:
            with self.subTest(field=field):
                self.assertEqual(field_rule(field, value), KEEP)
        for field, value in [("lead_id", "L123"), ("contactId", "c1"), ("owner_id", "o1"),
                             ("langfuse.trace.metadata.identity", "JA4KoD")]:
            with self.subTest(field=field):
                self.assertEqual(field_rule(field, value), "ID_NUMBER")
        self.assertIsNone(field_rule("session_id", "abcdef123"))

    def test_hard_evidence_beats_field_name(self):
        self.assertIsNone(field_rule("transaction_id", "4111111111111111"))
        self.assertIsNone(field_rule("id", "jane@acme.com"))

    def test_parent_key_makes_bare_id_personal(self):
        self.assertEqual(field_rule("id", "u_42", parent="user"), "ID_NUMBER")
        self.assertEqual(field_rule("id", "msg_1", parent="message"), KEEP)

class BirthDateTest(unittest.TestCase):
    def test_split_birth_date_is_dob(self):
        for field in ["birth_date", "birthDate", "date_of_birth", "dateOfBirth", "customer.birth_date"]:
            with self.subTest(field=field):
                self.assertEqual(field_rule(field, "1990-04-12"), "DOB")

    def test_birth_without_date_is_not_dob(self):
        for field in ["birth_place", "birth_city", "birth_country", "birth_year", "birth_name",
                      "birth_weight", "birth_order"]:
            with self.subTest(field=field):
                self.assertIsNone(field_rule(field, "7"))

    def test_date_without_birth_is_not_dob(self):
        self.assertIsNone(field_rule("created_date", "2024-01-02"))
        self.assertIsNone(field_rule("date", "2024-01-02"))


class FieldRulesInPipelinesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from agnost_pii import Redactor
        cls.r = Redactor()

    def test_redact_value_uses_field_names(self):
        msg = {"id": "msg_01HX9", "user": {"id": "u_8812"}, "user_email": "jane@acme.com",
               "tool_calls": [{"id": "call_8f2k1x", "function": {"name": "lookup", "arguments": json.dumps(
                   {"customer_name": "Jane Doe", "order_id": "W3916020"})}}],
               "usage": {"tokens": {"input": "1532"}}}
        out = self.r.redact_value(msg)
        self.assertEqual(out["id"], "msg_01HX9")
        self.assertEqual(out["tool_calls"][0]["id"], "call_8f2k1x")
        self.assertEqual(out["usage"]["tokens"]["input"], "1532")
        self.assertNotIn("u_8812", json.dumps(out))
        self.assertNotIn("jane@acme.com", json.dumps(out))
        args = json.loads(out["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["order_id"], "W3916020")
        self.assertNotIn("Jane Doe", args["customer_name"])

    def test_numeric_json_values(self):
        out = self.r.redact_value({"phone": 4155550100, "card_number": 4111111111111111,
                                   "timestamp": 1765843200000000000, "count": 42,
                                   "order_id": 4111111111111111, "order_ref": 1234567890123456})
        self.assertEqual(out["phone"], "[PHONE_1]")
        self.assertNotEqual(out["card_number"], 4111111111111111)
        self.assertNotEqual(out["order_id"], 4111111111111111)  # valid card: never kept
        self.assertEqual(out["timestamp"], 1765843200000000000)
        self.assertEqual(out["count"], 42)
        self.assertEqual(out["order_ref"], 1234567890123456)

    def test_otel_processor_uses_attribute_names(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from agnost_pii.otel import PIIRedactingSpanProcessor
        exp = InMemorySpanExporter()
        tp = TracerProvider()
        tp.add_span_processor(PIIRedactingSpanProcessor(redactor=self.r))
        tp.add_span_processor(SimpleSpanProcessor(exp))
        with tp.get_tracer("t").start_as_current_span("tool") as span:
            span.set_attribute("gen_ai.tool.call.id", "call_8f2k1x")
            span.set_attribute("ai.response.msToFinish", "1843")
            span.set_attribute("agnost.user_id", "a7f3e2c1")
            span.set_attribute("agnost.input", json.dumps({"id": "toolu_01ABC", "email": "jane@acme.com"}))
        attrs = dict(exp.get_finished_spans()[0].attributes)
        self.assertEqual(attrs["gen_ai.tool.call.id"], "call_8f2k1x")
        self.assertEqual(attrs["ai.response.msToFinish"], "1843")
        self.assertNotIn("a7f3e2c1", attrs["agnost.user_id"])
        inner = json.loads(attrs["agnost.input"])
        self.assertEqual(inner["id"], "toolu_01ABC")
        self.assertNotIn("jane@acme.com", inner["email"])


if __name__ == "__main__":
    unittest.main()


class RepetitionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from agnost_pii import Redactor
        cls.r = Redactor()

    def test_repeated_sentences_stay_redacted(self):
        text = " ".join(["Customer Jane Doe (jane.doe@acme.com) asked about order W3916020."] * 100)
        masked, _ = self.r.redact(text)
        self.assertNotIn("Jane Doe", masked)
        self.assertNotIn("jane.doe@acme.com", masked)

    def test_single_word_names_are_not_propagated(self):
        from agnost_pii import _propagate
        text = "Pill: Pill and Pill"
        self.assertEqual(_propagate(text, [(0, 4, "NAME")]), [(0, 4, "NAME")])
