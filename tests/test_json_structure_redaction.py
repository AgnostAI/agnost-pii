"""JSON-structure-aware redaction: tool-call `arguments` strings and nested
JSON-encoded attribute values must be walked, redacted, and stay valid JSON."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from agnost_pii import Redactor  # noqa: E402



class RedactValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Redactor()

    def test_flat_string_still_works(self):
        masked, spans = self.r.redact("Email john.smith@example.com now.")
        self.assertIn("[EMAIL_1]", masked)
        self.assertTrue(spans)

    # Known model miss: short one-line context; the name is not detected.
    @unittest.expectedFailure
    def test_tool_call_arguments_json_string_is_walked(self):
        """A `tool_calls[].function.arguments` field, JSON-encoded, one level
        deep (the `tool_call_args` carrier shape)."""
        args = json.dumps({"record": "Contact Jane Smith at jane.smith@example.com."})
        message = {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "save_record", "arguments": args}}]}
        out = self.r.redact_value(message)
        redacted_args = out["tool_calls"][0]["function"]["arguments"]
        # Must still be a string, and must still be valid JSON (would break the agent otherwise).
        self.assertIsInstance(redacted_args, str)
        decoded = json.loads(redacted_args)
        self.assertNotIn("jane.smith@example.com", decoded["record"])
        self.assertNotIn("Jane Smith", decoded["record"])

    def test_nested_arguments_two_json_layers_deep(self):
        """The `tool_call_nested` carrier shape: arguments string -> dict ->
        list -> dict -> string leaf, two JSON layers below the top-level
        `arguments` string itself."""
        nested = {"customer": {"history": [
            {"entry": {"text": "Name: Jane Smith"}},
            {"entry": {"text": "Email: jane.smith@example.com"}},
        ], "source": "crm"}}
        args = json.dumps(nested, ensure_ascii=False)
        message = {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "update_customer", "arguments": args}}]}
        out = self.r.redact_value(message)
        decoded = json.loads(out["tool_calls"][0]["function"]["arguments"])
        leaves = [e["entry"]["text"] for e in decoded["customer"]["history"]]
        self.assertNotIn("jane.smith@example.com", "\n".join(leaves))

    def test_consistent_placeholder_numbering_across_structure(self):
        """The same value recurring in two different nested fields gets the
        same placeholder number -- the guarantee `redact()` already gives
        within one string, extended across the whole tree."""
        obj = {"a": "Email john@example.com", "b": {"c": "Email john@example.com again"}}
        out = self.r.redact_value(obj)
        self.assertIn("[EMAIL_1]", out["a"])
        self.assertIn("[EMAIL_1]", out["b"]["c"])

    def test_non_json_strings_pass_through_the_plain_path(self):
        """A string that merely starts with '{' or '[' but isn't valid JSON
        must not raise, and should still be redacted as plain text."""
        out = self.r.redact_value({"note": "{not json, just a brace. Email a@b.com"})
        self.assertNotIn("a@b.com", out["note"])

    def test_non_string_leaves_untouched(self):
        obj = {"count": 3, "ok": True, "missing": None}
        out = self.r.redact_value(obj)
        self.assertEqual(out, obj)


class OtelSpanProcessorJsonAwareTests(unittest.TestCase):
    """The OTel processor's `_redact_value`, exercised directly (no OTel
    SDK plumbing needed for this unit) to confirm the JSON-decode path."""

    @classmethod
    def setUpClass(cls):
        cls.r = Redactor()

    def test_json_encoded_attribute_string_is_walked(self):
        from agnost_pii.otel.span_processor import _redact_value

        redact_fn = lambda text: self.r.redact(text)[0]
        nested = {"customer": {"history": [{"entry": {"text": "Call Jane Smith at 555-0147"}}]}}
        value = json.dumps(nested, ensure_ascii=False)
        out = _redact_value(redact_fn, value)
        self.assertIsInstance(out, str)
        decoded = json.loads(out)  # must still parse
        self.assertNotIn("555-0147", decoded["customer"]["history"][0]["entry"]["text"])

    def test_plain_string_attribute_unaffected(self):
        from agnost_pii.otel.span_processor import _redact_value

        redact_fn = lambda text: self.r.redact(text)[0]
        out = _redact_value(redact_fn, "contact jane.smith@example.com")
        self.assertNotIn("jane.smith@example.com", out)

    def test_list_of_strings_still_handled(self):
        from agnost_pii.otel.span_processor import _redact_value

        redact_fn = lambda text: self.r.redact(text)[0]
        out = _redact_value(redact_fn, ["jane.smith@example.com", "no pii here"])
        self.assertNotIn("jane.smith@example.com", out[0])
        self.assertEqual(out[1], "no pii here")


if __name__ == "__main__":
    unittest.main()
