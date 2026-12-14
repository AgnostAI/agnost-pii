"""Malformed and pathological JSON (deep nesting, huge arrays, invalid JSON
strings, odd types) through every redaction path. Deterministic and
model-free; must never crash or return unredacted content."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from agnost_pii.sibling_context import redact_tree_sibling_context
from agnost_pii import Redactor
from tests.redteam.fakes import FakeRedactor, FakeValidators, make_deeply_nested


class TestMalformedJSONDoesNotCrashOrSilentlyPassThroughUnchecked(unittest.TestCase):
    def setUp(self):
        self.fr = FakeRedactor(secrets={"john@example.com": "EMAIL", "078-05-1120": "ID_NUMBER"})

    def test_null_byte_in_value_does_not_crash(self):
        obj = {"tool": "x", "note": "hello\x00world john@example.com", "recipient": "Jane"}
        out, _ = redact_tree_sibling_context(self.fr, obj, variant="per_level_path_gated")
        self.assertNotIn("john@example.com", out["note"])

    def test_malformed_unparseable_json_string_falls_back_to_plain_text_redaction(self):
        """A string that LOOKS like it might be JSON (starts with `{`) but
        doesn't parse must not be silently skipped -- it should fall back to
        being redacted as plain text, same as any other string."""
        malformed = '{"unterminated": "john@example.com, true story'
        obj = {"tool": "x", "payload": malformed, "recipient": "Jane"}
        out, _ = redact_tree_sibling_context(self.fr, obj, variant="per_level_path_gated")
        self.assertNotIn("john@example.com", out["payload"],
                          "malformed-JSON-shaped string must still be redacted as plain text, "
                          "not silently skipped because json.loads() failed")

    def test_doubly_json_encoded_string_roundtrips_correctly(self):
        inner = {"email": "john@example.com", "note": "fine"}
        middle = {"arguments": json.dumps(inner)}
        outer = {"name": "lookup_user", "arguments": json.dumps(middle)}
        out, _ = redact_tree_sibling_context(self.fr, outer, variant="per_level_path_gated")
        # must still be a valid (re-encodable) JSON string at every level
        parsed_middle = json.loads(out["arguments"])
        parsed_inner = json.loads(parsed_middle["arguments"])
        self.assertNotIn("john@example.com", parsed_inner["email"])
        self.assertEqual(parsed_inner["note"], "fine")

    def test_deep_nesting_just_under_the_new_depth_cap_succeeds_structurally(self):
        """Below `_MAX_TREE_DEPTH` (60): full structural redaction, not the
        opaque-blob fallback."""
        obj = make_deeply_nested(40, leaf={"email": "john@example.com"})
        out, _ = redact_tree_sibling_context(self.fr, obj, variant="per_level_path_gated")
        node = out
        for _ in range(40):
            self.assertIsInstance(node, dict, "below the depth cap, structure must be preserved")
            node = node["child"]
        self.assertNotIn("john@example.com", node["email"])

    def test_deep_nesting_past_the_new_depth_cap_still_redacts_via_blob_fallback(self):
        """Past `_MAX_TREE_DEPTH`, the fix's documented fallback kicks in:
        the remaining subtree is redacted as one opaque flat-text blob
        instead of continuing to recurse. Confirms this directly -- the
        output shape changes (a string where there used to be a dict), but
        the real PII inside it is still found and redacted, never silently
        passed through raw and never a crash. (Much deeper inputs are covered
        in test_crash_and_dataloss.py.)"""
        obj = make_deeply_nested(300, leaf={"email": "john@example.com"})
        out, _ = redact_tree_sibling_context(self.fr, obj, variant="per_level_path_gated")
        node = out
        depth = 0
        while isinstance(node, dict) and "child" in node:
            node = node["child"]
            depth += 1
        # We must have stopped being a navigable dict well before reaching
        # all 300 levels (the blob fallback replaced the remaining subtree
        # with a string at some point at/after the cap).
        self.assertLess(depth, 300)
        self.assertIsInstance(node, str)
        self.assertNotIn("john@example.com", node,
                          "the real PII must still be found/redacted inside the opaque blob text")

    def test_weird_scalar_leaf_types_do_not_crash(self):
        obj = {
            "tool": "x",
            "huge_int": 10 ** 300,
            "note": "john@example.com",
            "flag": True,
            "nothing": None,
            "empty_list": [],
            "empty_dict": {},
        }
        out, _ = redact_tree_sibling_context(self.fr, obj, variant="per_level_path_gated")
        self.assertEqual(out["huge_int"], 10 ** 300)
        self.assertIsNone(out["nothing"])
        self.assertNotIn("john@example.com", out["note"])

    def test_empty_and_whitespace_only_strings_do_not_crash(self):
        obj = {"tool": "x", "a": "", "b": "   ", "c": "\n\n\t", "note": "john@example.com"}
        out, _ = redact_tree_sibling_context(self.fr, obj, variant="per_level_path_gated")
        self.assertNotIn("john@example.com", out["note"])


class TestRedactValueMirrorsTheSameRobustness(unittest.TestCase):
    """Same malformed-input checks against `Redactor.redact_value`
    (the older, simpler per-leaf path), confirming the robustness properties
    aren't specific to the newer sibling-context module."""

    def setUp(self):
        self.r = Redactor.__new__(Redactor)
        self.r.use_int8_onnx = False
        self.r.validators = FakeValidators()
        def _fake_model_spans(text):
            i = text.find("john@example.com")
            return [(i, i + len("john@example.com"), "EMAIL")] if i >= 0 else []
        self.r._model_spans = _fake_model_spans

    def test_malformed_json_string_value_redacted_as_plain_text(self):
        obj = {"payload": '{"a": "john@example.com'}
        out = self.r.redact_value(obj)
        self.assertNotIn("john@example.com", out["payload"])

    def test_null_byte_does_not_crash(self):
        out = self.r.redact_value({"note": "x\x00y john@example.com"})
        self.assertIsInstance(out["note"], str)


if __name__ == "__main__":
    unittest.main()
