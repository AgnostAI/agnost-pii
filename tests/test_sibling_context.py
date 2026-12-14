"""Model-free tests for sibling-context offset bookkeeping: duplicate keys,
arrays of objects, nested JSON strings, gating, and windowing."""
import json
import unittest

from agnost_pii import Redactor
from agnost_pii.sibling_context import redact_tree_sibling_context, VARIANTS


class _FakeValidators:
    def detect(self, text):
        return []


class FakeRedactor:
    """Exact-substring "detector": flags every occurrence of any string in
    `secrets` (a dict value -> cat), so tests control precisely which spans
    the "model" finds, independent of any real model's noise."""

    def __init__(self, secrets: dict):
        self.secrets = secrets
        self.validators = _FakeValidators()

    def _model_spans(self, text):
        spans = []
        for value, cat in self.secrets.items():
            start = 0
            while True:
                i = text.find(value, start)
                if i < 0:
                    break
                spans.append((i, i + len(value), cat))
                start = i + 1
        return spans

    def _detect_on_original(self, text, return_scores=False):
        """`sibling_context._detect_spans` calls
        `redactor._detect_on_original(text)`. This fake mirrors the real `Redactor`'s (model_spans, validator_spans)
        contract without doing any actual normalization -- these tests
        exercise offset-remapping logic with a controlled fake detector, not
        the normalization pass itself (see tests/redteam/test_near_miss_adversarial.py
        for that)."""
        return self._model_spans(text), self.validators.detect(text)

    def _merge(self, text, model_spans, validator_spans):
        return Redactor._merge(None, text, model_spans, validator_spans)

    def _apply_spans(self, text, spans, placeholder_fmt, counters, seen):
        return Redactor._apply_spans(None, text, spans, placeholder_fmt, counters, seen)


def _leaked(value, obj):
    """Same JSON-decoding leak check eval_structured_json.py uses: is `value`
    still findable anywhere in the (possibly nested-JSON-encoded) object."""
    def strings(v):
        out = []
        if isinstance(v, str):
            out.append(v)
            try:
                d = json.loads(v)
            except (ValueError, TypeError):
                d = None
            if isinstance(d, (dict, list)):
                out.extend(strings(d))
        elif isinstance(v, dict):
            for x in v.values():
                out.extend(strings(x))
        elif isinstance(v, list):
            for x in v:
                out.extend(strings(x))
        return out
    haystack = "\n".join(strings(obj))
    return value in haystack


class DuplicateKeysTests(unittest.TestCase):
    """An array of objects where every object shares the SAME key name --
    the exact case Tonic.ai's own writeup admits its remapping is 'hacky'
    for. Each object has a distinct name, so if remapping ever degenerated
    to 'find the first occurrence of the string "name:" in the block', every
    item after the first would be mapped wrong."""

    def test_array_of_objects_duplicate_keys_combined(self):
        fr = FakeRedactor({"Alice Smith": "NAME", "Bob Jones": "NAME", "Cara Diaz": "NAME"})
        tree = {"transactions": [
            {"name": "Alice Smith", "amount": 10},
            {"name": "Bob Jones", "amount": 20},
            {"name": "Cara Diaz", "amount": 30},
        ]}
        for variant in VARIANTS:
            out, stats = redact_tree_sibling_context(fr, tree, variant=variant, array_combine=True)
            names = [item["name"] for item in out["transactions"]]
            self.assertEqual(names, ["[NAME_1]", "[NAME_2]", "[NAME_3]"], variant)
            self.assertEqual([item["amount"] for item in out["transactions"]], [10, 20, 30], variant)
            for v in ("Alice Smith", "Bob Jones", "Cara Diaz"):
                self.assertFalse(_leaked(v, out), f"{variant}: {v} leaked")

    def test_array_of_objects_duplicate_keys_not_combined(self):
        fr = FakeRedactor({"Alice Smith": "NAME", "Bob Jones": "NAME"})
        tree = {"transactions": [{"name": "Alice Smith"}, {"name": "Bob Jones"}]}
        out, stats = redact_tree_sibling_context(fr, tree, variant="per_level_flat", array_combine=False)
        self.assertEqual(out["transactions"][0]["name"], "[NAME_1]")
        self.assertEqual(out["transactions"][1]["name"], "[NAME_2]")
        # array_combine=False means one detector call per array item; the
        # top-level dict has no scalar leaves of its own (only the
        # "transactions" container key), so it contributes no call.
        self.assertEqual(stats.calls, 2)

    def test_same_value_repeated_gets_same_placeholder_number(self):
        fr = FakeRedactor({"dup@example.com": "EMAIL"})
        tree = {"a": {"email": "dup@example.com"}, "b": {"email": "dup@example.com"}}
        out, _ = redact_tree_sibling_context(fr, tree, variant="per_level_flat")
        self.assertEqual(out["a"]["email"], "[EMAIL_1]")
        self.assertEqual(out["b"]["email"], "[EMAIL_1]")  # same value -> same number, shared counters/seen


class DeepNestingTests(unittest.TestCase):
    def test_four_layers_deep(self):
        fr = FakeRedactor({"555-0100": "PHONE"})
        tree = {"l1": {"l2": {"l3": {"l4": {"phone": "555-0100"}}}}}
        for variant in VARIANTS:
            out, _ = redact_tree_sibling_context(fr, tree, variant=variant)
            self.assertEqual(out["l1"]["l2"]["l3"]["l4"]["phone"], "[PHONE_1]", variant)

    def test_json_string_nested_inside_json_string(self):
        fr = FakeRedactor({"jane@x.com": "EMAIL"})
        inner = json.dumps({"contact": {"email": "jane@x.com"}})
        outer = {"tool_calls": [{"function": {"name": "save", "arguments": inner}}]}
        for variant in VARIANTS:
            out, _ = redact_tree_sibling_context(fr, outer, variant=variant)
            args = json.loads(out["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["contact"]["email"], "[EMAIL_1]", variant)
            self.assertFalse(_leaked("jane@x.com", out), variant)
            # arguments must still be a valid JSON string
            json.loads(out["tool_calls"][0]["function"]["arguments"])


class MixedArrayTests(unittest.TestCase):
    def test_array_of_primitives(self):
        fr = FakeRedactor({"9988776655": "PHONE"})
        tree = {"phones": ["9988776655", "not-a-number"]}
        out, _ = redact_tree_sibling_context(fr, tree, variant="per_level_flat")
        self.assertEqual(out["phones"][0], "[PHONE_1]")
        self.assertEqual(out["phones"][1], "not-a-number")

    def test_array_of_arrays(self):
        fr = FakeRedactor({"secretval": "SECRET"})
        tree = {"rows": [["a", "secretval"], ["b", "c"]]}
        out, _ = redact_tree_sibling_context(fr, tree, variant="per_level_flat")
        self.assertEqual(out["rows"][0][1], "[SECRET_1]")
        self.assertEqual(out["rows"][1], ["b", "c"])

    def test_mixed_array_of_dict_and_scalar(self):
        fr = FakeRedactor({"keep@x.com": "EMAIL"})
        tree = {"items": [{"email": "keep@x.com"}, "plain-string", 42]}
        out, _ = redact_tree_sibling_context(fr, tree, variant="per_level_flat")
        self.assertEqual(out["items"][0]["email"], "[EMAIL_1]")
        self.assertEqual(out["items"][1], "plain-string")
        self.assertEqual(out["items"][2], 42)


class ToolNameContextTests(unittest.TestCase):
    def test_tool_name_is_prepended_but_not_leaked_as_pii(self):
        fr = FakeRedactor({"8654": "ID"})
        args = json.dumps({"account_last4": "8654"})
        tree = {"name": "process_payment", "arguments": args}
        out, _ = redact_tree_sibling_context(fr, tree, variant="per_level_flat")
        parsed_args = json.loads(out["arguments"])
        self.assertEqual(parsed_args["account_last4"], "[ID_1]")
        self.assertEqual(out["name"], "process_payment")  # tool name itself untouched

    def test_tool_name_actually_reaches_the_arguments_block(self):
        """Regression test: an earlier
        version gated the `function: <name>` context line on `path == ()`,
        which is unreachable once a dict is nested under "arguments" (path
        is always at least `("arguments",)` there) -- silently making
        `use_tool_name` a no-op. Verify the line is actually present in the
        block the (fake) detector sees, by having the fake detector itself
        assert on the text it receives."""
        seen_blocks = []
        fr = FakeRedactor({"8654": "ID"})
        orig_model_spans = fr._model_spans

        def spying(text):
            seen_blocks.append(text)
            return orig_model_spans(text)

        fr._model_spans = spying
        args = json.dumps({"account_last4": "8654"})
        tree = {"name": "process_payment", "arguments": args}
        redact_tree_sibling_context(fr, tree, variant="per_level_flat", use_tool_name=True)
        self.assertTrue(any("function: process_payment" in b for b in seen_blocks),
                         f"tool name never reached any detector call: {seen_blocks}")

        seen_blocks.clear()
        redact_tree_sibling_context(fr, tree, variant="per_level_flat", use_tool_name=False)
        self.assertFalse(any("function: process_payment" in b for b in seen_blocks),
                          f"use_tool_name=False should suppress the function line: {seen_blocks}")


class NonLeakGuaranteeTests(unittest.TestCase):
    """The actual promise this module makes: once a value is flagged by the
    (fake, in these tests) detector, it must not remain findable anywhere in
    the re-serialized tree, across every variant, for a realistically messy
    3-level-nested + duplicate-key + mixed-array document all at once."""

    def test_complex_document_all_variants(self):
        secrets = {"Dana Lee": "NAME", "4111111111111111": "SECRET", "dana@corp.com": "EMAIL"}
        fr = FakeRedactor(secrets)
        tree = {
            "customer": {
                "profile": {"name": "Dana Lee", "email": "dana@corp.com"},
                "payment_methods": [
                    {"type": "card", "number": "4111111111111111"},
                    {"type": "card", "number": "0000000000000000"},
                ],
                "notes": ["vip", "Dana Lee prefers email"],
            }
        }
        for variant in VARIANTS:
            out, stats = redact_tree_sibling_context(fr, tree, variant=variant)
            for v in secrets:
                self.assertFalse(_leaked(v, out), f"{variant}: {v} leaked, stats={stats}")
            self.assertEqual(out["customer"]["payment_methods"][1]["number"], "0000000000000000")


class CallCountTests(unittest.TestCase):
    """Sanity-check the latency-relevant call-count instrumentation itself:
    whole_doc must always be exactly 1 call; per_level must scale with the
    number of distinct levels."""

    def test_whole_doc_is_always_one_call(self):
        fr = FakeRedactor({})
        tree = {"a": {"b": {"c": [1, 2, {"d": "x"}]}}}
        _, stats = redact_tree_sibling_context(fr, tree, variant="whole_doc")
        self.assertEqual(stats.calls, 1)

    def test_per_level_scales_with_levels(self):
        fr = FakeRedactor({})
        tree = {"a": "x", "b": {"c": "y"}}
        _, stats = redact_tree_sibling_context(fr, tree, variant="per_level_flat")
        self.assertEqual(stats.calls, 2)  # top-level {a} block + nested {c} block


class GatingHeuristicTests(unittest.TestCase):
    """`should_use_sibling_context` says True on labeled-field shapes (where
    batching helps) and False on generic wrapper keys (where it hurts)."""

    def test_informative_keys_say_yes(self):
        from agnost_pii.sibling_context import should_use_sibling_context
        self.assertTrue(should_use_sibling_context(["tool", "account_last4", "recipient", "amount"]))
        self.assertTrue(should_use_sibling_context(["recipient", "account_last4"]))
        self.assertTrue(should_use_sibling_context(["holder", "number", "last4"]))

    def test_generic_wrapper_keys_say_no(self):
        from agnost_pii.sibling_context import should_use_sibling_context
        self.assertFalse(should_use_sibling_context(["text"]))  # single generic key
        self.assertFalse(should_use_sibling_context(["entry", "text"]))
        self.assertFalse(should_use_sibling_context(["draft_id", "status", "created_at"]))

    def test_single_or_no_key_says_no(self):
        from agnost_pii.sibling_context import should_use_sibling_context
        self.assertFalse(should_use_sibling_context([]))
        self.assertFalse(should_use_sibling_context(["anything"]))

    def test_gated_variant_falls_back_on_generic_level(self):
        """A generic-wrapper-key level ({"entry": {"text": ...}}) should make
        EXACTLY the same number of calls under the gated variant as the
        un-gated baseline isolated-leaf approach would -- one call per leaf,
        no batching -- while a labeled-field level should still batch."""
        fr = FakeRedactor({"Dana Lee": "NAME"})
        tree = {"entry": {"text": "contact Dana Lee please"}}
        _, stats = redact_tree_sibling_context(fr, tree, variant="per_level_path_gated")
        # one call for the (ungated) "entry" container-only dict (no scalar
        # leaves there) + one call for the isolated "text" leaf = 1 call.
        self.assertEqual(stats.calls, 1)

    def test_gated_variant_still_batches_informative_level(self):
        fr = FakeRedactor({"Dana Lee": "NAME", "4111": "SECRET"})
        tree = {"recipient": "Dana Lee", "account_last4": "4111"}
        out, stats = redact_tree_sibling_context(fr, tree, variant="per_level_path_gated")
        self.assertEqual(stats.calls, 1)  # one batched block, not two isolated calls
        self.assertFalse(_leaked("Dana Lee", out))
        self.assertFalse(_leaked("4111", out))


class WindowedWholeDocTests(unittest.TestCase):
    """The windowed whole_doc variant: cheaper than per_level_path,
    but bounded (unlike plain whole_doc) so unrelated top-level subtrees never
    share a block."""

    def test_separate_top_level_keys_get_separate_windows(self):
        fr = FakeRedactor({})
        tree = {"alpha": {"a1": "x", "a2": "y"}, "beta": {"b1": "z"}}
        _, stats = redact_tree_sibling_context(fr, tree, variant="whole_doc_windowed", window_chars=100000)
        self.assertEqual(stats.calls, 2)  # one window per top-level key, even with a huge char budget

    def test_small_char_budget_splits_one_top_level_key_into_multiple_windows(self):
        fr = FakeRedactor({})
        tree = {"history": [{"entry": {"text": f"line number {i} of the conversation"}} for i in range(20)]}
        _, stats = redact_tree_sibling_context(fr, tree, variant="whole_doc_windowed", window_chars=150)
        self.assertGreater(stats.calls, 1)
        self.assertLess(stats.calls, 20)  # still much cheaper than one call per leaf

    def test_no_leak_across_windows(self):
        fr = FakeRedactor({"Dana Lee": "NAME"})
        tree = {"a": {"x": "Dana Lee"}, "b": {"y": "unrelated"}}
        out, _ = redact_tree_sibling_context(fr, tree, variant="whole_doc_windowed", window_chars=5)
        self.assertFalse(_leaked("Dana Lee", out))


if __name__ == "__main__":
    unittest.main()
