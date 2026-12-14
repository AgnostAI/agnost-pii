"""Model-free test doubles for tests/redteam (fast, deterministic span
detection for structural/robustness tests)."""


class FakeValidators:
    def detect(self, text):
        return []


class FakeRedactor:
    """Exact-substring "detector": flags every occurrence of any string in
    `secrets` (a dict value -> cat). With no `secrets` given, finds nothing
    -- useful when a test only cares that the PIPELINE doesn't crash/drop
    data, not that any particular span gets found."""

    def __init__(self, secrets=None):
        self.secrets = secrets or {}
        self.validators = FakeValidators()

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
        `redactor._detect_on_original(text)`. This fake mirrors the real `Redactor`'s contract --
        (model_spans, validator_spans) in TEXT's own coordinates -- without
        actually doing any normalization (this fake's whole point is to
        skip real detection logic; the normalization pre-pass itself is
        tested directly against the real `Redactor` elsewhere, see
        `tests/redteam/test_near_miss_adversarial.py`)."""
        return self._model_spans(text), self.validators.detect(text)

    def _merge(self, text, model_spans, validator_spans):
        from agnost_pii import Redactor
        return Redactor._merge(None, text, model_spans, validator_spans)

    def _apply_spans(self, text, spans, placeholder_fmt, counters, seen):
        from agnost_pii import Redactor
        return Redactor._apply_spans(None, text, spans, placeholder_fmt, counters, seen)

    def redact(self, text):
        spans = self._merge(text, self._model_spans(text), self.validators.detect(text))
        return self._apply_spans(text, spans, "[{cat}_{n}]", {}, {}), spans


class BoomRedactor(FakeRedactor):
    """Raises an arbitrary exception when a trigger substring is seen in any
    text handed to it -- simulates "something inside the real Redactor blew
    up on this particular input" (a bad encoding, a pathological regex
    backtrack, a real model inference failure, deeply nested JSON blowing
    Python's recursion limit, ...) WITHOUT needing to actually construct one
    of those inputs for every test that wants to ask "what happens to the
    surrounding pipeline when redaction itself fails for one value?"."""

    def __init__(self, trigger="BOOM", exc_type=ValueError, secrets=None):
        super().__init__(secrets)
        self.trigger = trigger
        self.exc_type = exc_type

    def _model_spans(self, text):
        if self.trigger in text:
            raise self.exc_type(f"simulated failure (trigger={self.trigger!r} found in text)")
        return super()._model_spans(text)

    def redact(self, text):
        if self.trigger in text:
            raise self.exc_type(f"simulated failure (trigger={self.trigger!r} found in text)")
        return super().redact(text)


def make_deeply_nested(n, leaf=None):
    """Builds a dict nested `n` levels deep, e.g. {"child": {"child": ... {"email": "deep@example.com"}}}.
    Exercises the recursion depth caps in every recursive JSON walker."""
    obj = leaf if leaf is not None else {"email": "deep@example.com"}
    for i in range(n):
        obj = {"child": obj, "name": f"Person{i}"}
    return obj


def deep_json_string(n):
    """JSON text nested `n` levels deep, built without json.dumps (which
    itself overflows on very deep input in some Python versions)."""
    return '{"child": ' * n + '{"email": "deep@example.com"}' + "}" * n
