"""Cross-span context for PII split across sibling spans (opt-in).

Agent traces often split one utterance across several spans of the same
trace, e.g. a caller reading a phone number over two voice turns:
    span1 = "My phone number is five five five, one two three"
    span2 = "four, five six seven eight"
Neither span alone contains a detectable number. This module keeps a small
per-trace buffer of the end of each span's text and feeds it to the model as
extra context (never re-emitted) when redacting the next span in the trace.

Scope: this catches the trailing part of a split value (span2), not the
leading part (span1 has already been exported). For full coverage, use
`BufferedPIIRedactingSpanProcessor`, which holds spans until the trace ends.

One `CrossSpanContextBuffer` is shared by one processor for the life of the
process; `max_traces` bounds memory.
"""
from __future__ import annotations

import time
from collections import OrderedDict


class CrossSpanContextBuffer:
    def __init__(self, max_chars=200, max_traces=2000):
        self.max_chars = max_chars
        self.max_traces = max_traces
        self._tail = OrderedDict()  # trace_id -> last `max_chars` raw chars seen

    def get_prefix(self, trace_id):
        return self._tail.get(trace_id, "")

    def update(self, trace_id, raw_text):
        if not raw_text:
            return
        prev = self._tail.pop(trace_id, "")
        combined = (prev + "\n" + raw_text) if prev else raw_text
        self._tail[trace_id] = combined[-self.max_chars:]
        while len(self._tail) > self.max_traces:
            self._tail.popitem(last=False)  # evict oldest trace


def redact_with_cross_span_context(redactor, trace_id, text, buffer: CrossSpanContextBuffer,
                                    placeholder_fmt="[{cat}_{n}]"):
    """Redact `text` using earlier spans of the same trace as extra model
    context, then add `text`'s tail to the buffer. Returns only the redacted
    `text`; the context prefix is never returned or stored in attributes."""
    prefix = buffer.get_prefix(trace_id)
    if not prefix or not text:
        masked, _ = redactor.redact(text, placeholder_fmt=placeholder_fmt)
        buffer.update(trace_id, text)
        return masked

    combined = prefix + "\n" + text
    offset = len(prefix) + 1  # where `text` starts inside `combined`
    model_spans = redactor._model_spans(combined)
    validator_spans = redactor.validators.detect(combined)
    spans = redactor._merge(combined, model_spans, validator_spans)
    # Clip to the CURRENT span's region only, shift to text-local coordinates.
    local_spans = []
    for s, e, cat in spans:
        ls, le = max(s, offset) - offset, min(e, len(combined)) - offset
        if ls < le:
            local_spans.append((ls, le, cat))
    masked = redactor._apply_spans(text, local_spans, placeholder_fmt, {}, {})
    buffer.update(trace_id, text)
    return masked
