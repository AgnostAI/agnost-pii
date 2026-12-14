"""PIIRedactingSpanProcessor: an OpenTelemetry SDK `SpanProcessor` that
redacts PII from span attributes, event attributes and status messages
before your exporter sees them.

Recommended (non-blocking): wrap the processor that exports your spans.
Redaction runs on a background thread; `on_end` only enqueues.

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from agnost_pii.otel import PIIRedactingSpanProcessor

    provider = TracerProvider()
    provider.add_span_processor(
        PIIRedactingSpanProcessor(next_processor=BatchSpanProcessor(your_exporter)))

Without `next_processor`, redaction runs synchronously inside `on_end` (it
blocks the thread that ends the span), and the processor must be registered
before the exporter's processor.

Frozen span attributes cannot be mutated in place, so redacted
`BoundedAttributes`/`Event` objects are rebuilt and assigned to the span's
private `_attributes`/`_events` fields (there is no public API for this).

Modes:
  - mode="mask" (default): `[EMAIL_1]`-style placeholders.
  - mode="pseudonymize": reversible tokens; pass
    `redactor=PseudonymizingRedactor(...)`. session_id defaults to the span's
    trace_id, so one trace gets consistent tokens.
"""
import collections
import logging
import queue
import re
import threading
import time

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.sdk.trace import Event, SpanProcessor
from opentelemetry.sdk.util import BoundedList

from .. import _safe_json
from .. import Redactor
from ..audit import AuditLogger

logger = logging.getLogger(__name__)

# Attribute keys never passed through redaction even if their *values*
# happen to look like PII-ish strings -- OTel/GenAI semantic-convention keys
# that are structural, not content (never the actual prompt/response body).
_STRUCTURAL_KEY_PREFIXES = (
    "gen_ai.usage.", "gen_ai.request.model", "gen_ai.response.model",
    "gen_ai.response.finish_reasons", "service.", "telemetry.", "http.status_code",
    "net.", "rpc.", "db.system",
)

# Depth cap for the JSON walker below (attribute values that are JSON
# strings). Deeper subtrees are redacted as flat text instead of recursing,
# so a deeply nested value can never raise RecursionError.
_MAX_JSON_DEPTH = 60

# Fail-closed placeholder used ONLY when redaction itself raised an
# exception for a span (see `on_end`'s `except Exception` below) -- NOT a
# normal redaction placeholder. Deliberately generic (carries no information
# about the original value, unlike `[EMAIL_1]`-style placeholders, which at
# least confirm a category was detected) because at this point we don't know
# what, if anything, was safely processed.
_REDACTION_FAILED_PLACEHOLDER = "[REDACTION_FAILED]"


def _mask_all_attr_mapping(attrs):
    """Fail-closed fallback for when redaction raised partway through a span:
    every non-structural string (or list-of-string) attribute value is
    replaced with a fixed, fully-masked placeholder -- a blanket mask, not a
    best-effort partial redaction (we have no way to know which part of a
    half-processed value is actually safe). Structural GenAI/OTel keys are
    passed through unchanged, same scope `_redact_attr_mapping` already
    exempts (never content, so never a leak risk)."""
    if not attrs:
        return attrs
    out = {}
    for k, v in attrs.items():
        if any(k.startswith(p) for p in _STRUCTURAL_KEY_PREFIXES):
            out[k] = v
            continue
        if isinstance(v, str):
            out[k] = _REDACTION_FAILED_PLACEHOLDER
        elif isinstance(v, (list, tuple)):
            out[k] = type(v)(_REDACTION_FAILED_PLACEHOLDER if isinstance(item, str) else item for item in v)
        else:
            out[k] = v
    return out


def _call(redactor_fn, text, field, parent):
    try:
        return redactor_fn(text, field=field, parent=parent)
    except TypeError:
        return redactor_fn(text)


def _redact_value(redactor_fn, value, depth=0, field=None, parent=None):
    """Redact one span/event attribute value. OTel attributes are restricted to
    primitive types or homogeneous arrays of them (no native nested
    dict/list), so a string here is often itself a JSON-encoded object --
    this is exactly how GenAI tool-call arguments normally show up as a span
    attribute (`gen_ai.tool.call.arguments`, or any custom
    `<vendor>.tool.arguments`-style key): a JSON string, sometimes nesting a
    JSON-encoded structure several layers deep (a dict of lists of dicts).

    `redactor_fn` only knows how to redact one flat string; a naive
    `redactor_fn(value)` call on a whole JSON-encoded string treats it as one
    opaque blob and leaves the job of finding PII buried inside nested keys
    to the token classifier reading raw `{"a": {"b": [...]}}` syntax, with no
    structural help. So before calling it, try to JSON-decode the string: if
    it parses to a dict/list, recurse into that structure (reusing this same
    function) and re-serialize the redacted result back into a string in the
    attribute's place, so the attribute is still a valid JSON string
    afterwards. Values that are not JSON (the common case -- most attribute
    strings are plain text) take the previous direct path unchanged.
    """
    if isinstance(value, str):
        decoded = None
        stripped = value.strip()
        if stripped[:1] in ("{", "["):
            try:
                import json as _json
                decoded = _json.loads(value)
            except (ValueError, TypeError, RecursionError):
                decoded = None
        if isinstance(decoded, (dict, list)):
            import json as _json
            if depth > _MAX_JSON_DEPTH:
                # Too deep to safely recurse structurally (RecursionError
                # defense, see module docstring note) -- redact the whole
                # decoded structure as one opaque flat-text blob instead of
                # continuing to recurse. The attribute's value becomes this
                # redacted flat text in place of the original JSON string;
                # still never raw, never a crash.
                logger.warning(
                    "otel.span_processor: JSON nesting exceeded max safe "
                    "depth (%d) -- redacting the remaining subtree as one "
                    "opaque flat-text blob instead of continuing to recurse.",
                    _MAX_JSON_DEPTH,
                )
                return redactor_fn(value)
            redacted_obj = _redact_json_obj(redactor_fn, decoded, depth + 1, field, parent)
            return _safe_json.dumps(redacted_obj)
        return _call(redactor_fn, value, field, parent)
    if isinstance(value, (list, tuple)):
        return type(value)(_redact_value(redactor_fn, v, depth, field, parent) for v in value)
    return _redact_number(redactor_fn, value, field, parent)


def _redact_json_obj(redactor_fn, obj, depth=0, field=None, parent=None):
    """Recurse into a *parsed* JSON value (dict/list/str/number/bool/None),
    redacting every string leaf, including further nested JSON-encoded
    strings. Shares `_redact_value`'s string-handling so a JSON string nested
    inside a JSON string (rare, but valid) is still walked. `depth` is the
    same max-depth guard `_redact_value` uses (see `_MAX_JSON_DEPTH`)."""
    if depth > _MAX_JSON_DEPTH:
        import json as _json
        try:
            text = _safe_json.dumps(obj)
        except (TypeError, ValueError):
            text = str(obj)
        return redactor_fn(text)
    if isinstance(obj, dict):
        return {k: _redact_json_obj(redactor_fn, v, depth + 1, k, field) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact_json_obj(redactor_fn, v, depth + 1, field, parent) for v in obj]
    if isinstance(obj, str):
        return _redact_value(redactor_fn, obj, depth, field, parent)
    return _redact_number(redactor_fn, obj, field, parent)


def _redact_number(redactor_fn, value, field, parent):
    """Integers are scanned only when `should_scan_number` says so; a value
    that comes back unchanged keeps its numeric type."""
    from ..fields import should_scan_number
    if not should_scan_number(field, value, parent):
        return value
    text = str(value)
    out = _call(redactor_fn, text, field, parent)
    return value if out == text else out


def _redact_attr_mapping(redactor_fn, attrs):
    if not attrs:
        return attrs
    out = {}
    for k, v in attrs.items():
        if any(k.startswith(p) for p in _STRUCTURAL_KEY_PREFIXES):
            out[k] = v
            continue
        out[k] = _redact_value(redactor_fn, v, field=k)
    return out



def _join(parent, field):
    """`{"user": {"id": ...}}` -> "user.id", so field rules see the parent."""
    if field and parent and str(field).lower() in ("id", "ids", "uuid", "guid"):
        return f"{parent}.{field}"
    return field


_PLACEHOLDER_RX = re.compile(r"\[([A-Z][A-Z_]*)_\d+\]")


class _Stats:
    """Thread-safe counters behind `PIIRedactingSpanProcessor.stats()`."""

    def __init__(self):
        self._lock = threading.Lock()
        self._counts = collections.Counter()
        self._cats = collections.Counter()
        self._latency = collections.deque(maxlen=1000)

    def record_span(self, ms, cats, failed):
        with self._lock:
            self._counts["spans_processed"] += 1
            if cats:
                self._counts["spans_with_redactions"] += 1
            if failed:
                self._counts["failures"] += 1
            self._cats.update(cats)
            self._latency.append(ms)

    def add(self, key, n=1):
        with self._lock:
            self._counts[key] += n

    def snapshot(self, queue_depth):
        with self._lock:
            lat = sorted(self._latency)
            out = {k: self._counts[k] for k in ("spans_processed", "spans_with_redactions", "failures",
                                                "overflow_masked", "overflow_dropped")}
            out["redactions_by_category"] = dict(self._cats)
        out["queue_depth"] = queue_depth
        out["latency_ms"] = {
            "p50": round(lat[len(lat) // 2], 2) if lat else 0.0,
            "p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 2) if lat else 0.0,
            "max": round(lat[-1], 2) if lat else 0.0,
        }
        return out


def _mask_span(span):
    """Fail-closed: replace every non-structural string attribute, event
    attribute and status message with the marker. No model involved."""
    try:
        if span._attributes:
            span._attributes = BoundedAttributes(attributes=_mask_all_attr_mapping(dict(span._attributes)))
        if span._events:
            span._events = BoundedList.from_seq(span._events._dq.maxlen, [
                Event(name=ev.name, timestamp=ev.timestamp,
                      attributes=_mask_all_attr_mapping(dict(ev.attributes) if ev.attributes else None))
                for ev in span._events])
    except Exception:
        logger.critical("PIIRedactingSpanProcessor: mask-all fallback raised; blanking attributes/events.",
                        exc_info=True)
        span._attributes = BoundedAttributes(attributes={})
        span._events = BoundedList.from_seq(span._events._dq.maxlen if span._events else 32, [])
    _scrub_status(span, lambda _t: _REDACTION_FAILED_PLACEHOLDER)


def _scrub_status(span, redact_fn):
    """Redact the span's status description (often an exception message).
    On any failure, replace it with a marker; never leave it raw."""
    status = getattr(span, "_status", None)
    if status is None or not getattr(status, "description", None):
        return
    from opentelemetry.trace import Status
    try:
        desc = redact_fn(status.description)
    except Exception:
        desc = _REDACTION_FAILED_PLACEHOLDER
    span._status = Status(status.status_code, desc)

class PIIRedactingSpanProcessor(SpanProcessor):
    """Redacts PII from span and event attributes in `on_end`, before
    downstream processors run.

    Args:
        redactor: a `Redactor` or `PseudonymizingRedactor` to reuse
            (recommended: build one and share it). Default: `Redactor()`.
        mode: "mask" (default) or "pseudonymize" (requires a
            `PseudonymizingRedactor`).
        session_id_fn: pseudonymize mode only; `(ReadableSpan) -> str`.
            Defaults to the span's hex trace_id.
        redact_span_name: also redact `span.name` (off by default; span
            names are usually templated, e.g. "GET /users/:id").
        cross_span_context: use the end of earlier spans in the same trace
            as extra model context (see `cross_span_context.py`).
        next_processor: the processor that exports your spans (e.g. a
            `BatchSpanProcessor`). When given, redaction runs on a
            background thread and redacted spans are forwarded to it;
            register only this processor. Recommended.
        max_queue_size: spans waiting for redaction (with `next_processor`).
        on_overflow: when the queue is full, "mask" (default) replaces every
            non-structural value with a marker and forwards the span at
            once; "drop" discards it. Raw values are never exported.
        cross_span_mode: "buffered" holds spans per trace and redacts them
            together before forwarding to `next_processor` (see
            `buffered_cross_span.py`).
        audit_log_path / audit_callback: opt-in audit trail with
            trace_id/span_id attached (mask mode without cross-span options).
    """

    def __init__(self, redactor=None, mode="mask", session_id_fn=None, redact_span_name=False,
                 cross_span_context=False, cross_span_max_chars=200,
                 cross_span_mode=None, next_processor=None, max_hold_ms=2000,
                 max_spans_per_trace=20, max_traces=1000,
                 audit_log_path=None, audit_callback=None,
                 max_queue_size=2048, on_overflow="mask"):
        if mode not in ("mask", "pseudonymize"):
            raise ValueError("mode must be 'mask' or 'pseudonymize'")
        if on_overflow not in ("mask", "drop"):
            raise ValueError("on_overflow must be 'mask' or 'drop'")
        self.mode = mode
        self.redactor = redactor or Redactor()
        self.redact_span_name = redact_span_name
        self.session_id_fn = session_id_fn or (lambda span: format(span.context.trace_id, "032x"))
        self.audit = AuditLogger(path=audit_log_path, callback=audit_callback)

        if mode == "pseudonymize":
            from ..pseudonymize import PseudonymizingRedactor
            if not isinstance(self.redactor, PseudonymizingRedactor):
                raise TypeError("mode='pseudonymize' requires a PseudonymizingRedactor instance")

        # Opt-in: trailing context from earlier spans in the same trace.
        self.cross_span_context = cross_span_context
        self._context_buffer = None
        if cross_span_context:
            from .cross_span_context import CrossSpanContextBuffer
            self._context_buffer = CrossSpanContextBuffer(max_chars=cross_span_max_chars)

        # Opt-in and exclusive with cross_span_context: delegates on_end,
        # shutdown and force_flush to BufferedPIIRedactingSpanProcessor, which
        # forwards to `next_processor` once a trace is ready.
        self.cross_span_mode = cross_span_mode
        self._buffered_impl = None
        if cross_span_mode == "buffered":
            if cross_span_context:
                raise ValueError("cross_span_mode='buffered' and cross_span_context=True are "
                                  "mutually exclusive -- 'buffered' already gives every span in a "
                                  "trace full context from every OTHER buffered span, superseding "
                                  "the trailing-only buffer cross_span_context=True adds.")
            if mode != "mask":
                raise ValueError("cross_span_mode='buffered' only supports mode='mask'.")
            from .buffered_cross_span import BufferedPIIRedactingSpanProcessor
            self._buffered_impl = BufferedPIIRedactingSpanProcessor(
                next_processor=next_processor, redactor=self.redactor, max_hold_ms=max_hold_ms,
                max_spans_per_trace=max_spans_per_trace, max_traces=max_traces,
            )
        elif cross_span_mode is not None:
            raise ValueError("cross_span_mode must be None or 'buffered'")

        self.next_processor = next_processor
        self.on_overflow = on_overflow
        self._stats = _Stats()
        self._async = next_processor is not None and self._buffered_impl is None
        self._queue = None
        if self._async:
            self._queue = queue.Queue(maxsize=max_queue_size)
            self._stop = threading.Event()
            self._accepting = True
            self._worker = threading.Thread(target=self._run_worker, name="agnost-pii-redactor", daemon=True)
            self._worker.start()

    def _make_redact_fn(self, span, counts=None):
        counts = counts if counts is not None else collections.Counter()
        if self.cross_span_context:
            from .cross_span_context import redact_with_cross_span_context
            trace_id = format(span.context.trace_id, "032x")

            def cross_fn(text, field=None, parent=None):
                ruled = self.redactor._field_spans(text, field, parent) if field else None
                if ruled is not None:
                    ruled = self.redactor._ruled_with_terms(text, ruled)
                    counts.update(sp[2] for sp in ruled)
                    return self.redactor._apply_spans(text, [sp[:3] for sp in ruled], "[{cat}_{n}]", {}, {})
                out = redact_with_cross_span_context(self.redactor, trace_id, text, self._context_buffer)
                counts.update(_PLACEHOLDER_RX.findall(out))
                return out
            return cross_fn
        if self.mode == "mask":
            if self.audit.enabled:
                trace_id = format(span.context.trace_id, "032x")
                span_id = format(span.context.span_id, "016x")

                def fn(text, field=None, parent=None):
                    masked, spans4 = self.redactor.redact(text, return_scores=True, field=field, parent=parent)
                    counts.update(c for _s, _e, c, _conf in spans4)
                    # The public redact() path reports confidence but not the
                    # model/validator source, so records use source="redactor".
                    self.audit.log_spans(
                        ((s, e, c, conf, "redactor") for s, e, c, conf in spans4),
                        len(text), doc_id=trace_id, trace_id=trace_id, span_id=span_id,
                    )
                    return masked
                return fn

            def mask_fn(text, field=None, parent=None):
                masked, spans = self.redactor.redact(text, field=field, parent=parent)
                counts.update(sp[2] for sp in spans)
                return masked
            return mask_fn
        session_id = self.session_id_fn(span)

        def pseudo_fn(text, field=None, parent=None):
            out, spans = self.redactor.redact(text, session_id=session_id, field=field, parent=parent)
            counts.update(sp["cat"] for sp in spans)
            return out
        return pseudo_fn

    def on_start(self, span, parent_context=None):
        if self._buffered_impl is not None:
            self._buffered_impl.on_start(span, parent_context)
        elif self._async:
            self.next_processor.on_start(span, parent_context=parent_context)

    def on_end(self, span):
        if self._buffered_impl is not None:
            self._buffered_impl.on_end(span)
            return
        if not self._async:
            self._process(span)
            return
        if not self._accepting:
            return
        try:
            self._queue.put_nowait(span)
        except queue.Full:
            self._stats.add("spans_processed")
            if self.on_overflow == "drop":
                self._stats.add("overflow_dropped")
                return
            _mask_span(span)
            self._stats.add("overflow_masked")
            self._forward(span)

    def stats(self):
        """Counters for monitoring: spans_processed, spans_with_redactions,
        redactions_by_category, failures (spans masked because redaction
        raised), overflow_masked, overflow_dropped, queue_depth and
        latency_ms (p50/p95/max over the last 1000 spans)."""
        return self._stats.snapshot(self._queue.qsize() if self._queue is not None else 0)

    def _forward(self, span):
        try:
            self.next_processor.on_end(span)
        except Exception:
            logger.exception("PIIRedactingSpanProcessor: next_processor.on_end raised")

    def _run_worker(self):
        while True:
            try:
                span = self._queue.get(timeout=0.05)
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue
            try:
                try:
                    self._process(span)
                except Exception:
                    logger.exception("PIIRedactingSpanProcessor: unexpected error; masking span")
                    _mask_span(span)
                    self._stats.add("failures")
                self._forward(span)
            finally:
                self._queue.task_done()

    def _wait_drained(self, timeout_s):
        deadline = time.monotonic() + timeout_s
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.005)
        return self._queue.unfinished_tasks == 0

    def _process(self, span):
        """Redact one span in place (fail-closed) and record stats."""
        t0 = time.perf_counter()
        counts = collections.Counter()
        failed = self._redact_in_place(span, counts)
        self._stats.record_span((time.perf_counter() - t0) * 1000, counts, failed)

    def _redact_in_place(self, span, counts):
        redact_fn = self._make_redact_fn(span, counts)

        try:
            new_attrs = (BoundedAttributes(attributes=_redact_attr_mapping(redact_fn, dict(span._attributes)))
                         if span._attributes else None)

            new_events = None
            if span._events:
                built_events = []
                for ev in span._events:
                    new_attrs_ev = _redact_attr_mapping(redact_fn, dict(ev.attributes) if ev.attributes else None)
                    built_events.append(Event(name=ev.name, attributes=new_attrs_ev, timestamp=ev.timestamp))
                new_events = BoundedList.from_seq(span._events._dq.maxlen, built_events)

            new_name = redact_fn(span.name) if (self.redact_span_name and isinstance(span.name, str)) else None
        except Exception:
            # Fail closed: never leave raw content in place. Log identifiers only.
            logger.exception(
                "PIIRedactingSpanProcessor: redaction raised for span (trace_id=%s span_id=%s); "
                "masking all non-structural values",
                format(span.context.trace_id, "032x"), format(span.context.span_id, "016x"),
            )
            _mask_span(span)
            return True

        if new_attrs is not None:
            span._attributes = new_attrs
        if new_events is not None:
            span._events = new_events
        if new_name is not None:
            span._name = new_name
        _scrub_status(span, redact_fn)
        return False

    def shutdown(self, timeout_millis=30000):
        if self._buffered_impl is not None:
            return self._buffered_impl.shutdown()
        if not self._async:
            return None
        self._accepting = False
        self._wait_drained(timeout_millis / 1000)
        self._stop.set()
        self._worker.join(timeout=1.0)
        while True:  # anything still queued after the timeout: mask, never raw
            try:
                span = self._queue.get_nowait()
            except queue.Empty:
                break
            _mask_span(span)
            self._stats.add("spans_processed")
            self._stats.add("overflow_masked")
            self._forward(span)
            self._queue.task_done()
        return self.next_processor.shutdown()

    def force_flush(self, timeout_millis=30000):
        if self._buffered_impl is not None:
            return self._buffered_impl.force_flush(timeout_millis)
        if not self._async:
            return True
        t0 = time.monotonic()
        drained = self._wait_drained(timeout_millis / 1000)
        remaining = max(0, int(timeout_millis - (time.monotonic() - t0) * 1000))
        return bool(self.next_processor.force_flush(remaining)) and drained
