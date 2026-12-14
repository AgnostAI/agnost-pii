"""Export-delaying cross-span redaction (opt-in).

`cross_span_context.py` can only help the later half of a value split across
spans; the earlier span has already been exported. This processor instead
holds every span of a trace and redacts them together before forwarding.

A trace is flushed on the first of:
  1. its root span ending (children normally end before their parent; a
     detached child that outlives it is redacted on its own, never dropped);
  2. `max_spans_per_trace` buffered spans (default 20);
  3. `max_hold_ms` since its first span (default 2000 ms; a per-trace timer).
If more than `max_traces` traces are buffered (default 1000), the oldest is
flushed early. Nothing is dropped.

On flush, every string leaf (including JSON-encoded attribute values) from
every buffered span's attributes and events is joined into one
offset-tracked block, the detector runs once over it, and each leaf is
written back to its own span. A value split across two spans is therefore
seen whole.

Registration: the SDK calls sibling processors unconditionally, so this
processor must be the only one registered and owns forwarding:

    provider.add_span_processor(BufferedPIIRedactingSpanProcessor(
        next_processor=BatchSpanProcessor(your_exporter)))
"""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.sdk.trace import Event
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.sdk.util import BoundedList

from ..sibling_context import (
    _WasJSONString,
    _decode_json_strings,
    _reencode,
    _detect_spans,
    _remap_and_redact,
    _Stats,
)

logger = logging.getLogger(__name__)

# Same structural-key list as span_processor.py (kept in sync by hand).
_STRUCTURAL_KEY_PREFIXES = (
    "gen_ai.usage.", "gen_ai.request.model", "gen_ai.response.model",
    "gen_ai.response.finish_reasons", "service.", "telemetry.", "http.status_code",
    "net.", "rpc.", "db.system",
)


def _is_structural_key(key):
    return any(key.startswith(p) for p in _STRUCTURAL_KEY_PREFIXES)


# --------------------------------------------------------------- leaf flatten / rewrite
#
# An attribute value may be a JSON-encoded string nesting dicts/lists (e.g.
# tool-call arguments). `_decode_json_strings` decodes it into a mutable tree;
# the helpers below collect every string leaf with its path, so leaves from
# many spans can share one offset-tracked block and be written back later.

def _collect_leaves(node, path=()):
    """Yield (path, string) for every string leaf in a decoded JSON tree (or
    a bare string, path=() for the no-JSON case). `path` is a tuple of
    dict-keys / list-indices from this node's root down to the leaf --
    exactly what's needed to write the leaf back in place with `_set_leaf`."""
    if isinstance(node, _WasJSONString):
        yield from _collect_leaves(node.value, path)
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _collect_leaves(v, path + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _collect_leaves(v, path + (i,))
    elif isinstance(node, str):
        yield (path, node)
    # other scalars (int/float/bool/None): not a leaf, nothing to redact


def _set_leaf(node, path, new_str):
    """Return `node` with the leaf at `path` replaced by `new_str`. Mutates
    dict/list nodes in place (both are mutable after `json.loads`); the only
    case that can't mutate in place is `path == ()` (the whole node WAS the
    leaf), where the replacement is returned directly."""
    if path == ():
        return new_str
    if isinstance(node, _WasJSONString):
        node.value = _set_leaf(node.value, path, new_str)
        return node
    key, rest = path[0], path[1:]
    node[key] = _set_leaf(node[key], rest, new_str)
    return node


class _AttrLeafSet:
    """One (attribute-key)'s decoded tree plus the leaves pulled out of it,
    for one span. Bundles everything needed to both contribute entries to
    the shared cross-span block and later write the redacted leaves back
    into a rebuilt attribute value."""

    __slots__ = ("key", "tree", "leaf_paths")

    def __init__(self, key, raw_value):
        self.key = key
        self.tree = _decode_json_strings(raw_value)
        self.leaf_paths = [p for p, _s in _collect_leaves(self.tree)]


def _attr_mapping_for(attrs):
    """Returns one `_AttrLeafSet` per non-structural string-valued key (and
    per string item of list values). Non-string values are left alone."""
    out = []
    if not attrs:
        return out
    for k, v in attrs.items():
        if _is_structural_key(k):
            continue
        if isinstance(v, str):
            out.append(_AttrLeafSet(k, v))
        elif isinstance(v, (list, tuple)):
            for i, item in enumerate(v):
                if isinstance(item, str):
                    out.append(_AttrLeafSet(f"{k}[{i}]", item))
    return out


def _build_plain_block(values):
    """Join leaf strings with bare newlines, tracking each value's offsets.

    Unlike `sibling_context._build_block`, no "label: value" prefix is added:
    a label between two consecutive turns breaks the continuity that lets the
    model see a value split across spans (e.g. "...one two three" /
    "four five six...")."""
    lines, offsets = [], []
    pos = 0
    for v in values:
        start = pos
        end = start + len(v)
        offsets.append((start, end))
        lines.append(v)
        pos = end + 1  # +1 for the '\n' joiner
    return "\n".join(lines), offsets


class _TraceBuffer:
    __slots__ = ("spans", "first_seen", "timer")

    def __init__(self):
        self.spans = []
        self.first_seen = time.monotonic()
        self.timer = None


class BufferedPIIRedactingSpanProcessor(SpanProcessor):
    """Buffers spans per trace, redacts each trace's spans together, and
    forwards each span to `next_processor` exactly once at flush time. Must
    be the only processor registered with the `TracerProvider`.

    Args:
        next_processor: the downstream processor, e.g.
            `BatchSpanProcessor(your_exporter)`. Required.
        redactor: a `Redactor` to reuse. Default: `Redactor()`.
        max_hold_ms: longest a span is held before its trace is flushed
            (default 2000). Lower means lower export latency; higher means
            more later spans are seen.
        max_spans_per_trace: flush a trace once it has this many spans
            (default 20).
        max_traces: maximum concurrently buffered traces (default 1000);
            the oldest is flushed on overflow.
        flush_workers: background threads that run redaction (default 1).
            Flushes never run on the caller's `on_end` thread. Raise only if
            your `Redactor` is safe to call concurrently.
    """

    def __init__(self, next_processor, redactor=None, max_hold_ms=2000,
                 max_spans_per_trace=20, max_traces=1000, flush_workers=1):
        if next_processor is None:
            raise ValueError(
                "BufferedPIIRedactingSpanProcessor requires next_processor= "
                "(the real exporter's SpanProcessor) -- in buffered mode this "
                "processor owns forwarding spans to it directly; see the "
                "module docstring's 'Registration pattern' note."
            )
        from .. import Redactor
        self.next_processor = next_processor
        self.redactor = redactor or Redactor()
        self.max_hold_ms = max_hold_ms
        self.max_spans_per_trace = max_spans_per_trace
        self.max_traces = max_traces

        self._lock = threading.RLock()
        self._buffers: "OrderedDict[str, _TraceBuffer]" = OrderedDict()
        self._shutdown = False
        self._executor = ThreadPoolExecutor(max_workers=flush_workers, thread_name_prefix="pii-buffered-flush")
        # Flush-trigger counts and per-trace hold times (inspected by tests).
        self.stats = {"root_flush": 0, "span_cap_flush": 0, "timeout_flush": 0,
                      "trace_cap_overflow_flush": 0, "shutdown_flush": 0,
                      "hold_times_ms": []}

    # -------------------------------------------------------------- SpanProcessor API

    def on_start(self, span, parent_context=None):
        pass  # nothing to buffer yet; on_end is where attribute content is final

    def on_end(self, span):
        trace_id = format(span.context.trace_id, "032x")
        flush_trigger = None
        with self._lock:
            if self._shutdown:
                # Already shutting down: don't accept new spans into a buffer
                # that may never be swept again -- redact independently
                # (reusing the same single-trace flush path with one span)
                # and forward immediately. Never silently drop.
                self._flush_spans([span], trigger=None)
                return

            buf = self._buffers.get(trace_id)
            if buf is None:
                buf = _TraceBuffer()
                self._buffers[trace_id] = buf
                buf.timer = threading.Timer(self.max_hold_ms / 1000.0, self._on_timeout, args=(trace_id,))
                buf.timer.daemon = True
                buf.timer.start()
                self._enforce_trace_cap(just_added=trace_id)

            buf.spans.append(span)
            if span.parent is None:
                flush_trigger = "root_flush"
            elif len(buf.spans) >= self.max_spans_per_trace:
                flush_trigger = "span_cap_flush"

        if flush_trigger:
            self._flush_trace(trace_id, trigger=flush_trigger)

    def shutdown(self):
        with self._lock:
            if self._shutdown:
                return None  # idempotent: OTel's own SDK may call shutdown() more than once
                             # (e.g. an explicit call plus TracerProvider's own atexit path)
            self._shutdown = True
            trace_ids = list(self._buffers.keys())
        futures = [self._flush_trace(tid, trigger="shutdown_flush") for tid in trace_ids]
        # shutdown() must not return until every pending flush (these, plus
        # anything already in flight from a root/cap/timeout/overflow
        # trigger that raced with this call) has actually run -- wait on the
        # explicit futures, THEN tear down the pool (which itself blocks
        # until its work queue, including anything submitted concurrently
        # with the loop above, drains) before handing off to the real
        # exporter's own shutdown.
        for fut in futures:
            if fut is not None:
                fut.result()
        self._executor.shutdown(wait=True)
        return self.next_processor.shutdown()

    def force_flush(self, timeout_millis=30000):
        with self._lock:
            trace_ids = list(self._buffers.keys())
        futures = [self._flush_trace(tid, trigger=None) for tid in trace_ids]
        for fut in futures:
            if fut is not None:
                fut.result(timeout=timeout_millis / 1000.0)
        return self.next_processor.force_flush(timeout_millis)

    # -------------------------------------------------------------- internals

    def _enforce_trace_cap(self, just_added):
        """Caller already holds self._lock. If more than max_traces distinct
        trace_ids are buffered, flush the single oldest (by insertion/
        first-seen order, which OrderedDict already preserves) immediately
        with whatever spans it has -- never drop, just flush early. The
        actual redaction+forward work is submitted to the background
        executor (never run inline here), so this never holds up the
        calling `on_end`."""
        while len(self._buffers) > self.max_traces:
            oldest_id = next(iter(self._buffers))
            if oldest_id == just_added:
                break  # degenerate max_traces<1 edge case; nothing older to evict
            buf = self._pop_and_cancel(oldest_id)
            if buf is not None:
                self.stats["trace_cap_overflow_flush"] += 1
                self._record_hold(buf)
                self._executor.submit(self._flush_spans, buf.spans, "trace_cap_overflow_flush", True)

    def _on_timeout(self, trace_id):
        self._flush_trace(trace_id, trigger="timeout_flush")

    def _pop_and_cancel(self, trace_id):
        buf = self._buffers.pop(trace_id, None)
        if buf is not None and buf.timer is not None:
            buf.timer.cancel()
        return buf

    def _record_hold(self, buf):
        self.stats["hold_times_ms"].append((time.monotonic() - buf.first_seen) * 1000.0)

    def _flush_trace(self, trace_id, trigger):
        """Pop the trace's buffer (if still present -- idempotent against a
        racing trigger, e.g. the hold timer firing the same moment a cap is
        hit) and SUBMIT the actual redact+forward work to the background
        executor rather than running it on the calling thread. Returns the
        `Future` (or None if this trace was already flushed by a race) so
        `shutdown`/`force_flush` can wait on it; `on_end`'s own call site
        intentionally ignores the return value -- it must never block."""
        with self._lock:
            buf = self._pop_and_cancel(trace_id)
        if buf is None:
            return None  # already flushed by a racing trigger (timer vs. root/cap) -- fine, idempotent
        if trigger:
            self.stats[trigger] += 1
        self._record_hold(buf)
        return self._executor.submit(self._flush_spans, buf.spans, trigger, True)

    def _flush_spans(self, spans, trigger, already_counted=False):
        """Redact a trace's spans together and forward them in start-time
        order. Runs on a background worker whose Future is never awaited, so
        exceptions must not escape (they would be silently discarded along
        with the spans). Fallbacks, each used only if the previous raised:
          1. batched cross-span redaction;
          2. independent per-span redaction (`_flush_spans_fallback_independent`);
          3. mask every non-structural value (or strip attributes entirely if
             even that fails); never forward raw values.
        """
        if not already_counted and trigger:
            self.stats[trigger] += 1
        spans_sorted = sorted(spans, key=lambda s: s.start_time or 0)

        try:
            self._flush_spans_batched(spans_sorted)
        except Exception:
            logger.exception(
                "BufferedPIIRedactingSpanProcessor: batched cross-span "
                "redaction raised for a trace with %d buffered spans "
                "(trigger=%s) -- failing CLOSED: falling back to independent "
                "per-span redaction for this trace instead of silently "
                "dropping its spans.",
                len(spans_sorted), trigger,
            )
            try:
                self._flush_spans_fallback_independent(spans_sorted)
            except Exception:
                logger.critical(
                    "BufferedPIIRedactingSpanProcessor: BOTH the batched "
                    "cross-span redaction AND the independent per-span "
                    "fallback raised for this trace (%d spans, trigger=%s) "
                    "-- masking all attribute values before forwarding.",
                    len(spans_sorted), trigger, exc_info=True,
                )
                from .span_processor import _mask_all_attr_mapping
                for span in spans_sorted:
                    try:
                        if span._attributes:
                            span._attributes = BoundedAttributes(
                                attributes=_mask_all_attr_mapping(dict(span._attributes)))
                        if span._events:
                            span._events = BoundedList.from_seq(span._events._dq.maxlen, [
                                Event(name=ev.name, timestamp=ev.timestamp,
                                      attributes=_mask_all_attr_mapping(dict(ev.attributes) if ev.attributes else None))
                                for ev in span._events])
                    except Exception:
                        span._attributes = BoundedAttributes(attributes={})
                        span._events = BoundedList.from_seq(span._events._dq.maxlen if span._events else 128, [])
                    try:
                        self._forward(span)
                    except Exception:
                        logger.exception("BufferedPIIRedactingSpanProcessor: downstream on_end raised")

    def _forward(self, span):
        """Scrub the status description, then hand the span downstream."""
        from .span_processor import _scrub_status
        _scrub_status(span, lambda text: self.redactor.redact(text)[0])
        self.next_processor.on_end(span)

    def _flush_spans_fallback_independent(self, spans_sorted):
        """Redact each span independently (the default processor's logic);
        any span that still fails is fully masked rather than dropped."""
        from .span_processor import _mask_all_attr_mapping, _redact_attr_mapping
        def redact_fn(text, field=None, parent=None):
            if field is None and parent is None:
                return self.redactor.redact(text)[0]
            return self.redactor.redact(text, field=field, parent=parent)[0]
        for span in spans_sorted:
            try:
                if span._attributes:
                    span._attributes = BoundedAttributes(
                        attributes=_redact_attr_mapping(redact_fn, dict(span._attributes)))
                if span._events:
                    new_events = []
                    for ev in span._events:
                        new_attrs = _redact_attr_mapping(redact_fn, dict(ev.attributes) if ev.attributes else None)
                        new_events.append(Event(name=ev.name, attributes=new_attrs, timestamp=ev.timestamp))
                    span._events = BoundedList.from_seq(span._events._dq.maxlen, new_events)
            except Exception:
                logger.exception(
                    "BufferedPIIRedactingSpanProcessor: per-span independent "
                    "redaction fallback ALSO raised for span (trace_id=%s "
                    "span_id=%s) -- failing CLOSED one level further: "
                    "masking all non-structural string attribute/event "
                    "values for this span rather than exporting or dropping "
                    "it.",
                    format(span.context.trace_id, "032x"), format(span.context.span_id, "016x"),
                )
                if span._attributes:
                    span._attributes = BoundedAttributes(attributes=_mask_all_attr_mapping(dict(span._attributes)))
                if span._events:
                    masked_events = []
                    for ev in span._events:
                        masked_attrs = _mask_all_attr_mapping(dict(ev.attributes) if ev.attributes else None)
                        masked_events.append(Event(name=ev.name, attributes=masked_attrs, timestamp=ev.timestamp))
                    span._events = BoundedList.from_seq(span._events._dq.maxlen, masked_events)
            self._forward(span)

    def _flush_spans_batched(self, spans_sorted):
        """Batched cross-span redaction (wrapped by `_flush_spans`)."""
        # Flatten every span's attrs+events into one shared leaf list.
        per_span_attr_sets = []   # [span_idx] -> list[_AttrLeafSet] (span attrs)
        per_span_event_sets = []  # [span_idx] -> list[list[_AttrLeafSet]] (per event)

        for span in spans_sorted:
            per_span_attr_sets.append(_attr_mapping_for(dict(span._attributes) if span._attributes else None))
            event_sets = []
            if span._events:
                for ev in span._events:
                    event_sets.append(_attr_mapping_for(dict(ev.attributes) if ev.attributes else None))
            per_span_event_sets.append(event_sets)

        # One shared, offset-tracked block across ALL spans' leaves -- this
        # is the actual cross-span fix: a single detector call sees every
        # span's content at once, so a value split across ANY two (or more)
        # of these spans, in EITHER direction, is visible in one pass.
        entries = []      # [value_str, ...] fed to _build_plain_block (no labels -- see its docstring)
        entry_owner = []  # index-aligned with entries: (span_idx, 'attr'|'event', set_idx, event_idx, leaf_path)

        def _emit(si, kind, set_idx, event_idx, aset):
            for path in aset.leaf_paths:
                value = _lookup_leaf(aset.tree, path)
                entries.append(value)
                entry_owner.append((si, kind, set_idx, event_idx, path))

        for si, attr_sets in enumerate(per_span_attr_sets):
            for ai, aset in enumerate(attr_sets):
                _emit(si, "attr", ai, None, aset)
            for ei, esets in enumerate(per_span_event_sets[si]):
                for ai, aset in enumerate(esets):
                    _emit(si, "event", ai, ei, aset)

        redacted_by_entry = {}
        if entries:
            block_text, offsets = _build_plain_block(entries)
            stats = _Stats()
            spans_found = _detect_spans(self.redactor, block_text, stats)
            redacted_by_entry = _remap_and_redact(block_text, spans_found, offsets, self.redactor, {}, {}, "[{cat}_{n}]")

        # Write redacted leaves back into each span's own attribute trees.
        for idx, (si, kind, set_idx, event_idx, path) in enumerate(entry_owner):
            if idx not in redacted_by_entry:
                continue
            if kind == "attr":
                aset = per_span_attr_sets[si][set_idx]
            else:
                aset = per_span_event_sets[si][event_idx][set_idx]
            aset.tree = _set_leaf(aset.tree, path, redacted_by_entry[idx])

        # NOTE: `redact_span_name` (span.name redaction) is intentionally NOT
        # wired into the cross-span block -- span names are almost never
        # where a split PII value lands in practice, and including them
        # would complicate the block's entry bookkeeping for a case this
        # module isn't targeting. A known, deliberate omission, not a bug;
        # the independent-span `PIIRedactingSpanProcessor` modes still
        # support it.
        for si, span in enumerate(spans_sorted):
            new_attrs = _rebuild_attrs(dict(span._attributes) if span._attributes else None, per_span_attr_sets[si])
            if span._attributes is not None:
                span._attributes = BoundedAttributes(attributes=new_attrs) if new_attrs else span._attributes

            if span._events:
                new_events = []
                for ei, ev in enumerate(span._events):
                    esets = per_span_event_sets[si][ei]
                    new_ev_attrs = _rebuild_attrs(dict(ev.attributes) if ev.attributes else None, esets)
                    new_events.append(Event(name=ev.name, attributes=new_ev_attrs, timestamp=ev.timestamp))
                span._events = BoundedList.from_seq(span._events._dq.maxlen, new_events)

            self._forward(span)


def _lookup_leaf(tree, path):
    node = tree
    for p in path:
        if isinstance(node, _WasJSONString):
            node = node.value
        node = node[p]
    if isinstance(node, _WasJSONString):
        return node  # shouldn't happen for a true leaf path, defensive only
    return node


def _rebuild_attrs(orig_attrs, attr_sets):
    """orig_attrs: the span/event's original attribute dict (or None).
    attr_sets: the `_AttrLeafSet`s built from it (possibly holding redacted
    leaves now). Returns a new dict with every covered key's value replaced
    by its rebuilt (re-serialized if JSON) redacted string, structural and
    non-string keys passed through unchanged."""
    if not orig_attrs:
        return orig_attrs
    by_key = {}
    for aset in attr_sets:
        by_key[aset.key] = aset
    out = dict(orig_attrs)
    for key, aset in by_key.items():
        if "[" in key and key.endswith("]"):
            base, idx_s = key.rsplit("[", 1)
            idx = int(idx_s[:-1])
            lst = list(out[base])
            lst[idx] = _reencode(aset.tree)
            out[base] = type(out[base])(lst) if not isinstance(out[base], list) else lst
        else:
            out[key] = _reencode(aset.tree)
    return out
