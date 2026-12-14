"""Opt-in audit trail for redaction.

Records what was redacted (category, confidence, position, detector, time)
without ever logging the matched text or the document. Off by default; when
no sink is configured it costs one boolean check per call.

Usage:
    from agnost_pii import Redactor
    r = Redactor(audit_log_path="redactions.jsonl")       # JSONL file (appended)
    r = Redactor(audit_callback=my_fn)                     # callback
    r = Redactor(audit_log_path="x.jsonl", audit_callback=my_fn)  # both

Record schema (one JSON object per redacted SPAN, not per `redact()` call --
a single call that redacts 3 spans emits 3 records):
    {
      "ts": <float, unix epoch seconds>,
      "doc_id": <str or None, caller-supplied>,
      "doc_len": <int, len(text) -- NEVER the text itself>,
      "category": <str, e.g. "EMAIL">,
      "start": <int>, "end": <int>,
      "confidence": <float, 0.0-1.0; 1.0 for deterministic validator matches>,
      "source": <"model" | "validator" | "model+validator">,
      ... any extra caller-supplied fields (e.g. trace_id/span_id from the
      OTel integration) merged in verbatim.
    }

Never recorded: the matched text, the placeholder number, or the
surrounding document.
"""
import json
import logging
import threading
import time

logger = logging.getLogger(__name__)


class AuditLogger:
    def __init__(self, path=None, callback=None):
        self.enabled = bool(path or callback)
        self.callback = callback
        self._fh = None
        self._lock = threading.Lock()
        if path:
            self._fh = open(path, "a", encoding="utf-8")

    def log_spans(self, spans_with_source, doc_len, doc_id=None, **extra):
        """spans_with_source: iterable of (start, end, category, confidence, source).
        No-op immediately (before even looking at `spans_with_source`) when
        this logger has no sink configured, so callers can call this
        unconditionally without a hot-path branch of their own."""
        if not self.enabled:
            return
        ts = time.time()
        for s, e, cat, conf, source in spans_with_source:
            record = {
                "ts": ts, "doc_id": doc_id, "doc_len": doc_len,
                "category": cat, "start": s, "end": e,
                "confidence": round(float(conf), 4), "source": source,
            }
            record.update(extra)
            if self.callback is not None:
                try:
                    self.callback(record)
                except Exception:
                    logger.exception(
                        "AuditLogger: callback raised -- continuing. Audit "
                        "logging must never break or block redaction itself."
                    )
            if self._fh is not None:
                line = json.dumps(record, ensure_ascii=False)
                with self._lock:
                    try:
                        self._fh.write(line + "\n")
                        self._fh.flush()
                    except Exception:
                        logger.exception("AuditLogger: failed to write JSONL record -- continuing.")

    def close(self):
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
