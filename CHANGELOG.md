# Changelog

## 0.5.3

Docs and metadata only; the model and detection logic are unchanged.

- New website with docs, benchmark and an in-browser playground:
  [pii.agnost.ai](https://pii.agnost.ai).
- Package metadata (PyPI and npm) links to the website, docs, GitHub source
  and issue tracker.

## 0.5.2

Measured on a labelled sample of real production agent traces: precision
of redactions rose from 66% to 80%, with no correct redactions lost.

- Any `*id` / `*Id` / `*.id` field holding an ID-shaped value is kept
  (`trackId`, `mediaId`, `items.id`, `turnId`, …) unless the field names a
  person (`user_id`, `lead_id`, `contactId`, `owner_id`, …). UUID-shaped
  `session.id` values are kept as correlation IDs.
- Decimal metric values (`msToFirstChunk: 1733.853…`) are no longer mistaken
  for card numbers.
- Integer JSON values are now checked: `{"phone": 4155550100}` and card
  numbers are redacted; timestamps and counts stay numbers.

## 0.5.1

- Requires Python 3.11+ (the PyTorch and transformers versions it depends on
  have no Python 3.10 builds).
- Fail-closed paths no longer raise on extremely deeply nested JSON on Python
  3.11 (non-recursive serialization; deep JSON strings fall back to flat-text
  redaction).

## 0.5.0

- OpenTelemetry: non-blocking processing. Wrap your exporter's processor with
  `PIIRedactingSpanProcessor(next_processor=...)` (Python) or
  `create({ next })` (JS); spans are redacted on a background queue with a
  size limit and a fail-closed overflow policy (`mask` or `drop`).
- `stats()` on the processors: spans processed, redactions by category,
  failures, overflow counts, queue depth, latency.
- Customization: `keep_fields`, `redact_fields`, `allow_terms`, `deny_terms`
  (`keepFields`, … in JS).
- Model files are verified against SHA-256 checksums shipped in the package.
  New `agnost-pii download` command for offline installs; mirror support via
  `HF_ENDPOINT` (Python) / `AGNOST_PII_HF_ENDPOINT` (JS).
- Vaults: created owner-only (0600), key rotation (`rotate_key` / `rotateKey`),
  pluggable backends.
- Repeated values: once a value is detected, every other exact occurrence in
  the same text is redacted (fixes missed detections in very repetitive
  inputs).
- Fail-closed marker is `[REDACTION_FAILED]` in both SDKs.

## 0.4.0

- Field-aware redaction for structured data: system IDs and metrics
  (`tool_call_id`, `response_id`, `tokens.input`) are kept; person fields
  (`user_id`, `email`, `first_name`) are redacted in full.

## 0.3.0

- New model, trained with real agent traces: held-out real-trace F2 0.939 →
  0.964, precision 0.90 → 0.97; birth dates in common formats and short
  one-line inputs handled much better.
- Each package version is pinned to a specific model revision.
- Policy: owner names in repository paths/URLs, product/order/CI IDs and code
  identifiers are no longer redacted.

## 0.2.0

- Python import name is now `agnost_pii`.
- Spans exclude surrounding whitespace; partially detected names are
  completed.
- JS: OpenTelemetry processor wraps the exporting processor (no unredacted
  export), works with OpenTelemetry SDK 1.x and 2.x; default validators match
  Python.

## 0.1.0

- First release.
