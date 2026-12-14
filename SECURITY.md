# Security

## Reporting a vulnerability

Email **shubham@agnost.ai** with a description and, if possible, a
reproduction. Please don't open a public issue or discussion for security
problems. We aim to acknowledge reports within 3 business days.

Examples of what counts:
- PII reaching an exporter unredacted through the OpenTelemetry processors
  (any path, including errors and overload).
- Ways to recover original values from pseudonymized output without the
  vault key.
- Model or package download paths that skip integrity checks.

Missed detections on specific inputs are accuracy issues, not
vulnerabilities; report those normally with an example.

## Supported versions

Only the latest release receives fixes.

## Design notes for security reviews

- The OpenTelemetry processors fail closed: if redaction raises or the queue
  is full, values are replaced with a marker or the span is dropped, never
  exported raw.
- Model files are pinned to a fixed Hugging Face revision and verified
  against SHA-256 checksums shipped in each package.
- Pseudonymization is pseudonymization, not anonymization. See
  `docs/PSEUDONYMIZATION.md` for its threat model and limits.
