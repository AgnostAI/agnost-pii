# Agnost PII

A 32M-parameter PII redactor for AI-agent and OpenTelemetry traces. It removes
names, emails, phone numbers, addresses, IDs and secrets from tool-call
arguments, SQL results, stack traces, `.env` dumps and transcripts. It runs on
CPU, inside your own pipeline, before anything reaches your tracing backend.

**Website, docs and live demo: [pii.agnost.ai](https://pii.agnost.ai)**

[Docs](https://pii.agnost.ai/docs/) ·
[Benchmark](https://pii.agnost.ai/benchmark/) ·
[Try it in your browser](https://pii.agnost.ai/#try) ·
[PyPI](https://pypi.org/project/agnost-pii/) ·
[npm](https://www.npmjs.com/package/agnost-pii) ·
[Model on Hugging Face](https://huggingface.co/AgnostAI/agnost-pii)

## Install

```bash
pip install agnost-pii            # Python 3.11+, pulls in PyTorch
pip install "agnost-pii[otel]"    # + OpenTelemetry span processor
npm install agnost-pii            # Node 18+
```

The model (~130 MB) downloads from Hugging Face on first use and is cached
locally. No account or token is needed.

## Usage

```python
from agnost_pii import Redactor

r = Redactor()
masked, spans = r.redact("Email john.smith@example.com or call 555-0100.")
print(masked)  # Email [EMAIL_1] or call [PHONE_1].
print(spans)   # [(6, 28, 'EMAIL'), (37, 45, 'PHONE')]
```

The same value gets the same placeholder number everywhere in the input. Pass
`return_scores=True` to get a confidence for each span (rounded here; validator
matches are always 1.0):

```python
masked, spans = r.redact("Email john.smith@example.com or call 555-0100.", return_scores=True)
# [(6, 28, 'EMAIL', 1.0), (37, 45, 'PHONE', 0.67)]
```

### Options

```python
Redactor(device="cuda")                    # GPU
Redactor(use_int8_onnx_mixed=True)         # 51 MB ONNX model; pip install "agnost-pii[onnx]"
Redactor(model_dir="/path/to/agnost-pii")  # local copy for offline use (or set AGNOST_PII_MODEL_DIR)
Redactor(audit_log_path="./audit.jsonl")   # one JSON line per redaction, never the value itself
```

### Tool calls and nested JSON

`redact_value()` walks dicts, lists and JSON-encoded strings, such as the
`arguments` string of an OpenAI or Anthropic tool call. The result keeps the
same structure and stays valid JSON. Field names are used as context: system
IDs and metrics (`tool_call_id`, `response_id`, `tokens.input`) are kept, so
traces stay debuggable, and person fields (`user_id`, `email`, `first_name`)
are redacted in full:

```python
msg = {"role": "assistant", "tool_calls": [{"id": "call_8f2k1x", "function": {
    "name": "lookup", "arguments": '{"user_id": "u_8812", "email": "john@example.com"}'}}]}
r.redact_value(msg)
# {'role': 'assistant', 'tool_calls': [{'id': 'call_8f2k1x', 'function': {'name': 'lookup',
#   'arguments': '{"user_id": "[ID_1]", "email": "[EMAIL_1]"}'}}]}
```

For a single value, pass its field name: `r.redact("u_8812", field="user_id")`.

### OpenTelemetry

Wrap your exporter's processor. Spans are queued and redacted on a background
thread, so ending a span never blocks your application, and nothing reaches
the exporter until it has been redacted.

```python
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from agnost_pii.otel import PIIRedactingSpanProcessor

provider = TracerProvider()
provider.add_span_processor(PIIRedactingSpanProcessor(next_processor=BatchSpanProcessor(your_exporter)))
```

The processor redacts span attributes, event attributes and status messages,
and leaves structural attributes (`gen_ai.usage.*`, `http.status_code`,
`service.*`) alone. Pass `redact_span_name=True` if span names can contain
user data.

- **Fails closed.** If redaction raises, values become `[REDACTION_FAILED]`
  instead of being exported.
- **Overflow.** If the queue (`max_queue_size=2048`) is full, values are masked
  the same way and the span is forwarded (`on_overflow="mask"`), or the span is
  dropped (`on_overflow="drop"`).
- **Monitoring.** `processor.stats()` returns spans processed, redactions by
  category, failures, overflow counts, queue depth and latency.

### Reversible pseudonymization

Instead of `[EMAIL_1]`, each value becomes a realistic fake, and the same real
value always maps to the same fake within a session. The real value is kept in
an encrypted vault so authorized users can recover it.

```python
from agnost_pii.pseudonymize import PseudonymizingRedactor
from agnost_pii.vault import generate_vault_key

key = generate_vault_key()  # store this securely; losing it is unrecoverable
r = PseudonymizingRedactor(vault_key=key, vault_path="./pii_vault.jsonl")
text, spans = r.redact("Hi, I'm Jane Doe (jane.doe@acme.com).", session_id="trace-abc123")

PseudonymizingRedactor.reveal(spans[0]["token"], vault_key=key, vault_path="./pii_vault.jsonl")["value"]  # 'Jane Doe'
PseudonymizingRedactor.delete_subject("trace-abc123", vault_key=key, vault_path="./pii_vault.jsonl")    # erase a subject
```

To use it with OpenTelemetry, pass
`PIIRedactingSpanProcessor(redactor=r, mode="pseudonymize")`; the session
defaults to the span's trace ID. Anyone with the key and the vault file can
recover every original value. Keys can be rotated with
`agnost_pii.vault.rotate_key()`, and `vault=` accepts your own backend (for
example a KMS-encrypted database). Read
[`docs/PSEUDONYMIZATION.md`](https://github.com/AgnostAI/agnost-pii/blob/main/docs/PSEUDONYMIZATION.md) before using it in
production.

### Production deployment

```python
Redactor(
    keep_fields=["order.ref", "custom.*"],      # never redact these fields
    redact_fields={"crm.contact": "NAME"},      # always redact these fields in full
    allow_terms=["Agnost", "Acme Support"],     # never redact these terms
    deny_terms={"Project Falcon": "SECRET"},    # always redact these terms
)
```

A value that a deterministic check flags (a card number, email, JWT or API
key) is redacted even inside a kept field.

**Offline and air-gapped installs.** `agnost-pii download ./agnost-pii-model`
fetches the model once. Then set `AGNOST_PII_MODEL_DIR=./agnost-pii-model` (or
pass `model_dir=`) and no network access is needed. To use an internal mirror,
set `HF_ENDPOINT`.

**Integrity.** Each release is pinned to one model revision, and every model
file is checked against a SHA-256 checksum shipped in the package before
use.

### JavaScript / TypeScript

```ts
import { Redactor } from "agnost-pii";

const r = new Redactor();
const { redactedText } = await r.redact("Email john@example.com or call 555-0100.");
// "Email [EMAIL_1] or call [PHONE_1]."
```

Same model and the same detection logic, with output identical to the Python
package. See the [npm page](https://www.npmjs.com/package/agnost-pii) for
JSON, pseudonymization and OpenTelemetry usage.

## Benchmark

1,400 documents from six sources: agent traces, multi-turn chat, finance,
legal, medical and general PII text. Scoring is character-level (what
counts is which characters get masked).

| # | Redactor | Recall | Precision | F2 | F2 (clean)\* | F2 (agent traces) | Params | ms / 1k chars† | License |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Claude Haiku 5.5 (reference) | 96% | 75% | 0.88 | 0.88 | 1.00 | — | ~2,300 | proprietary |
| 2 | Claude Opus 5.5 (reference) | 95% | 75% | 0.87 | 0.87 | 1.00 | — | ~2,300 | proprietary |
| **3** | **Agnost PII** | **96%** | **78%** | **0.89** | **0.86** | **0.99** | **32M** | **~20 CPU / ~6 GPU** | **MIT** |
| 4 | OpenMed PII SuperClinical 434M | 91% | 62% | 0.80 | 0.80 | 0.77 | 434M | 121 | Apache-2.0 |
| 5 | NVIDIA GLiNER-PII | 88% | 63% | 0.79 | 0.79 | 0.75 | ~460M | 228 | NVIDIA Open Model |
| 6 | OpenAI Privacy Filter | 88% | 59% | 0.77 | 0.77 | 0.71 | — | 212 | Apache-2.0 |
| 7 | OpenMed privacy-filter-multilingual-v2 | 93% | 60% | 0.81 | 0.77 | 0.69 | — | 121 | Apache-2.0 |
| 8 | OpenMed privacy-filter-nemotron-v2 | 91% | 61% | 0.80 | 0.76 | 0.69 | — | 130 | Apache-2.0 |
| 9 | DeBERTa-v3 ai4privacy (Isotonic) | 93% | 49% | 0.75 | 0.75 | 0.72 | — | 51 | CC-BY-NC-4.0 |
| 10 | GLiNER2-PII (Fastino) | 80% | 68% | 0.74 | 0.74 | 0.80 | — | 99 | Apache-2.0 |
| 11 | Knowledgator GLiNER-PII large | 80% | 65% | 0.74 | 0.74 | 0.77 | — | 199 | Apache-2.0 |
| 12 | Rampart (model only) | 72% | 72% | 0.69 | 0.69 | 0.67 | — | 13 | CC-BY-4.0 |
| 13 | urchade gliner_multi_pii-v1 | 78% | 54% | 0.68 | 0.68 | 0.71 | — | 107 | Apache-2.0 |
| 14 | Piiranha v1 | 62% | 75% | 0.63 | 0.63 | 0.59 | — | 53 | CC-BY-NC-ND-4.0 |
| 15 | Presidio (default, spaCy lg) | 69% | 50% | 0.61 | 0.61 | 0.54 | — | 13 | MIT |
| 16 | Rampart (rules + model, as shipped) | 70% | 37% | 0.58 | 0.58 | 0.62 | — | 13 | CC-BY-4.0 |
| 17 | Regex baseline | 45% | 59% | 0.45 | 0.45 | 0.66 | — | 0 | — |

On agent traces, Agnost PII scores F2 0.99, against 0.80 for the best open
model. It has the highest overall F2 and precision in the table, at a
fraction of the size and cost of an LLM call. On held-out real agent traces (agent runs from public agent benchmarks and
real GitHub Copilot agent logs, labelled under our policy), F2 is 0.96 with
97% precision.

\* F2 (clean) leaves out datasets from a model's own training-data family.
For Agnost PII that is Nemotron-PII and Gretel finance.
† Latency for Agnost PII was measured on a laptop; the other rows on
different hardware.

Charts, datasets and per-dataset results: [pii.agnost.ai/benchmark](https://pii.agnost.ai/benchmark/).
Methodology is in
[`docs/TECHNICAL.md`](https://github.com/AgnostAI/agnost-pii/blob/main/docs/TECHNICAL.md#benchmark), and the scoring code is in
[`benchmark/`](https://github.com/AgnostAI/agnost-pii/tree/main/benchmark).

## Limitations

- English-first. On a small multilingual agent-trace stress set (German,
  French, Spanish, Portuguese, Japanese, Hindi), F2 is 0.97, against 0.99 on
  English agent traces.
- It redacts only birth dates and dates of private events, not every date.

Full list: [`docs/TECHNICAL.md`](https://github.com/AgnostAI/agnost-pii/blob/main/docs/TECHNICAL.md#known-limitations).

## License

MIT, © Agnost Tech Inc. Third-party data and models:
[`THIRD_PARTY_LICENSES.md`](https://github.com/AgnostAI/agnost-pii/blob/main/THIRD_PARTY_LICENSES.md).
