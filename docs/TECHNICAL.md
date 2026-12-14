# Technical details

## What gets redacted

Eight categories: `NAME`, `EMAIL`, `PHONE`, `ADDRESS`, `ID_NUMBER`, `SECRET`,
`ONLINE_ID`, `DOB`. Organisation names, cities and countries, generic dates and
timestamps, trace/request IDs, UUIDs, hostnames, file paths, model names,
prices and token counts are left alone. Full policy:
[`POLICY.md`](POLICY.md).

## How it works

- **Model.** `jhu-clsp/ettin-encoder-32m` (ModernBERT architecture, MIT),
  fine-tuned for BIOES token classification over the eight categories.
  Inference uses a 1,024-token sliding window with 128-token overlap and
  constrained Viterbi decoding. Each category has its own confidence
  threshold, tuned on a held-out dev set to maximise F2.
- **Validators.** Deterministic checks run alongside the model and their
  matches are merged with the model's spans. They cover Luhn-valid card
  numbers, mod-97 IBANs, SSN and JWT shapes, `scheme://user:pass@host`
  credentials, `password=`/`token=` values, and about 20 API-key prefix
  families (`sk-`, `AKIA`, `ghp_`, Stripe, Slack, npm, PyPI, GCP). Twelve
  validators are on by default. The ones left off (`ipv6`, `pem`,
  `auth_header`) are off because they hurt precision on the dev set or had
  no dev-set examples to justify them.
- **Span cleanup.** Spans never include leading or trailing whitespace.
  Adjacent name fragments are joined (`[NAME_1] [NAME_2]` becomes one span),
  and a detected name is extended by one adjacent capitalised word when the
  model caught only part of it.
- **Structured data.** `redact_value()` walks dicts, lists and
  JSON-encoded strings recursively. PII inside a
  `tool_calls[].function.arguments` string is found and the string is
  re-encoded, so the result is still valid JSON. Numbering is consistent
  across the whole structure.
- **Field names.** For structured data (JSON keys, span attribute names), the
  field name decides first. System IDs and metrics (`*_id` fields for
  traces, requests, responses, tool calls, messages, orders, items;
  `tokens.*`, `ms*`, durations) are kept when the value looks like an ID or a
  number. Person fields (`user_id`, `customer_id`, `email`, `phone`,
  `first_name`, `username`, `ip_address`) are redacted in full. A value that a
  deterministic validator flags (a card, email, JWT, API key) is never kept,
  whatever its field. Integer values are checked when their field names a
  person or a sensitive number (`phone`, `ssn`, `card_number`) or when they
  are card-length outside timestamp fields. Everything else goes to the
  model. The rules live in
  `agnost_pii.fields` (Python) and `fieldRule` (JavaScript), and behave
  identically in both.
- **Repetition.** Once a value is detected, every other exact occurrence of
  it in the same text is redacted too (full names, emails, phones, addresses,
  birth dates, ID numbers). Without this, very repetitive inputs such as
  retries, repeated log lines and replayed chat history lose detections on
  later copies.
- **OpenTelemetry.** `PIIRedactingSpanProcessor(next_processor=...)` queues
  spans and redacts them on a background thread before handing them to the
  wrapped processor, so ending a span never blocks the application. It
  redacts span attributes, event attributes and status messages; structural
  attributes (`gen_ai.usage.*`, `http.status_code`, `service.*`, …) are
  allowlisted. It fails closed: if redaction raises, or the queue is full,
  values are replaced with `[REDACTION_FAILED]` (or the span is dropped, if
  configured), never exported raw. Recursion depth on nested JSON is capped.
- **Supply chain.** Each release pins one model revision on Hugging Face and
  ships SHA-256 checksums for every model file, verified before use.
  `agnost-pii download DIR` prepares an offline copy.
- **Pseudonymization.** See [`PSEUDONYMIZATION.md`](PSEUDONYMIZATION.md).
- **JavaScript.** A native TypeScript port running the same ONNX export. On
  sampled benchmark documents it produces spans identical to the Python
  package's.

## Training data

Roughly 117k documents. Sources:

- Original synthetic agent traces, chat, logs and hard negatives, generated
  and labelled in-house.
- Real agent traces from public agent benchmarks and public GitHub Copilot
  agent logs (CC-BY-4.0), labelled in-house; held-out repositories and task
  families are used only for evaluation.
- Relabelled text from `nvidia/Nemotron-PII` and two Gretel PII datasets.

Training data was deduplicated against the evaluation set (exact hash plus
MinHash). No `ai4privacy` data is used. Sources and licenses:
[`../THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md).

## Benchmark

The eval set has 1,400 documents across six sources:

| Source | Docs | Notes |
|---|---|---|
| `agent_traces` | 300 | tool calls, SQL results, HTTP logs, stack traces, `.env` files, voice transcripts; written for this project, included in `benchmark/data/` |
| `pii_trace` | 300 | multi-turn chat, [PII-TRACE](https://huggingface.co/datasets/perplexity-ai/PII-TRACE) |
| `nemotron` | 300 | [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) test split |
| `gretel_finance` | 250 | [Gretel finance](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) test split |
| `spy_legal`, `spy_medical` | 125 + 125 | [SPY](https://huggingface.co/datasets/mks-logic/SPY) |

Scoring is character-level and label-agnostic: what counts is which
characters get masked, not which category label they get.

- **Recall:** the share of PII characters masked.
- **Precision:** the share of masked characters that were PII. Characters
  gold-labelled as out-of-scope (cities, companies, generic dates) count
  as neither right nor wrong.
- **F2:** weights recall above precision.

The headline number is the macro average over datasets. **F2 (clean)** leaves
out datasets from a model's own training-data family; for Agnost PII that's
`nemotron` and `gretel_finance`. The scorer, runner and model adapters are in
[`../benchmark/`](../benchmark/).

| # | Redactor | Recall | Precision | F2 | F2 (clean) | F2 (agent_traces) |
|---|---|---|---|---|---|---|
| 1 | Claude Haiku 5.5 (reference) | 96% | 75% | 0.88 | 0.88 | 1.00 |
| 2 | Claude Opus 5.5 (reference) | 95% | 75% | 0.87 | 0.87 | 1.00 |
| 3 | Agnost PII | 96% | 78% | 0.89 | 0.86 | 0.99 |
| 4 | OpenMed PII SuperClinical 434M | 91% | 62% | 0.80 | 0.80 | 0.77 |
| 5 | NVIDIA GLiNER-PII | 88% | 63% | 0.79 | 0.79 | 0.75 |
| 6 | OpenAI Privacy Filter | 88% | 59% | 0.77 | 0.77 | 0.71 |
| 7 | OpenMed privacy-filter-multilingual-v2 | 93% | 60% | 0.81 | 0.77 | 0.69 |
| 8 | OpenMed privacy-filter-nemotron-v2 | 91% | 61% | 0.80 | 0.76 | 0.69 |
| 9 | DeBERTa-v3 ai4privacy (Isotonic) | 93% | 49% | 0.75 | 0.75 | 0.72 |
| 10 | GLiNER2-PII (Fastino) | 80% | 68% | 0.74 | 0.74 | 0.80 |
| 11 | Knowledgator GLiNER-PII large | 80% | 65% | 0.74 | 0.74 | 0.77 |
| 12 | Rampart (model only) | 72% | 72% | 0.69 | 0.69 | 0.67 |
| 13 | urchade gliner_multi_pii-v1 | 78% | 54% | 0.68 | 0.68 | 0.71 |
| 14 | Piiranha v1 | 62% | 75% | 0.63 | 0.63 | 0.59 |
| 15 | Presidio (default, spaCy lg) | 69% | 50% | 0.61 | 0.61 | 0.54 |
| 16 | Rampart (rules + model, as shipped) | 70% | 37% | 0.58 | 0.58 | 0.62 |
| 17 | Regex baseline | 45% | 59% | 0.45 | 0.45 | 0.66 |

Per-dataset F2 for Agnost PII: agent_traces 0.994, nemotron 0.990,
pii_trace 0.930, gretel_finance 0.917, spy_medical 0.786, spy_legal 0.745.
Claude Haiku 5.5, for comparison: 0.997, 0.946, 0.925, 0.872, 0.778, 0.737.

**Real agent traces.** A separate held-out set of real traffic: 563 agent
runs from public agent benchmarks (AppWorld, τ²-bench retail/telecom/airline,
SWE-bench) and 1,649 fragments of public GitHub Copilot agent logs, labelled
under [`POLICY.md`](POLICY.md) and split by repository and task family so no
source appears in both training and evaluation. F2 0.96, recall 96%,
precision 97%; 38 of 1,956 PII-free documents get a false positive.

`pii_trace` labels every link and every date as PII. This policy redacts only
personal profile links and birth dates, so part of that dataset's gap is
deliberate.

**Latency.** On a laptop CPU, PyTorch fp32 (the default) takes about
20 ms per 1k characters; on a laptop GPU, about 6 ms. The mixed-int8 ONNX
export is smaller (51 MB) but no faster on CPU. Latencies for the other
redactors in the README table were measured on different hardware, so treat
the comparison as approximate.

## Known limitations

- **English-first.** On a small multilingual agent-trace stress set (German,
  French, Spanish, Portuguese, Japanese, Hindi; 42 documents), F2 is 0.97,
  against 0.99 on English agent traces. Spoken-digit phone detection only
  understands English number words.
- **Real GitHub Copilot agent logs are the hardest source** (F2 0.47,
  recall 48%, precision 44%). Most PII there is usernames and handles, where
  telling a person apart from a project or organisation is often ambiguous.
- **Dates.** Only birth dates and dates of a person's private events are
  redacted. Datasets that label every date as PII (for example `pii_trace`)
  will show lower recall on dates.
- **Addresses** with unusual unit markers (`½`, `Apt 4'B`) are sometimes
  split into two spans.
- **Spelled-out emails** (`jane dot doe at example dot com`) and
  surname-first names (`Doe, Jane`) are sometimes missed.
- **Brand and assistant names** at the start of a sentence ("Claude is…",
  "Alexa can…") are occasionally redacted as names when there's no other
  context.
- **PEM private keys** have no default validator. The model alone detects
  them.
- **Quantized ONNX.** `model_int8.onnx` (naive int8) loses substantial
  recall. `model_int8_mixed.onnx` keeps most of the quality but misses more
  on short inputs and can emit occasional single-character `SECRET` false
  positives. The default fp32 path has neither problem.
