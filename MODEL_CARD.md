---
license: mit
tags:
  - token-classification
  - pii-detection
  - pii-redaction
  - ner
  - privacy
  - agent-observability
  - opentelemetry
  - onnx
base_model: jhu-clsp/ettin-encoder-32m
datasets:
  - nvidia/Nemotron-PII
  - gretelai/synthetic_pii_finance_multilingual
  - gretelai/gretel-pii-masking-en-v1
  - Exgentic/agent-llm-traces
  - risenlab/agentlogs
language:
  - en
pipeline_tag: token-classification
library_name: transformers
---

# Agnost PII

A 32M-parameter PII redaction model for AI-agent and OpenTelemetry traces. It
finds names, emails, phone numbers, addresses, ID numbers, secrets, online
identifiers and birth dates in tool-call arguments, SQL results, stack traces,
`.env` dumps and transcripts. It runs on CPU, inside your own pipeline.

**Website, docs and live demo: [pii.agnost.ai](https://pii.agnost.ai)** ·
[Benchmark](https://pii.agnost.ai/benchmark/) · [Source on GitHub](https://github.com/AgnostAI/agnost-pii)

Agnost PII fine-tunes
[`jhu-clsp/ettin-encoder-32m`](https://huggingface.co/jhu-clsp/ettin-encoder-32m)
for BIOES token classification over eight categories. The `agnost-pii`
packages wrap it with sliding-window decoding, per-category thresholds,
deterministic validators (Luhn, IBAN, JWT, API-key prefixes, …),
JSON-aware redaction and an OpenTelemetry span processor.

## Quick start

```bash
pip install agnost-pii        # or: npm install agnost-pii
```

```python
from agnost_pii import Redactor

r = Redactor()  # downloads this model on first use
masked, spans = r.redact("Email john.smith@example.com or call 555-0100.")
# 'Email [EMAIL_1] or call [PHONE_1].'
# [(6, 28, 'EMAIL'), (37, 45, 'PHONE')]
```

Use the package rather than a bare `transformers` pipeline. The thresholds,
the decoding and the validator layer are a large part of the accuracy. To load
the raw weights anyway:

```python
from transformers import AutoTokenizer, AutoModelForTokenClassification
tok = AutoTokenizer.from_pretrained("AgnostAI/agnost-pii")
model = AutoModelForTokenClassification.from_pretrained("AgnostAI/agnost-pii")
```

Usage docs for
[Python](https://pypi.org/project/agnost-pii/) and
[JavaScript/TypeScript](https://www.npmjs.com/package/agnost-pii) cover JSON
redaction, OpenTelemetry and reversible pseudonymization.

## Files

| Path | Contents |
|---|---|
| `config.json`, `model.safetensors`, `tokenizer*.json` | PyTorch weights (default in Python) |
| `thresholds.json` | per-category confidence thresholds |
| `onnx/model.onnx` + `model.onnx.data` | fp32 ONNX (default in JavaScript) |
| `onnx/model_int8_mixed.onnx` | mixed-precision int8, 51 MB, small quality cost |
| `onnx/model_int8.onnx` | naive int8, not recommended |
| `docs/`, `benchmark/` | technical details, policy, scorer and agent-trace eval set |

## Benchmark

1,400 documents from six sources, scored character-level. **F2 (clean)**
leaves out datasets from a model's own training-data family.

| Redactor | Recall | Precision | F2 | F2 (clean) | F2 (agent traces) | Params |
|---|---|---|---|---|---|---|
| Claude Haiku 5.5 (reference) | 96% | 75% | 0.88 | 0.88 | 1.00 | — |
| Claude Opus 5.5 (reference) | 95% | 75% | 0.87 | 0.87 | 1.00 | — |
| **Agnost PII** | **96%** | **78%** | **0.89** | **0.86** | **0.99** | **32M** |
| OpenMed PII SuperClinical 434M | 91% | 62% | 0.80 | 0.80 | 0.77 | 434M |
| NVIDIA GLiNER-PII | 88% | 63% | 0.79 | 0.79 | 0.75 | ~460M |
| OpenAI Privacy Filter | 88% | 59% | 0.77 | 0.77 | 0.71 | — |
| GLiNER2-PII (Fastino) | 80% | 68% | 0.74 | 0.74 | 0.80 | — |
| Presidio (spaCy lg) | 69% | 50% | 0.61 | 0.61 | 0.54 | — |

On held-out real agent traces (agent runs from public agent benchmarks and
real GitHub Copilot agent logs, labelled under our policy), F2 is 0.96 with
97% precision.

The full table has 17 redactors and is in
[`docs/TECHNICAL.md`](docs/TECHNICAL.md#benchmark), with methodology and
per-dataset results.

Latency: about 20 ms per 1k characters on a laptop CPU (PyTorch fp32), and
about 6 ms on a laptop GPU.

## Intended use

Redacting PII from agent traces, LLM prompts and completions, tool calls and
logs before they reach an observability or analytics backend.

Not validated as the only control in regulated clinical or legal redaction
workflows. Not validated for non-English traffic at the same quality bar as
English.

## Limitations

- English-first. On a small multilingual agent-trace stress set (German,
  French, Spanish, Portuguese, Japanese, Hindi), F2 is 0.97, against 0.99 on
  English agent traces.
- Only birth dates and dates of private events are redacted, not every date.
- Addresses with unusual unit markers are occasionally split into two spans.
- Brand and assistant names at the start of a sentence ("Claude is…") are
  occasionally flagged as names.
- The quantized ONNX files trade some recall for size. The fp32 default does
  not.

## Training data

Roughly 117k documents. Sources:

- Original synthetic agent traces, chat, logs and hard negatives, generated
  and labelled in-house.
- Real agent traces from public agent benchmarks and public GitHub Copilot
  agent logs (CC-BY-4.0), labelled in-house. Held-out repositories and task
  families are kept for evaluation.
- Relabelled text from Nemotron-PII (CC-BY-4.0) and two Gretel PII datasets
  (Apache-2.0).

Training data was deduplicated against the evaluation set. No `ai4privacy`
data is used. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

## License

MIT, © Agnost Tech Inc. Third-party data keeps its own license.
