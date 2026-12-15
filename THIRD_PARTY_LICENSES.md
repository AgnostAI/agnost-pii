# Third-party licenses

This project's code and fine-tuned weights are MIT licensed (see `LICENSE`).
Third-party material below remains under its own license.

## Base model

| Model | Use | License |
|---|---|---|
| [`jhu-clsp/ettin-encoder-32m`](https://huggingface.co/jhu-clsp/ettin-encoder-32m) | fine-tuned to produce Agnost PII | MIT |

## Training data

| Source | License |
|---|---|
| [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII) | CC-BY-4.0 |
| [`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) | Apache-2.0 |
| [`gretelai/gretel-pii-masking-en-v1`](https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1) | Apache-2.0 |
| [`Exgentic/agent-llm-traces`](https://huggingface.co/datasets/Exgentic/agent-llm-traces) (relabelled in-house) | CDLA-Permissive-2.0 |
| [`risenlab/agentlogs`](https://huggingface.co/datasets/risenlab/agentlogs) (relabelled in-house) | CC-BY-4.0 |
| Original synthetic data, generated and labelled in-house | MIT (ours) |

No `ai4privacy` data is used for training or in the published benchmark.

## Benchmark data (scored against, not redistributed)

| Source | License |
|---|---|
| [`perplexity-ai/PII-TRACE`](https://huggingface.co/datasets/perplexity-ai/PII-TRACE) | MIT |
| [`mks-logic/SPY`](https://huggingface.co/datasets/mks-logic/SPY) | CC-BY-4.0 |
| `nvidia/Nemotron-PII`, Gretel datasets (test splits) | as above |
| `benchmark/data/agent_traces.jsonl` | MIT (ours) |
| Held-out parts of `Exgentic/agent-llm-traces` and `risenlab/agentlogs` | as above |

## Benchmarked models (not redistributed)

Competitor models are downloaded from their own repos when the benchmark
runs; none are vendored here. Two carry non-commercial licenses: Piiranha v1
(CC-BY-NC-ND-4.0) and `Isotonic/deberta-v3-base_finetuned_ai4privacy_v2`
(CC-BY-NC-4.0).

## Runtime dependencies

| Package | License |
|---|---|
| `torch` | BSD-3-Clause |
| `transformers`, `huggingface_hub` | Apache-2.0 |
| `cryptography` | Apache-2.0 / BSD-3-Clause |
| `numpy` | BSD-3-Clause |
| `onnxruntime` / `onnxruntime-node` (optional in Python) | MIT |
| `opentelemetry-*` (optional) | Apache-2.0 |

## Website (`site/`)

| Asset | License |
|---|---|
| `onnxruntime-web` (loaded from jsDelivr by the playground) | MIT |
| Geist and Geist Mono (`site/fonts/`), Vercel | SIL OFL 1.1 |
