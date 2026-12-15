# agnost-pii

Redact PII from text, JSON and OpenTelemetry spans in Node.js, using a
small local model plus deterministic validators. Your data never leaves
your machine.

Same model and detection logic as the Python package
([`pip install agnost-pii`](https://pypi.org/project/agnost-pii/)), tested
span-for-span against it.

**Website, docs and live demo: [pii.agnost.ai](https://pii.agnost.ai)** ·
[Docs](https://pii.agnost.ai/docs/) · [Benchmark](https://pii.agnost.ai/benchmark/) ·
[Source on GitHub](https://github.com/AgnostAI/agnost-pii) ·
[Model on Hugging Face](https://huggingface.co/AgnostAI/agnost-pii)

## Install

```bash
npm install agnost-pii
```

Requires Node.js 18+. ESM only (`import`, not `require`). On first use the model (~130MB) is downloaded from
Hugging Face into `~/.cache/agnost-pii/` and reused after that. No account
or token needed. To use a local copy instead, pass `onnxDir` or set
`AGNOST_PII_ONNX_DIR`.

## Redact text

```ts
import { Redactor } from "agnost-pii";

const redactor = new Redactor();
await redactor.init(); // loads the model once

const { redactedText, spans } = await redactor.redact(
  "Email john@example.com or call 555-0100."
);
// redactedText: "Email [EMAIL_1] or call [PHONE_1]."
// spans:        [[6, 22, "EMAIL"], [31, 39, "PHONE"]]   (start, end, category)
```

Categories: `NAME`, `EMAIL`, `PHONE`, `ADDRESS`, `ID_NUMBER`, `SECRET`,
`ONLINE_ID`, `DOB`. For per-span confidence, call
`redactor.redact(text, "[{cat}_{n}]", true)`.

## Redact chat messages and tool calls

`redactValue` walks objects, arrays and JSON-encoded strings (such as
tool-call `arguments`). Numbering is shared across the whole value, so the
same person gets the same placeholder everywhere. Field names are used as
context: system IDs and metrics (`tool_call_id`, `response_id`,
`tokens.input`) are kept, and person fields (`user_id`, `email`) are redacted
in full. For a single value: `redactor.redact("u_8812", undefined, false, "user_id")`.

```ts
const messages = [
  { role: "user", content: "Book a table for Sarah Connor, phone 415-555-0199." },
  {
    role: "assistant",
    tool_calls: [{
      type: "function",
      function: {
        name: "book_table",
        arguments: JSON.stringify({ name: "Sarah Connor", phone: "415-555-0199" }),
      },
    }],
  },
];

const redacted = await redactor.redactValue(messages);
// [
//   { role: "user", content: "Book a table for [NAME_1], phone [PHONE_1]." },
//   { role: "assistant", tool_calls: [{ type: "function", function: {
//       name: "book_table", arguments: '{"name":"[NAME_1]","phone":"[PHONE_1]"}' } }] }
// ]
```

## Reversible pseudonymization

Replaces PII with realistic fake values that stay consistent within a
session, and stores the originals in an encrypted local vault.

```ts
import { PseudonymizingRedactor, generateVaultKey } from "agnost-pii";

const key = generateVaultKey(); // keep this secret; losing it is unrecoverable
const pseudo = new PseudonymizingRedactor(key, "./pii_vault.jsonl");
await pseudo.init();

const { pseudonymizedText, spans } = await pseudo.redact(
  "Hi, I'm Jane Doe (jane.doe@acme.com).",
  "trace-abc123"
);
// pseudonymizedText: "Hi, I'm Sorin I. Lindqvist (xaahscw@bramblewood.invalid)."

const original = PseudonymizingRedactor.reveal(spans[0].token, key, "./pii_vault.jsonl");
// original.value: "Jane Doe"
```

Fake values depend on the key, so yours will differ. Anyone holding the key
and vault file can recover every original value.

## OpenTelemetry

`PIIRedactingSpanProcessor` wraps the processor that exports your spans.
Spans are passed on only after their attributes, event attributes and status
message are redacted, so none of those reach the exporter unredacted.

```bash
npm install @opentelemetry/api @opentelemetry/sdk-trace-base
```

```ts
import { BasicTracerProvider, BatchSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { PIIRedactingSpanProcessor } from "agnost-pii/otel";

const provider = new BasicTracerProvider({
  spanProcessors: [
    await PIIRedactingSpanProcessor.create({ next: new BatchSpanProcessor(exporter) }),
  ],
});
```

Works with `@opentelemetry/sdk-trace-base` 1.30+ and 2.x.

- Structural attributes (`gen_ai.usage.*`, model names, `http.status_code`,
  `service.*`, ...) are left as is.
- `redactSpanName: true` also redacts span names (off by default).
- `mode: "pseudonymize"` with `redactor: new PseudonymizingRedactor(...)`
  uses the span's trace id as the session id.
- If redaction of a span fails, its attribute values are replaced with
  `[REDACTION_FAILED]` rather than exported raw.
- If more than `maxQueueSize` (2048) spans are waiting, new ones are masked
  the same way and forwarded (`onOverflow: "mask"`), or dropped
  (`onOverflow: "drop"`).
- `processor.stats()` returns spans processed, redactions by category,
  failures, overflow counts, queue depth and latency.

## Production deployment

```ts
new Redactor({
  keepFields: ["order.ref", "custom.*"],    // never redact these fields
  redactFields: { "crm.contact": "NAME" },  // always redact these fields in full
  allowTerms: ["Agnost", "Acme Support"],   // never redact these terms
  denyTerms: { "Project Falcon": "SECRET" }, // always redact these terms
});
```

A value that a deterministic check flags (a card number, email, JWT or API
key) is redacted even inside a kept field.

**Offline and air-gapped installs.** `npx agnost-pii download ./agnost-pii-model`
fetches the model once. Then set `AGNOST_PII_ONNX_DIR=./agnost-pii-model` (or
pass `onnxDir`) and no network access is needed. To use an internal mirror,
set `AGNOST_PII_HF_ENDPOINT`.

**Integrity.** Each release is pinned to one model revision, and every model
file is checked against a SHA-256 checksum shipped in the package before use.

**Vaults.** `rotateKey(vaultPath, oldKey, newKey)` re-encrypts a vault, and
`PseudonymizingRedactor` accepts your own `vault` backend (for example a
KMS-encrypted database).

## Model files

`model.onnx` (fp32, default) matches the Python package's output.
`new Redactor({ onnxFile: "model_int8_mixed.onnx" })` loads a smaller int8
model (51MB) that misses more PII; evaluate it on your own data first.

## Known limitations

- English-first. Other languages work but with lower recall.
- Character offsets are UTF-16 indices (standard for JS strings), so they
  differ from the Python package's offsets after emoji and other
  astral-plane characters.
- Inference runs one input at a time on CPU, at roughly 20 ms per 1k
  characters. Very large attributes (hundreds of KB) take seconds.
- Pseudonymized fake values differ from the Python package's for the same
  input. Vault files are compatible between the two.

## License

MIT, © Agnost Tech Inc.
