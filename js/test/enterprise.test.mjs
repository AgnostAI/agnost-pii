import { test } from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import {
  Redactor,
  PseudonymizingRedactor,
  generateVaultKey,
  rotateKey,
  downloadModel,
  MODEL_SHA256,
  HF_MODEL_REVISION,
} from "../dist/index.js";
import { cacheDir } from "../dist/modelCache.js";
import { PIIRedactingSpanProcessor } from "../dist/otel/spanProcessor.js";
import { BasicTracerProvider, InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";

const execFileP = promisify(execFile);
const here = path.dirname(fileURLToPath(import.meta.url));
const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "agnost-pii-test-"));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const sha256 = (file) => crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");

const redactor = new Redactor({
  keepFields: ["custom.*"],
  redactFields: { "*.account_ref": "ID_NUMBER", order_id: "ID_NUMBER" },
  allowTerms: ["Sarah Connor"],
  denyTerms: { "Project Falcon": "SECRET" },
});
await redactor.init();
const MODEL_DIR = cacheDir(); // populated and verified by the init above

// --- OTel: overflow, stats, fail-closed -------------------------------------

function slowRedactor(delayMs, fail = false) {
  return {
    init: async () => {},
    redact: async (text) => {
      await sleep(delayMs);
      if (fail) throw new Error("boom");
      const spans = text.includes("john@example.com") ? [[0, 1, "EMAIL"]] : [];
      return { redactedText: text.replaceAll("john@example.com", "[EMAIL_1]"), spans };
    },
  };
}

async function runSpans(processor, n) {
  const provider = new BasicTracerProvider();
  provider.addSpanProcessor(processor);
  for (let i = 0; i < n; i++) {
    const span = provider.getTracer("t").startSpan(`s${i}`);
    span.setAttribute("gen_ai.prompt", "write to john@example.com");
    span.setAttribute("gen_ai.usage.input_tokens", 12);
    span.setAttribute("retries", 3);
    span.setStatus({ code: 2, message: "failed for john@example.com" });
    span.end();
  }
  await processor.forceFlush();
}

test("overflow mask: spans beyond the queue are masked, never raw", async () => {
  const exporter = new InMemorySpanExporter();
  const p = await PIIRedactingSpanProcessor.create({
    next: new SimpleSpanProcessor(exporter), redactor: slowRedactor(50), maxQueueSize: 2,
  });
  await runSpans(p, 5);
  const spans = exporter.getFinishedSpans();
  assert.equal(spans.length, 5);
  for (const s of spans) {
    assert.ok(!JSON.stringify(s.attributes).includes("john@example.com"));
    assert.ok(!s.status.message.includes("john@example.com"));
    assert.equal(s.attributes["gen_ai.usage.input_tokens"], 12);
    assert.equal(s.attributes.retries, 3);
  }
  assert.equal(spans.filter((s) => s.attributes["gen_ai.prompt"] === "[REDACTION_FAILED]").length, 3);
  const st = p.stats();
  assert.equal(st.spansProcessed, 5);
  assert.equal(st.overflowMasked, 3);
  assert.equal(st.spansWithRedactions, 2);
  assert.equal(st.redactionsByCategory.EMAIL, 4); // attribute + status message, 2 spans
  assert.equal(st.queueDepth, 0);
  assert.ok(st.latencyMs.max >= st.latencyMs.p50 && st.latencyMs.p50 > 0);
});

test("overflow drop: spans beyond the queue are discarded", async () => {
  const exporter = new InMemorySpanExporter();
  const p = await PIIRedactingSpanProcessor.create({
    next: new SimpleSpanProcessor(exporter), redactor: slowRedactor(50), maxQueueSize: 2, onOverflow: "drop",
  });
  await runSpans(p, 5);
  assert.equal(exporter.getFinishedSpans().length, 2);
  assert.equal(p.stats().overflowDropped, 3);
});

test("redaction failure masks strings and counts a failure", async () => {
  const exporter = new InMemorySpanExporter();
  const p = await PIIRedactingSpanProcessor.create({ next: new SimpleSpanProcessor(exporter), redactor: slowRedactor(1, true) });
  await runSpans(p, 1);
  const [s] = exporter.getFinishedSpans();
  assert.equal(s.attributes["gen_ai.prompt"], "[REDACTION_FAILED]");
  assert.equal(s.attributes.retries, 3);
  assert.equal(s.status.message, "[REDACTION_FAILED]");
  assert.equal(p.stats().failures, 1);
});

// --- Field and term options --------------------------------------------------

test("keepFields keeps values unless a validator fires", async () => {
  assert.equal((await redactor.redact("ref Marcus Webb 77", undefined, false, "custom.ref")).redactedText, "ref Marcus Webb 77");
  assert.equal((await redactor.redact("jane@acme.com", undefined, false, "custom.note")).redactedText, "[EMAIL_1]");
});

test("redactFields forces whole-value redaction and beats built-in rules", async () => {
  assert.equal((await redactor.redact("AR-99812", undefined, false, "billing.account_ref")).redactedText, "[ID_1]");
  assert.equal((await redactor.redact("W3916020", undefined, false, "order_id")).redactedText, "[ID_1]");
  const plain = new Redactor();
  assert.equal((await plain.redact("W3916020", undefined, false, "order_id")).redactedText, "W3916020");
});

test("allowTerms and denyTerms", async () => {
  assert.equal((await redactor.redact("Book for Sarah Connor.")).redactedText, "Book for Sarah Connor.");
  assert.equal((await redactor.redact("Status of project falcon is green")).redactedText, "Status of [SECRET_1] is green");
  assert.equal((await redactor.redact("Project Falconry starts")).redactedText.includes("[SECRET"), false);
});

test("options apply in redactValue and the OTel processor", async () => {
  const out = await redactor.redactValue({ custom: { ref: "Marcus Webb" }, note: "Project Falcon" });
  assert.equal(out.custom.ref, "Marcus Webb");
  assert.equal(out.note, "[SECRET_1]");

  const exporter = new InMemorySpanExporter();
  const p = await PIIRedactingSpanProcessor.create({ next: new SimpleSpanProcessor(exporter), redactor });
  const provider = new BasicTracerProvider();
  provider.addSpanProcessor(p);
  const span = provider.getTracer("t").startSpan("x");
  span.setAttribute("custom.ref", "Marcus Webb");
  span.setAttribute("order_id", "W3916020");
  span.end();
  await p.forceFlush();
  const [s] = exporter.getFinishedSpans();
  assert.equal(s.attributes["custom.ref"], "Marcus Webb");
  assert.equal(s.attributes.order_id, "[ID_1]");
});

// --- Supply chain --------------------------------------------------------------

test("tampered model files are rejected", async () => {
  const dir = tmp();
  for (const f of ["model.onnx", "model.onnx.data", "thresholds.json"]) fs.symlinkSync(path.join(MODEL_DIR, f), path.join(dir, f));
  fs.writeFileSync(path.join(dir, "tokenizer.json"), fs.readFileSync(path.join(MODEL_DIR, "tokenizer.json"), "utf-8") + " ");
  await assert.rejects(new Redactor({ onnxDir: dir }).init(), /Checksum mismatch/);
  fs.rmSync(dir, { recursive: true, force: true });
});

/** Local stand-in for the Hugging Face resolve endpoint, serving the cache. */
async function mirror({ corrupt = null } = {}) {
  const server = http.createServer((req, res) => {
    const prefix = `/AgnostAI/agnost-pii/resolve/${HF_MODEL_REVISION}/`;
    if (!req.url.startsWith(prefix)) return res.writeHead(404).end();
    const name = path.basename(req.url.slice(prefix.length));
    const file = path.join(MODEL_DIR, name);
    if (!fs.existsSync(file)) return res.writeHead(404).end();
    res.writeHead(200);
    if (name === corrupt) return res.end(Buffer.concat([fs.readFileSync(file), Buffer.from("x")]));
    fs.createReadStream(file).pipe(res);
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  return { server, url: `http://127.0.0.1:${server.address().port}` };
}

test("a corrupted download is rejected and nothing is left behind", async () => {
  const { server, url } = await mirror({ corrupt: "tokenizer.json" });
  const dir = tmp();
  process.env.AGNOST_PII_HF_ENDPOINT = url;
  try {
    await assert.rejects(downloadModel(dir), /Checksum mismatch/);
    assert.ok(!fs.existsSync(path.join(dir, "tokenizer.json")));
    assert.ok(!fs.existsSync(path.join(dir, "tokenizer.json.part")));
  } finally {
    delete process.env.AGNOST_PII_HF_ENDPOINT;
    server.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("CLI downloads verified files usable offline", async () => {
  const { server, url } = await mirror();
  const dir = tmp();
  try {
    const { stdout } = await execFileP(process.execPath, [path.join(here, "../dist/cli.js"), "download", dir], {
      env: { ...process.env, AGNOST_PII_HF_ENDPOINT: url },
    });
    assert.match(stdout, /verified in/);
    for (const f of ["model.onnx", "model.onnx.data", "tokenizer.json", "thresholds.json"]) {
      assert.equal(sha256(path.join(dir, f)), MODEL_SHA256[f]);
    }
    const offline = new Redactor({ onnxDir: dir });
    assert.equal((await offline.redact("Email john@example.com")).redactedText, "Email [EMAIL_1]");
  } finally {
    server.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// --- Vault ---------------------------------------------------------------------

test("vault files are owner-only and keys rotate", async () => {
  const dir = tmp();
  const vaultPath = path.join(dir, "vault.jsonl");
  const key = generateVaultKey();
  const pseudo = new PseudonymizingRedactor(key, vaultPath, { baseRedactor: redactor });
  const { spans } = await pseudo.redact("Email john@example.com", "s1");
  assert.equal(fs.statSync(vaultPath).mode & 0o777, 0o600);

  const newKey = generateVaultKey();
  assert.equal(rotateKey(vaultPath, key, newKey), 1);
  assert.equal(fs.statSync(vaultPath).mode & 0o777, 0o600);
  assert.equal(PseudonymizingRedactor.reveal(spans[0].token, newKey, vaultPath).value, "john@example.com");
  assert.throws(() => PseudonymizingRedactor.reveal(spans[0].token, key, vaultPath), /could not decrypt/);
  assert.equal(PseudonymizingRedactor.deleteSubject("s1", newKey, vaultPath), 1);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("custom vault backend", async () => {
  const rows = new Map();
  const backend = {
    store: async (token, value, cat, sessionId) => void rows.set(token, { value, cat, session_id: sessionId }),
    get: async (token) => rows.get(token) ?? null,
    deleteBySession: async (sessionId) => {
      let n = 0;
      for (const [t, r] of rows) if (r.session_id === sessionId && rows.delete(t)) n++;
      return n;
    },
  };
  const pseudo = new PseudonymizingRedactor(generateVaultKey(), null, { baseRedactor: redactor, vault: backend });
  const { spans } = await pseudo.redact("Email john@example.com", "s1");
  assert.equal((await pseudo.revealToken(spans[0].token)).value, "john@example.com");
  assert.equal(await pseudo.forget("s1"), 1);
  await assert.rejects(pseudo.revealToken(spans[0].token), /no vault record/);
});
