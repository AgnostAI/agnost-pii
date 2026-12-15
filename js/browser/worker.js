// Web Worker entry for the site's playground: the real agnost-pii Redactor
// (bundled from js/src) running on onnxruntime-web. Built into
// site/playground-worker.js by scripts/build-site.mjs.
//
// Messages in:  { type: "probe", model } | { type: "load", model } | { type: "redact", id, text }
// Messages out: { type: "probe", cached } | { type: "progress", loaded, total }
//               | { type: "ready", ms, cached } | { type: "result", id, ... } | { type: "error", id?, message }
import { Redactor, PLACEHOLDER_CAT } from "../src/redactor.ts";
import { shouldScanNumber } from "../src/fields.ts";
import { HF_MODEL_REVISION, MODEL_SHA256 } from "../src/modelCache.ts";
import { putFile } from "./fs.js";
import { MODEL_DIR } from "./modelCache.js";

// The tokenizer only needs Buffer.from(str, "utf-8") as an iterable of bytes.
globalThis.Buffer ??= { from: (s) => new TextEncoder().encode(s) };

const BASE = `https://huggingface.co/AgnostAI/agnost-pii/resolve/${HF_MODEL_REVISION}`;
const CACHE_NAME = `agnost-pii-${HF_MODEL_REVISION.slice(0, 12)}`;
const ROOT_FILES = new Set(["tokenizer.json", "thresholds.json"]);
const SIZES = {
  "tokenizer.json": 3583228,
  "thresholds.json": 208,
  "model.onnx": 1231828,
  "model.onnx.data": 128174592,
};
// Only the fp32 export: onnxruntime-web's int8 WebAssembly kernels give
// noticeably different (worse) spans for model_int8_mixed.onnx than
// onnxruntime-node does, while fp32 matches the npm package exactly.
const MODELS = {
  "model.onnx": ["tokenizer.json", "thresholds.json", "model.onnx", "model.onnx.data"],
};

const urlFor = (name) => `${BASE}/${ROOT_FILES.has(name) ? name : `onnx/${name}`}`;
const openCache = () => ("caches" in self ? caches.open(CACHE_NAME).catch(() => null) : Promise.resolve(null));

async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function readBody(res, onBytes) {
  const reader = res.body.getReader();
  const chunks = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.length;
    onBytes(value.length);
  }
  const out = new Uint8Array(size);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

/** Fetch one model file (from the Cache API if present), check its pinned
 * SHA-256, and store a verified copy in the cache. */
async function fetchVerified(name, cache, onBytes) {
  const url = urlFor(name);
  let res = cache ? await cache.match(url) : undefined;
  const fromCache = !!res;
  if (!res) {
    res = await fetch(url);
    if (!res.ok) throw new Error(`Download failed for ${name}: ${res.status} ${res.statusText}`);
  }
  const bytes = await readBody(res, onBytes);
  const expected = MODEL_SHA256[name];
  if (expected && (await sha256Hex(bytes)) !== expected) {
    if (fromCache) await cache.delete(url);
    throw new Error(`Checksum mismatch for ${name}. Reload the page to download it again.`);
  }
  if (!fromCache && cache) {
    try {
      await cache.put(url, new Response(bytes));
    } catch {
      // Over quota or private mode: works, just downloads again next visit.
    }
  }
  return { bytes, fromCache };
}

let redactor = null;
let loading = null; // { model, promise } for the current or last load

async function load(model) {
  const files = MODELS[model];
  if (!files) throw new Error(`Unknown model ${model}`);
  const cache = await openCache();
  const total = files.reduce((n, f) => n + SIZES[f], 0);
  let loaded = 0;
  let lastPost = 0;
  const onBytes = (n) => {
    loaded += n;
    const now = performance.now();
    if (now - lastPost > 80) {
      lastPost = now;
      postMessage({ type: "progress", loaded, total });
    }
  };
  const t0 = performance.now();
  const results = await Promise.all(files.map((f) => fetchVerified(f, cache, onBytes)));
  postMessage({ type: "progress", loaded: total, total });
  files.forEach((f, i) => putFile(`${MODEL_DIR}/${f}`, results[i].bytes));
  const r = new Redactor({ onnxFile: model });
  await r.init();
  await r.redact("warm up"); // first run allocates; keep it out of the first visible timing
  redactor = r;
  return { ms: Math.round(performance.now() - t0), cached: results.every((x) => x.fromCache) };
}

/** Placeholder numbering as Redactor.applySpans does it: one number per
 * (category, value), counted per category, shared across a whole input. */
function numberer() {
  const counters = {};
  const seen = {};
  return (cat, value) => {
    const disp = PLACEHOLDER_CAT[cat] ?? cat;
    const key = `${disp}\u0000${value}`;
    if (!(key in seen)) {
      counters[disp] = (counters[disp] ?? 0) + 1;
      seen[key] = counters[disp];
    }
    return `[${disp}_${seen[key]}]`;
  };
}

/** Split text into plain and redacted segments; joined, the placeholders give
 * exactly Redactor.redact's redactedText. */
function segments(text, spans, ph = numberer()) {
  const out = [];
  let last = 0;
  for (const [s, e, cat, score] of spans) {
    if (s > last) out.push({ t: text.slice(last, s) });
    out.push({ t: text.slice(s, e), cat, ph: ph(cat, text.slice(s, e)), score, s, e });
    last = e;
  }
  if (last < text.length) out.push({ t: text.slice(last) });
  return out;
}

function parseJsonInput(text) {
  const t = text.trim();
  if (!(t.startsWith("{") || t.startsWith("["))) return undefined;
  try {
    const v = JSON.parse(t);
    return v !== null && typeof v === "object" ? v : undefined;
  } catch {
    return undefined;
  }
}

/** Redactor.redactValue, re-walked here so each placeholder can be mapped back
 * to the value it replaced. Mirrors redactValueRec step for step; the result
 * is checked against redactValue itself, and the mapping is dropped if they
 * ever differ. */
async function redactJson(value) {
  const ph = numberer();
  const originals = {}; // placeholder -> { t, cat, score }
  const rec = async (v, key, parent) => {
    if (typeof v === "string") {
      const st = v.trim();
      let decoded = null;
      if (st.startsWith("{") || st.startsWith("[")) {
        try {
          decoded = JSON.parse(v);
        } catch {
          decoded = null;
        }
      }
      if (decoded !== null && typeof decoded === "object") return JSON.stringify(await rec(decoded, key, parent));
      const segs = segments(v, await redactor.detect(v, key, parent), ph);
      for (const g of segs) if (g.ph && !originals[g.ph]) originals[g.ph] = { t: g.t, cat: g.cat, score: g.score };
      return segs.map((g) => g.ph ?? g.t).join("");
    }
    if (Array.isArray(v)) {
      const out = [];
      for (const x of v) out.push(await rec(x, key, parent));
      return out;
    }
    if (v !== null && typeof v === "object") {
      const out = {};
      for (const [k, x] of Object.entries(v)) out[k] = await rec(x, k, key);
      return out;
    }
    if (shouldScanNumber(key, v, parent)) {
      const text = BigInt(v).toString();
      const out = await rec(text, key, parent);
      return out === text ? v : out;
    }
    return v;
  };
  const mine = JSON.stringify(await rec(value, null, null), null, 2);
  const reference = JSON.stringify(await redactor.redactValue(value), null, 2);
  return { output: reference, originals: mine === reference ? originals : {} };
}

async function redact(text) {
  const t0 = performance.now();
  const json = parseJsonInput(text);
  if (json !== undefined) {
    const { output, originals } = await redactJson(json);
    return { kind: "json", output, originals, ms: performance.now() - t0 };
  }
  const { spans } = await redactor.redact(text, "[{cat}_{n}]", true);
  return { kind: "text", segments: segments(text, spans), ms: performance.now() - t0 };
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "probe") {
      const cache = await openCache();
      const files = MODELS[data.model] ?? [];
      const hits = cache ? await Promise.all(files.map((f) => cache.match(urlFor(f)))) : [];
      postMessage({ type: "probe", cached: hits.length > 0 && hits.every(Boolean) });
    } else if (data.type === "load") {
      if (loading?.model !== data.model) loading = { model: data.model, promise: load(data.model) };
      const info = await loading.promise;
      postMessage({ type: "ready", model: data.model, ...info });
    } else if (data.type === "redact") {
      if (!redactor) throw new Error("Model not loaded");
      postMessage({ type: "result", id: data.id, ...(await redact(data.text)) });
    }
  } catch (err) {
    if (data.type === "load") loading = null;
    postMessage({ type: "error", id: data.id, op: data.type, message: String(err?.message ?? err) });
  }
};
