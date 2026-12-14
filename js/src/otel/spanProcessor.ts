/** PIIRedactingSpanProcessor: an OpenTelemetry `SpanProcessor` that redacts
 * PII from span attributes and event attributes, then hands the span to the
 * processor you wrap (your exporter's processor). Spans only reach `next`
 * after redaction has finished, so nothing unredacted is exported.
 *
 *   import { BasicTracerProvider, BatchSpanProcessor } from "@opentelemetry/sdk-trace-base";
 *   import { PIIRedactingSpanProcessor } from "agnost-pii/otel";
 *
 *   const provider = new BasicTracerProvider({
 *     spanProcessors: [
 *       await PIIRedactingSpanProcessor.create({ next: new BatchSpanProcessor(exporter) }),
 *     ],
 *   });
 *
 * Fail-closed: if redaction of a span throws, every non-structural string
 * value is replaced with `[REDACTION_FAILED]` before forwarding. Redaction
 * runs off the caller's path; at most `maxQueueSize` spans are in flight, and
 * beyond that `onOverflow` decides: "mask" (default) forwards the span with
 * every non-structural string masked, "drop" discards it. */
import type { ReadableSpan, Span, SpanProcessor } from "@opentelemetry/sdk-trace-base";
import type { Context } from "@opentelemetry/api";
import { Redactor, type RedactorOptions } from "../redactor.js";
import { PseudonymizingRedactor } from "../pseudonymize.js";
import { joinField, shouldScanNumber } from "../fields.js";

type AnyRedactor = Redactor | PseudonymizingRedactor;
type AttrValue = unknown;
type Attrs = Record<string, AttrValue>;
type MutableSpan = {
  attributes?: Attrs;
  events?: Array<{ attributes?: Attrs }>;
  name: string;
  status?: { code: number; message?: string };
};

const FAILED_MARKER = "[REDACTION_FAILED]";

/** Attribute keys left untouched: token counts, model names, status codes, etc. */
const STRUCTURAL_KEY_PREFIXES = [
  "gen_ai.usage.", "gen_ai.request.model", "gen_ai.response.model",
  "gen_ai.response.finish_reasons", "service.", "telemetry.", "http.status_code",
  "net.", "rpc.", "db.system",
];

const isStructural = (key: string) => STRUCTURAL_KEY_PREFIXES.some((p) => key.startsWith(p));

type RedactFn = (s: string, field?: string | null, parent?: string | null) => Promise<string>;

export interface PIIRedactingSpanProcessorStats {
  spansProcessed: number;
  spansWithRedactions: number;
  redactionsByCategory: Record<string, number>;
  failures: number;
  overflowMasked: number;
  overflowDropped: number;
  queueDepth: number;
  latencyMs: { p50: number; p95: number; max: number };
}

/** The redactor applies field rules (built-in and configured) itself. */
async function callRedact(redactFn: RedactFn, text: string, field: string | null, parent: string | null): Promise<string> {
  return redactFn(text, field, parent);
}

async function redactValueDeep(redactFn: RedactFn, value: AttrValue, field: string | null = null, parent: string | null = null): Promise<AttrValue> {
  if (typeof value === "string") {
    const stripped = value.trim();
    if (stripped.startsWith("{") || stripped.startsWith("[")) {
      let decoded: unknown = null;
      try {
        decoded = JSON.parse(value);
      } catch {
        decoded = null;
      }
      if (decoded !== null && typeof decoded === "object") {
        return JSON.stringify(await redactJsonObj(redactFn, decoded, field, parent));
      }
    }
    return callRedact(redactFn, value, field, parent);
  }
  if (Array.isArray(value)) {
    const out = [];
    for (const v of value) out.push(await redactValueDeep(redactFn, v, field, parent));
    return out;
  }
  return (await redactNumber(redactFn, value, field, parent)) as AttrValue;
}

async function redactJsonObj(redactFn: RedactFn, obj: unknown, field: string | null = null, parent: string | null = null): Promise<unknown> {
  if (Array.isArray(obj)) {
    const out = [];
    for (const v of obj) out.push(await redactJsonObj(redactFn, v, field, parent));
    return out;
  }
  if (obj !== null && typeof obj === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(obj as Record<string, unknown>)) out[k] = await redactJsonObj(redactFn, v, k, field);
    return out;
  }
  if (typeof obj === "string") return redactValueDeep(redactFn, obj as AttrValue, field, parent);
  return redactNumber(redactFn, obj, field, parent);
}

/** Integers are scanned only when `shouldScanNumber` says so; a value that
 * comes back unchanged keeps its numeric type. */
async function redactNumber(redactFn: RedactFn, value: unknown, field: string | null, parent: string | null): Promise<unknown> {
  if (!shouldScanNumber(field, value, parent)) return value;
  const text = BigInt(value as number).toString();
  const out = await callRedact(redactFn, text, field, parent);
  return out === text ? value : out;
}

async function redactAttrs(redactFn: RedactFn, attrs: Attrs): Promise<Attrs> {
  const out: Attrs = {};
  for (const [k, v] of Object.entries(attrs)) {
    out[k] = isStructural(k) ? v : await redactValueDeep(redactFn, v, k);
  }
  return out;
}

/** Mask every non-structural string (and string array item); other values
 * are kept. */
function blankAttrs(attrs: Attrs): Attrs {
  const out: Attrs = {};
  for (const [k, v] of Object.entries(attrs)) {
    if (isStructural(k)) out[k] = v;
    else if (typeof v === "string") out[k] = FAILED_MARKER;
    else if (Array.isArray(v)) out[k] = v.map((x) => (typeof x === "string" ? FAILED_MARKER : x));
    else out[k] = v;
  }
  return out;
}

export interface PIIRedactingSpanProcessorOptions {
  /** The processor that receives spans after redaction, e.g.
   * `new BatchSpanProcessor(exporter)`. */
  next: SpanProcessor;
  /** A shared, already-constructed redactor. Defaults to a new `Redactor`. */
  redactor?: AnyRedactor;
  /** Options for the default `Redactor` when `redactor` isn't given. */
  redactorOptions?: RedactorOptions;
  /** `"mask"` (placeholders, default) or `"pseudonymize"` (requires a
   * `PseudonymizingRedactor`). */
  mode?: "mask" | "pseudonymize";
  /** Session id for pseudonymization. Defaults to the span's trace id. */
  sessionIdFn?: (span: ReadableSpan) => string;
  /** Also redact the span name. Default false. */
  redactSpanName?: boolean;
  /** Most spans redacting at once. Default 2048. */
  maxQueueSize?: number;
  /** When the queue is full: "mask" (default) forwards the span with every
   * non-structural string masked; "drop" discards it. Never forwards raw. */
  onOverflow?: "mask" | "drop";
}

export class PIIRedactingSpanProcessor implements SpanProcessor {
  private readonly next: SpanProcessor;
  private readonly redactor: AnyRedactor;
  private readonly mode: "mask" | "pseudonymize";
  private readonly sessionIdFn: (span: ReadableSpan) => string;
  private readonly redactSpanName: boolean;
  private readonly pending = new Set<Promise<void>>();
  private readonly maxQueueSize: number;
  private readonly onOverflow: "mask" | "drop";
  private counts = { spansProcessed: 0, spansWithRedactions: 0, failures: 0, overflowMasked: 0, overflowDropped: 0 };
  private byCategory: Record<string, number> = {};
  private latencies: number[] = [];

  private constructor(redactor: AnyRedactor, opts: PIIRedactingSpanProcessorOptions) {
    if (!opts.next) throw new TypeError("PIIRedactingSpanProcessor requires `next` (the processor to forward redacted spans to)");
    this.next = opts.next;
    this.redactor = redactor;
    this.mode = opts.mode ?? "mask";
    this.redactSpanName = opts.redactSpanName ?? false;
    this.sessionIdFn = opts.sessionIdFn ?? ((span) => span.spanContext().traceId);
    this.maxQueueSize = opts.maxQueueSize ?? 2048;
    this.onOverflow = opts.onOverflow ?? "mask";
    if (!(this.maxQueueSize >= 1)) throw new TypeError("maxQueueSize must be at least 1");
    if (this.onOverflow !== "mask" && this.onOverflow !== "drop") throw new TypeError('onOverflow must be "mask" or "drop"');
    if (this.mode === "pseudonymize" && !(redactor instanceof PseudonymizingRedactor)) {
      throw new TypeError('mode "pseudonymize" requires a PseudonymizingRedactor');
    }
  }

  /** Builds the processor and waits for the model to load. */
  static async create(opts: PIIRedactingSpanProcessorOptions): Promise<PIIRedactingSpanProcessor> {
    const redactor = opts.redactor ?? new Redactor(opts.redactorOptions);
    await redactor.init();
    return new PIIRedactingSpanProcessor(redactor, opts);
  }

  private makeRedactFn(span: ReadableSpan, found: Record<string, number>): RedactFn {
    const count = (cats: string[]) => {
      for (const c of cats) found[c] = (found[c] ?? 0) + 1;
    };
    if (this.mode === "mask") {
      return async (text, field, parent) => {
        const out = await (this.redactor as Redactor).redact(text, undefined, false, joinField(parent, field));
        count(out.spans.map((sp) => sp[2]));
        return out.redactedText;
      };
    }
    const sessionId = this.sessionIdFn(span);
    return async (text, field, parent) => {
      const out = await (this.redactor as PseudonymizingRedactor).redact(text, sessionId, joinField(parent, field));
      count(out.spans.map((sp) => sp.cat));
      return out.pseudonymizedText;
    };
  }

  private maskSpan(span: ReadableSpan): void {
    const s = span as unknown as MutableSpan;
    if (s.attributes) s.attributes = blankAttrs(s.attributes);
    for (const ev of s.events ?? []) {
      if (ev.attributes) ev.attributes = blankAttrs(ev.attributes);
    }
    if (this.redactSpanName) s.name = FAILED_MARKER;
    if (s.status?.message) s.status = { ...s.status, message: FAILED_MARKER };
  }

  private async redactSpan(span: ReadableSpan): Promise<void> {
    const s = span as unknown as MutableSpan;
    const started = performance.now();
    const found: Record<string, number> = {};
    try {
      const redactFn = this.makeRedactFn(span, found);
      if (s.attributes) s.attributes = await redactAttrs(redactFn, s.attributes);
      for (const ev of s.events ?? []) {
        if (ev.attributes) ev.attributes = await redactAttrs(redactFn, ev.attributes);
      }
      if (this.redactSpanName && typeof s.name === "string") s.name = await redactFn(s.name);
      if (s.status?.message) s.status = { ...s.status, message: await redactFn(s.status.message) };
      const total = Object.values(found).reduce((a, b) => a + b, 0);
      if (total > 0) this.counts.spansWithRedactions += 1;
      for (const [c, n] of Object.entries(found)) this.byCategory[c] = (this.byCategory[c] ?? 0) + n;
    } catch {
      this.counts.failures += 1;
      this.maskSpan(span);
    }
    this.latencies.push(performance.now() - started);
    if (this.latencies.length > 1000) this.latencies.shift();
  }

  /** Counters since creation; latency over the last 1000 redacted spans. */
  stats(): PIIRedactingSpanProcessorStats {
    const sorted = [...this.latencies].sort((a, b) => a - b);
    const pick = (q: number) => (sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))] : 0);
    const round = (x: number) => Math.round(x * 10) / 10;
    return {
      ...this.counts,
      redactionsByCategory: { ...this.byCategory },
      queueDepth: this.pending.size,
      latencyMs: { p50: round(pick(0.5)), p95: round(pick(0.95)), max: round(sorted.length ? sorted[sorted.length - 1] : 0) },
    };
  }

  onStart(span: Span, parentContext: Context): void {
    this.next.onStart(span, parentContext);
  }

  onEnd(span: ReadableSpan): void {
    this.counts.spansProcessed += 1;
    if (this.pending.size >= this.maxQueueSize) {
      if (this.onOverflow === "drop") {
        this.counts.overflowDropped += 1;
        return;
      }
      this.counts.overflowMasked += 1;
      try {
        this.maskSpan(span);
      } catch {
        return; // could not mask: never forward raw
      }
      this.next.onEnd(span);
      return;
    }
    const task = this.redactSpan(span)
      .then(() => this.next.onEnd(span))
      .catch(() => {
        // Never forward a span whose redaction state is unknown.
      })
      .finally(() => this.pending.delete(task));
    this.pending.add(task);
  }

  private async drain(): Promise<void> {
    while (this.pending.size > 0) await Promise.all([...this.pending]);
  }

  async forceFlush(): Promise<void> {
    await this.drain();
    await this.next.forceFlush();
  }

  async shutdown(): Promise<void> {
    await this.drain();
    await this.next.shutdown();
  }
}
