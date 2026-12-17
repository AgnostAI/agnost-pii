/** Redactor: model + deterministic validators, merged into non-overlapping
 * spans. See README.md for usage. */
import path from "node:path";
import { Predictor, type ModelSpan, type ScoredModelSpan } from "./predictor.js";
import { Validators, DEFAULT_VALIDATORS, secretPair, type ValidatorName } from "./validators.js";
import { KEEP, fieldRule, hardPii, joinField, shouldScanNumber } from "./fields.js";

export { DEFAULT_VALIDATORS };
import { resolveOnnxDir } from "./modelCache.js";

export const PLACEHOLDER_CAT: Record<string, string> = {
  NAME: "NAME", EMAIL: "EMAIL", PHONE: "PHONE", ADDRESS: "ADDRESS",
  ID_NUMBER: "ID", SECRET: "SECRET", ONLINE_ID: "ONLINE_ID", DOB: "DOB",
};

export interface RedactorOptions {
  /** Directory containing the ONNX model, tokenizer.json and thresholds.json.
   * Defaults to `$AGNOST_PII_ONNX_DIR`, else a local cache
   * (~/.cache/agnost-pii) populated from Hugging Face on first use. */
  onnxDir?: string;
  /** `model.onnx` (fp32, default; matches the Python package's output) or
   * `model_int8_mixed.onnx` (51 MB; misses more PII, especially in short
   * inputs; evaluate on your own data first). */
  onnxFile?: string;
  maxLen?: number;
  stride?: number;
  enabledValidators?: Iterable<ValidatorName>;
  /** Field names (or `*` globs, case-insensitive) whose values are never
   * redacted, unless a validator (card, email, key, ...) fires on the value. */
  keepFields?: string[];
  /** Field names (or globs) whose whole value is always redacted, mapped to a
   * category, e.g. `{ "*.account_ref": "ID_NUMBER" }`. */
  redactFields?: Record<string, string>;
  /** Terms never redacted (case-insensitive exact match of a span's text). */
  allowTerms?: string[];
  /** Terms always redacted wherever they appear as a whole word
   * (case-insensitive), mapped to a category. */
  denyTerms?: Record<string, string>;
}

/** Matches Python's str.isspace(), so both SDKs trim identically. */
function isSpace(ch: string): boolean {
  return (/\s/.test(ch) && ch !== "﻿") || (ch >= "\x1c" && ch <= "\x1f");
}
const isAlpha = (ch: string) => /\p{L}/u.test(ch);
const isAlnum = (ch: string) => /[\p{L}\p{N}]/u.test(ch);

function globRegex(glob: string): RegExp {
  const body = glob.split("*").map((p) => p.replace(/[.+?^${}()|[\]\\]/g, "\\$&")).join(".*");
  return new RegExp(`^${body}$`, "i");
}

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Shrink each span to exclude leading/trailing whitespace; drop empty spans. */
function trimSpans<T extends [number, number, ...unknown[]]>(text: string, spans: T[]): T[] {
  const out: T[] = [];
  for (const span of spans) {
    let s = span[0];
    let e = span[1];
    while (s < e && isSpace(text[s])) s += 1;
    while (e > s && isSpace(text[e - 1])) e -= 1;
    if (s >= e) continue;
    const copy = [...span] as T;
    copy[0] = s;
    copy[1] = e;
    out.push(copy);
  }
  return out;
}

/** One span over the whole value, whitespace-trimmed. */
function wholeValueSpan(text: string, cat: string): ScoredRedactSpan[] {
  let s = 0;
  let e = text.length;
  while (s < e && isSpace(text[s])) s += 1;
  while (e > s && isSpace(text[e - 1])) e -= 1;
  return s < e ? [[s, e, cat, 1.0]] : [];
}

const NAME_WORD = /^[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?/;
const NOT_NAME_WORDS = new Set(`
a an and or the at in on of for to from with by via per as is are was be
i hi hello hey dear thanks thank regards cheers best sincerely
call contact email send reach ping message text phone mobile tel fax user customer client
patient ticket order invoice account team support sales admin manager owner
mr mrs ms miss dr prof sir madam inc llc ltd corp co company group
monday tuesday wednesday thursday friday saturday sunday
january february march april may june july august september october november december
`.split(/\s+/).filter(Boolean));

/** Join NAME spans separated only by spaces, and extend a NAME span by one
 * adjacent capitalized word on each side (e.g. a detected first name followed
 * by a surname the model missed). Mirrors the Python package. */
function completeNames<T extends [number, number, string, ...unknown[]]>(text: string, spans: T[]): T[] {
  const sorted = [...spans].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const joined: T[] = [];
  for (const span of sorted) {
    const prev = joined[joined.length - 1];
    if (prev && span[2] === "NAME" && prev[2] === "NAME" && span[0] >= prev[1] && text.slice(prev[1], span[0]).trim() === "") {
      const merged = [...prev] as T;
      merged[1] = span[1];
      joined[joined.length - 1] = merged;
    } else {
      joined.push(span);
    }
  }
  const taken = (a: number, b: number, idx: number) => joined.some((sp, i) => i !== idx && sp[0] < b && a < sp[1]);
  return joined.map((span, idx) => {
    let s = span[0];
    let e = span[1];
    if (span[2] === "NAME") {
      if (e < text.length && text[e] === " ") {
        const m = NAME_WORD.exec(text.slice(e + 1));
        if (m) {
          const end = e + 1 + m[0].length;
          if (!NOT_NAME_WORDS.has(m[0].toLowerCase()) && (end === text.length || !isAlnum(text[end])) && !taken(e, end, idx)) e = end;
        }
      }
      if (s >= 2 && text[s - 1] === " ") {
        let k = s - 1;
        while (k > 0 && (isAlpha(text[k - 1]) || text[k - 1] === "-" || text[k - 1] === "'")) k -= 1;
        const word = text.slice(k, s - 1);
        const m = NAME_WORD.exec(word);
        if (m && m[0] === word && !NOT_NAME_WORDS.has(word.toLowerCase()) && (k === 0 || !isAlnum(text[k - 1])) && !taken(k, s, idx)) s = k;
      }
    }
    const copy = [...span] as T;
    copy[0] = s;
    copy[1] = e;
    return copy;
  });
}

/** Final span cleanup shared by every redaction path. */
const PROPAGATE_MIN_LEN = 4;
/** Handles, secrets and single-word names repeat structurally (paths, code),
 * so only these categories are propagated; names only when multi-word. */
const PROPAGATE_CATS = new Set(["NAME", "EMAIL", "PHONE", "ADDRESS", "DOB", "ID_NUMBER"]);
const escapeRegExp = (v: string) => v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Redact every other exact occurrence of a value already detected in the same
 * text. Long, repetitive inputs otherwise lose detections on later copies.
 * Mirrors the Python package. */
function propagate<T extends [number, number, string, ...unknown[]]>(text: string, spans: T[]): T[] {
  if (spans.length === 0) return spans;
  const occupied: Array<[number, number]> = spans.map((sp) => [sp[0], sp[1]]);
  const added: T[] = [];
  const seen = new Set<string>();
  const byLen = [...spans].sort((a, b) => (b[1] - b[0]) - (a[1] - a[0]));
  for (const sp of byLen) {
    const value = text.slice(sp[0], sp[1]);
    if (!PROPAGATE_CATS.has(sp[2]) || value.length < PROPAGATE_MIN_LEN || seen.has(value)) continue;
    if (sp[2] === "NAME" && !value.trim().includes(" ")) continue;
    seen.add(value);
    const rx = new RegExp(`(?<![A-Za-z0-9])${escapeRegExp(value)}(?![A-Za-z0-9])`, "g");
    for (const m of text.matchAll(rx)) {
      const a = m.index!;
      const b = a + m[0].length;
      if (occupied.some(([s, e]) => a < e && s < b)) continue;
      occupied.push([a, b]);
      const copy = [...sp] as T;
      copy[0] = a;
      copy[1] = b;
      added.push(copy);
    }
  }
  if (added.length === 0) return spans;
  return [...spans, ...added].sort((x, y) => x[0] - y[0] || x[1] - y[1]);
}

function finalizeSpans<T extends [number, number, string, ...unknown[]]>(text: string, spans: T[]): T[] {
  return propagate(text, trimSpans(text, completeNames(text, trimSpans(text, spans))));
}

export type RedactSpan = [number, number, string];
/** [start, end, cat, confidence]. Validator matches are reported as 1.0. */
export type ScoredRedactSpan = [number, number, string, number];

export class Redactor {
  private predictor: Predictor | undefined;
  private validators: Validators;
  private initPromise: Promise<void>;
  private keepFields: RegExp[];
  private redactFields: Array<[RegExp, string]>;
  private allowTerms: Set<string>;
  private denyTerms: Array<[RegExp, string]>;

  constructor(opts: RedactorOptions = {}) {
    const onnxFile = opts.onnxFile ?? "model.onnx";
    this.validators = new Validators(opts.enabledValidators ?? DEFAULT_VALIDATORS);
    this.keepFields = (opts.keepFields ?? []).map(globRegex);
    this.redactFields = Object.entries(opts.redactFields ?? {}).map(([g, c]) => [globRegex(g), c]);
    this.allowTerms = new Set((opts.allowTerms ?? []).map((t) => t.trim().toLowerCase()).filter(Boolean));
    this.denyTerms = Object.entries(opts.denyTerms ?? {})
      .filter(([t]) => t.trim())
      .map(([t, c]) => [new RegExp(`(?<![\\p{L}\\p{N}_])${escapeRegex(t.trim())}(?![\\p{L}\\p{N}_])`, "giu"), c]);
    this.initPromise = (async () => {
      const onnxDir = await resolveOnnxDir(opts.onnxDir, onnxFile);
      this.predictor = new Predictor({
        onnxPath: path.join(onnxDir, onnxFile),
        tokenizerJsonPath: path.join(onnxDir, "tokenizer.json"),
        thresholdsPath: path.join(onnxDir, "thresholds.json"),
        maxLen: opts.maxLen,
        stride: opts.stride,
      });
      await this.predictor.init();
    })();
  }

  async init(): Promise<void> {
    await this.initPromise;
  }

  private async modelSpans(text: string): Promise<ModelSpan[]>;
  private async modelSpans(text: string, returnScores: true): Promise<ScoredModelSpan[]>;
  private async modelSpans(text: string, returnScores = false): Promise<ModelSpan[] | ScoredModelSpan[]> {
    if (!text.trim()) return [];
    await this.initPromise;
    const predictor = this.predictor!;
    return returnScores ? predictor.predictOne(text, true) : predictor.predictOne(text);
  }

  /** Customer field overrides first (`redactFields` wins over `keepFields`),
   * then `fieldRule`. Returns null (no rule: run detection), [] (keep) or one
   * whole-value span. */
  private fieldSpans(text: string, field?: string | null, parent?: string | null): ScoredRedactSpan[] | null {
    if (!field) return null;
    // Globs match the field name, the parent-joined name (`user.id`), or
    // `parent.key` for nested JSON.
    const names = new Set([String(field), String(joinField(parent, field))]);
    if (parent) names.add(`${parent}.${field}`);
    const matches = (rx: RegExp) => [...names].some((n) => rx.test(n));
    let rule: string | null = null;
    const forced = this.redactFields.find(([rx]) => matches(rx));
    if (forced) rule = forced[1];
    else if (this.keepFields.some(matches)) rule = hardPii(text) ? null : KEEP;
    else rule = fieldRule(field, text, parent);
    if (rule === null) return null;
    if (rule === KEEP) return [];
    return wholeValueSpan(text, rule);
  }

  /** Whole-word occurrences of `denyTerms`, as validator-strength spans. */
  private denySpans(text: string): ScoredRedactSpan[] {
    const out: ScoredRedactSpan[] = [];
    for (const [rx, cat] of this.denyTerms) {
      rx.lastIndex = 0;
      for (const m of text.matchAll(rx)) out.push([m.index!, m.index! + m[0].length, cat, 1.0]);
    }
    return out;
  }

  /** Drop spans whose text is an allowed term. */
  private applyAllow<T extends [number, number, ...unknown[]]>(text: string, spans: T[]): T[] {
    if (this.allowTerms.size === 0) return spans;
    return spans.filter(([s, e]) => !this.allowTerms.has(text.slice(s, e).trim().toLowerCase()));
  }

  /** Detection for one string: field rules, else model + validators + deny
   * terms; then allow terms. `secret`: the value of a cookie or credential
   * `{"name", "value"}` entry, redacted whole. */
  private async detect(text: string, field: string | null, parent: string | null, secret = false): Promise<ScoredRedactSpan[]> {
    const ruled = secret ? wholeValueSpan(text, "SECRET") : this.fieldSpans(text, field, parent);
    let spans: ScoredRedactSpan[];
    if (ruled !== null) {
      const deny = this.denySpans(text);
      spans = deny.length ? this.mergeScored(text, ruled, deny) : ruled;
    } else {
      const modelSpans = await this.modelSpans(text, true);
      const validatorSpans: ScoredModelSpan[] = [
        ...this.validators.detect(text).map(([s, e, c]): ScoredModelSpan => [s, e, c, 1.0]),
        ...this.denySpans(text),
      ];
      spans = this.mergeScored(text, modelSpans, validatorSpans);
    }
    return this.applyAllow(text, spans);
  }

  /** Union model + validator spans keeping the highest confidence; overlaps
   * resolve to the longer span. Then whitespace trimming and name completion. */
  private mergeScored(text: string, modelSpans: ScoredModelSpan[], validatorSpans: ScoredModelSpan[]): ScoredRedactSpan[] {
    const bestConf = new Map<string, number>();
    const spanOf = new Map<string, ScoredRedactSpan>();
    for (const s of [...trimSpans(text, modelSpans), ...trimSpans(text, validatorSpans)]) {
      const [start, end, cat, conf] = s;
      const k = `${start}|${end}|${cat}`;
      const prev = bestConf.get(k);
      if (prev === undefined || conf > prev) {
        bestConf.set(k, conf);
        spanOf.set(k, [start, end, cat, conf]);
      }
    }
    const all = [...spanOf.values()];
    all.sort((a, b) => (a[0] - b[0]) || (b[1] - b[0] - (a[1] - a[0])));
    const merged: ScoredRedactSpan[] = [];
    let lastEnd = -1;
    for (const span of all) {
      const [s, e] = span;
      if (s < lastEnd) continue;
      merged.push(span);
      lastEnd = e;
    }
    return finalizeSpans(text, merged);
  }

  /** `field`: optional field name the text came from (a JSON key or span
   * attribute name). System IDs and metrics (`tool_call_id`, `tokens.input`)
   * are then kept, and person fields (`user_id`, `email`) fully redacted. */
  async redact(text: string, placeholderFmt?: string, returnScores?: false, field?: string | null): Promise<{ redactedText: string; spans: RedactSpan[] }>;
  async redact(
    text: string,
    placeholderFmt: string,
    returnScores: true,
    field?: string | null
  ): Promise<{ redactedText: string; spans: ScoredRedactSpan[] }>;
  async redact(
    text: string,
    placeholderFmt = "[{cat}_{n}]",
    returnScores = false,
    field: string | null = null
  ): Promise<{ redactedText: string; spans: RedactSpan[] | ScoredRedactSpan[] }> {
    const spans = await this.detect(text, field, null);
    const spans3: RedactSpan[] = spans.map(([s, e, c]) => [s, e, c]);
    const redactedText = this.applySpans(text, spans3, placeholderFmt, {}, {});
    return { redactedText, spans: returnScores ? spans : spans3 };
  }

  private applySpans(
    text: string,
    spans: RedactSpan[],
    placeholderFmt: string,
    counters: Record<string, number>,
    seen: Record<string, number>
  ): string {
    const out: string[] = [];
    let last = 0;
    for (const [s, e, cat] of spans) {
      const value = text.slice(s, e);
      const dispCat = PLACEHOLDER_CAT[cat] ?? cat;
      const seenKey = `${dispCat}\u0000${value}`;
      if (!(seenKey in seen)) {
        counters[dispCat] = (counters[dispCat] ?? 0) + 1;
        seen[seenKey] = counters[dispCat];
      }
      const n = seen[seenKey];
      out.push(text.slice(last, s));
      out.push(placeholderFmt.replace("{cat}", dispCat).replace("{n}", String(n)));
      last = e;
    }
    out.push(text.slice(last));
    return out.join("");
  }

  /** JSON-structure-aware redaction: walks objects/arrays and JSON-encoded
   * strings (e.g. tool-call `arguments`), redacting every string leaf.
   * Placeholder numbering is shared across the whole value. */
  async redactValue(value: unknown, placeholderFmt = "[{cat}_{n}]"): Promise<unknown> {
    const counters: Record<string, number> = {};
    const seen: Record<string, number> = {};
    return this.redactValueRec(value, placeholderFmt, counters, seen);
  }

  private async redactValueRec(
    value: unknown,
    placeholderFmt: string,
    counters: Record<string, number>,
    seen: Record<string, number>,
    key: string | null = null,
    parent: string | null = null,
    secret = false
  ): Promise<unknown> {
    if (typeof value === "string") {
      let decoded: unknown = null;
      const stripped = value.trim();
      if (stripped.startsWith("{") || stripped.startsWith("[")) {
        try {
          decoded = JSON.parse(value);
        } catch {
          decoded = null;
        }
      }
      if (decoded !== null && typeof decoded === "object") {
        const redactedObj = await this.redactValueRec(decoded, placeholderFmt, counters, seen, key, parent);
        return JSON.stringify(redactedObj);
      }
      const spans = await this.detect(value, key, parent, secret);
      const spans3: RedactSpan[] = spans.map(([s, e, c]) => [s, e, c]);
      return this.applySpans(value, spans3, placeholderFmt, counters, seen);
    }
    if (Array.isArray(value)) {
      const out = [];
      for (const v of value) out.push(await this.redactValueRec(v, placeholderFmt, counters, seen, key, parent));
      return out;
    }
    if (value !== null && typeof value === "object") {
      const out: Record<string, unknown> = {};
      const pair = secretPair(value as Record<string, unknown>, key);
      for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
        out[k] = await this.redactValueRec(v, placeholderFmt, counters, seen, k, key, pair && k === "value");
      }
      return out;
    }
    if (shouldScanNumber(key, value, parent)) {
      const text = BigInt(value as number).toString();
      const out = await this.redactValueRec(text, placeholderFmt, counters, seen, key, parent);
      return out === text ? value : out;
    }
    return value; // other numbers, booleans, null
  }
}
