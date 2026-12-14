/** ONNX sliding-window inference, constrained BIOES Viterbi decoding, and
 * per-category confidence thresholds. */
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-node";
import { ID2LABEL, LABEL2ID, NUM_LABELS, CATS, type Cat } from "./labels.js";
import { viterbi, windows } from "./viterbi.js";
import { Tokenizer } from "./tokenizer.js";

export type ModelSpan = [number, number, string]; // [start, end, cat]
/** [start, end, cat, confidence]: confidence is the mean per-token softmax
 * probability for the span's category. */
export type ScoredModelSpan = [number, number, string, number];

export interface PredictorOptions {
  onnxPath: string;
  tokenizerJsonPath: string;
  thresholdsPath?: string;
  maxLen?: number;
  stride?: number;
}

export class Predictor {
  private session!: ort.InferenceSession;
  private tok: Tokenizer;
  private thresholds: Record<string, number>;
  private maxLen: number;
  private stride: number;
  private opts: PredictorOptions;
  private ready: Promise<void>;

  constructor(opts: PredictorOptions) {
    this.opts = opts;
    this.tok = new Tokenizer(opts.tokenizerJsonPath);
    this.thresholds = Object.fromEntries(CATS.map((c) => [c, 0.5]));
    if (opts.thresholdsPath) {
      const th = JSON.parse(readFileSync(opts.thresholdsPath, "utf-8"));
      Object.assign(this.thresholds, th);
    }
    this.maxLen = opts.maxLen ?? 1024;
    this.stride = opts.stride ?? 128;
    this.ready = ort.InferenceSession.create(opts.onnxPath, { executionProviders: ["cpu"] }).then((s) => {
      this.session = s;
    });
  }

  async init(): Promise<void> {
    await this.ready;
  }

  setThresholds(d: Record<string, number>): void {
    Object.assign(this.thresholds, d);
  }

  private async logitsForDoc(text: string): Promise<{ probsMax: Float32Array; offsets: [number, number][] }> {
    await this.ready;
    const { ids, offsets } = this.tok.encode(text);
    const n = ids.length;
    const nLabels = NUM_LABELS;
    const probsMax = new Float32Array(n * nLabels).fill(-1.0);
    const covered = new Uint8Array(n);

    for (const [wstart, wend] of windows(n, this.maxLen, this.stride)) {
      const wlen = wend - wstart;
      const windowIds = BigInt64Array.from(ids.slice(wstart, wend).map((x) => BigInt(x)));
      const attn = BigInt64Array.from({ length: wlen }, () => 1n);
      const feeds: Record<string, ort.Tensor> = {
        input_ids: new ort.Tensor("int64", windowIds, [1, wlen]),
        attention_mask: new ort.Tensor("int64", attn, [1, wlen]),
      };
      const out = await this.session.run(feeds);
      const logitsTensor = out[this.session.outputNames[0]];
      const logits = logitsTensor.data as Float32Array; // shape [1, wlen, nLabels]
      for (let t = 0; t < wlen; t++) {
        // softmax over this token's logits
        const rowOff = t * nLabels;
        let max = -Infinity;
        for (let c = 0; c < nLabels; c++) max = Math.max(max, logits[rowOff + c]);
        let sum = 0;
        const exps = new Float32Array(nLabels);
        for (let c = 0; c < nLabels; c++) {
          const e = Math.exp(logits[rowOff + c] - max);
          exps[c] = e;
          sum += e;
        }
        const globalTok = wstart + t;
        const outOff = globalTok * nLabels;
        for (let c = 0; c < nLabels; c++) {
          const p = exps[c] / sum;
          if (p > probsMax[outOff + c]) probsMax[outOff + c] = p;
        }
      }
      for (let t = wstart; t < wend; t++) covered[t] = 1;
    }
    for (let t = 0; t < n; t++) {
      if (!covered[t]) {
        for (let c = 0; c < nLabels; c++) probsMax[t * nLabels + c] = 0;
        probsMax[t * nLabels + LABEL2ID["O"]] = 1.0;
      }
    }
    return { probsMax, offsets };
  }

  async predictOne(text: string): Promise<ModelSpan[]>;
  async predictOne(text: string, returnScores: true): Promise<ScoredModelSpan[]>;
  async predictOne(text: string, returnScores = false): Promise<ModelSpan[] | ScoredModelSpan[]> {
    if (!text.trim()) return [];
    const { probsMax, offsets } = await this.logitsForDoc(text);
    const n = offsets.length;
    const nLabels = NUM_LABELS;
    const logProbs = new Float64Array(n * nLabels);
    for (let i = 0; i < logProbs.length; i++) {
      logProbs[i] = Math.log(Math.min(Math.max(probsMax[i], 1e-9), 1.0));
    }
    const path = viterbi(logProbs, n, nLabels);

    type Cur = { s: number; e: number; cat: string; probs: number[] } | null;
    const spans: { s: number; e: number; cat: string; probs: number[] }[] = [];
    let cur: Cur = null;

    for (let i = 0; i < n; i++) {
      const labId = path[i];
      const lab = ID2LABEL[labId];
      const [cs, ce] = offsets[i];
      if (cs === ce) {
        if (cur) { spans.push(cur); cur = null; }
        continue;
      }
      if (lab === "O") {
        if (cur) { spans.push(cur); cur = null; }
        continue;
      }
      const cat = lab.slice(2);
      const p = probsMax[i * nLabels + labId];
      if (lab.startsWith("S-")) {
        if (cur) spans.push(cur);
        spans.push({ s: cs, e: ce, cat, probs: [p] });
        cur = null;
      } else if (lab.startsWith("B-")) {
        if (cur) spans.push(cur);
        cur = { s: cs, e: ce, cat, probs: [p] };
      } else if (lab.startsWith("I-")) {
        if (cur && cur.cat === cat) {
          cur.e = ce;
          cur.probs.push(p);
        } else {
          cur = { s: cs, e: ce, cat, probs: [p] };
        }
      } else if (lab.startsWith("E-")) {
        if (cur && cur.cat === cat) {
          cur.e = ce;
          cur.probs.push(p);
          spans.push(cur);
        } else {
          spans.push({ s: cs, e: ce, cat, probs: [p] });
        }
        cur = null;
      }
    }
    if (cur) spans.push(cur);

    const out: (ModelSpan | ScoredModelSpan)[] = [];
    for (const s of spans) {
      const meanP = s.probs.reduce((a, b) => a + b, 0) / s.probs.length;
      if (meanP >= (this.thresholds[s.cat] ?? 0.5)) {
        out.push(returnScores ? [s.s, s.e, s.cat, meanP] : [s.s, s.e, s.cat]);
      }
    }
    return out as ModelSpan[] | ScoredModelSpan[];
  }
}
