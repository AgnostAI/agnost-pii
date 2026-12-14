/** Constrained BIOES Viterbi decoding. */
import { LABELS, NUM_LABELS } from "./labels.js";

const NEG = -1e9;

function buildTransitionMask(): Float64Array {
  const n = NUM_LABELS;
  const m = new Float64Array(n * n); // m[i*n+j]
  for (let i = 0; i < n; i++) {
    const li = LABELS[i];
    for (let j = 0; j < n; j++) {
      const lj = LABELS[j];
      let ok: boolean;
      if (li === "O" || li.startsWith("E-") || li.startsWith("S-")) {
        ok = lj === "O" || lj.startsWith("B-") || lj.startsWith("S-");
      } else if (li.startsWith("B-") || li.startsWith("I-")) {
        const cat = li.slice(2);
        ok = lj === `I-${cat}` || lj === `E-${cat}`;
      } else {
        ok = true;
      }
      if (!ok) m[i * n + j] = NEG;
    }
  }
  return m;
}

export const TRANS = buildTransitionMask();

/** log_probs: Float64Array/Float32Array of shape (T, n) flattened row-major.
 * Returns best path, length T, as an Int32Array of label ids. */
export function viterbi(logProbs: Float64Array | Float32Array, T: number, n: number): Int32Array {
  if (T === 0) return new Int32Array(0);
  const dp = new Float64Array(T * n).fill(-Infinity);
  const bp = new Int32Array(T * n);
  for (let j = 0; j < n; j++) dp[j] = logProbs[j];
  for (let t = 1; t < T; t++) {
    const prevRow = (t - 1) * n;
    const curRow = t * n;
    for (let j = 0; j < n; j++) {
      let best = -Infinity;
      let bestI = 0;
      for (let i = 0; i < n; i++) {
        const score = dp[prevRow + i] + TRANS[i * n + j];
        if (score > best) {
          best = score;
          bestI = i;
        }
      }
      bp[curRow + j] = bestI;
      dp[curRow + j] = best + logProbs[curRow + j];
    }
  }
  const path = new Int32Array(T);
  let lastRow = (T - 1) * n;
  let bestLast = -Infinity;
  let bestLastIdx = 0;
  for (let j = 0; j < n; j++) {
    if (dp[lastRow + j] > bestLast) {
      bestLast = dp[lastRow + j];
      bestLastIdx = j;
    }
  }
  path[T - 1] = bestLastIdx;
  for (let t = T - 2; t >= 0; t--) {
    path[t] = bp[(t + 1) * n + path[t + 1]];
  }
  return path;
}

/** Sliding windows over a token sequence: [start, end) pairs. */
export function* windows(nTokens: number, maxLen: number, stride: number): Generator<[number, number]> {
  if (nTokens <= maxLen) {
    yield [0, nTokens];
    return;
  }
  let start = 0;
  while (start < nTokens) {
    const end = Math.min(nTokens, start + maxLen);
    yield [start, end];
    if (end >= nTokens) break;
    start = end - stride;
  }
}
