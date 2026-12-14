/** Byte-level BPE tokenizer read directly from `tokenizer.json`, with
 * character offsets (which `@huggingface/transformers` does not expose).
 * Offsets are UTF-16 code units: identical to Python's codepoint offsets
 * except after astral-plane characters such as emoji. */
import { readFileSync } from "node:fs";

interface TokenizerJson {
  added_tokens: Array<{ id: number; content: string; special: boolean; normalized: boolean }>;
  model: {
    type: string;
    vocab: Record<string, number>;
    merges: Array<[string, string]> | string[];
    unk_token: string | null;
  };
  post_processor?: {
    type: string;
    special_tokens: Record<string, { ids: number[]; tokens: string[] }>;
  };
}

// --- GPT-2 byte <-> unicode char table -------------------------------------
// Standard byte_to_unicode mapping (first published in OpenAI's GPT-2 repo,
// and used unchanged by every GPT-2/RoBERTa-family ByteLevel BPE tokenizer,
// including the one this checkpoint uses). Maps each of the 256 byte values
// to a printable unicode codepoint so that BPE merges can operate on text
// made of "byte-characters" without ever hitting unprintable/control bytes.
function buildByteToUnicode(): { byteToChar: string[]; charToByte: Map<string, number> } {
  const bs: number[] = [];
  for (let i = "!".charCodeAt(0); i <= "~".charCodeAt(0); i++) bs.push(i);
  for (let i = 0xa1; i <= 0xac; i++) bs.push(i);
  for (let i = 0xae; i <= 0xff; i++) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n += 1;
    }
  }
  const byteToChar: string[] = new Array(256);
  const charToByte = new Map<string, number>();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCodePoint(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const { byteToChar } = buildByteToUnicode();

// GPT-2 pre-tokenizer regex (identical pattern HF's ByteLevel pre-tokenizer
// uses with use_regex=true). JS's `u` flag supports \p{L}/\p{N} natively.
const PRETOKENIZE_RX =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

interface Piece {
  bytes: Uint8Array;
  // byteCharStart[k] / byteCharEnd[k]: the [start,end) char span (in the
  // ORIGINAL text, absolute) that byte k of `bytes` belongs to.
  byteCharStart: number[];
  byteCharEnd: number[];
}

function textToPiece(text: string, charOffset: number): Piece {
  const bytes: number[] = [];
  const byteCharStart: number[] = [];
  const byteCharEnd: number[] = [];
  for (let i = 0; i < text.length; ) {
    const cp = text.codePointAt(i)!;
    const chLen = cp > 0xffff ? 2 : 1; // UTF-16 code units this codepoint occupies
    const charBuf = Buffer.from(String.fromCodePoint(cp), "utf-8");
    const absStart = charOffset + i;
    const absEnd = charOffset + i + chLen;
    for (const b of charBuf) {
      bytes.push(b);
      byteCharStart.push(absStart);
      byteCharEnd.push(absEnd);
    }
    i += chLen;
  }
  return { bytes: Uint8Array.from(bytes), byteCharStart, byteCharEnd };
}

interface EncodedToken {
  id: number;
  start: number;
  end: number;
}

export class Tokenizer {
  private vocab: Record<string, number>;
  private merges: Map<string, number>; // "a b" -> rank
  private addedTokens: Array<{ id: number; content: string }>;
  private sortedAdded: Array<{ id: number; content: string }>;
  private clsId: number;
  private sepId: number;
  private unkId: number;

  constructor(tokenizerJsonPath: string) {
    const raw = readFileSync(tokenizerJsonPath, "utf-8");
    const j: TokenizerJson = JSON.parse(raw);
    this.vocab = j.model.vocab;
    this.merges = new Map();
    j.model.merges.forEach((m, rank) => {
      const key = Array.isArray(m) ? `${m[0]} ${m[1]}` : m;
      this.merges.set(key, rank);
    });
    this.addedTokens = j.added_tokens.map((t) => ({ id: t.id, content: t.content }));
    // Longest-match-first: sort by content length descending.
    this.sortedAdded = [...this.addedTokens].sort((a, b) => b.content.length - a.content.length);

    const special = j.post_processor?.special_tokens;
    if (!special || !special["[CLS]"] || !special["[SEP]"]) {
      throw new Error("tokenizer.json missing expected [CLS]/[SEP] special tokens");
    }
    this.clsId = special["[CLS]"].ids[0];
    this.sepId = special["[SEP]"].ids[0];
    this.unkId = special["[UNK]"]?.ids[0] ?? -1;
  }

  /** BPE-merge one piece's byte-character string, returning sub-token spans
   * as [startByteIdx, endByteIdx) indices into `piece.bytes`. */
  private bpeOnPiece(piece: Piece): EncodedToken[] {
    const n = piece.bytes.length;
    if (n === 0) return [];
    // Each "symbol" starts as exactly one byte, represented by its
    // byte-to-unicode char, plus the [byteStart, byteEnd) range it covers.
    let symbols: { ch: string; bs: number; be: number }[] = [];
    for (let i = 0; i < n; i++) {
      symbols.push({ ch: byteToChar[piece.bytes[i]], bs: i, be: i + 1 });
    }
    // Standard BPE loop: repeatedly merge the lowest-rank adjacent pair
    // until no merge in `this.merges` applies.
    for (;;) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const key = `${symbols[i].ch} ${symbols[i + 1].ch}`;
        const rank = this.merges.get(key);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      const merged = {
        ch: symbols[bestIdx].ch + symbols[bestIdx + 1].ch,
        bs: symbols[bestIdx].bs,
        be: symbols[bestIdx + 1].be,
      };
      symbols = [...symbols.slice(0, bestIdx), merged, ...symbols.slice(bestIdx + 2)];
    }
    const out: EncodedToken[] = [];
    for (const s of symbols) {
      const id = this.vocab[s.ch];
      if (id === undefined) {
        if (this.unkId === -1) throw new Error(`no vocab entry for BPE symbol ${JSON.stringify(s.ch)} and no [UNK]`);
        out.push({ id: this.unkId, start: piece.byteCharStart[s.bs], end: piece.byteCharEnd[s.be - 1] });
        continue;
      }
      out.push({ id, start: piece.byteCharStart[s.bs], end: piece.byteCharEnd[s.be - 1] });
    }
    return out;
  }

  /** Encode plain text (no added-vocab splitting) via the GPT-2 pretokenizer
   * regex + byte-level BPE. Returns tokens in order with absolute char
   * offsets, for a sub-span [charOffset, charOffset+text.length). */
  private encodePlain(text: string, charOffset: number): EncodedToken[] {
    const out: EncodedToken[] = [];
    PRETOKENIZE_RX.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = PRETOKENIZE_RX.exec(text)) !== null) {
      const piece = textToPiece(m[0], charOffset + m.index);
      out.push(...this.bpeOnPiece(piece));
    }
    return out;
  }

  /** Split `text` on longest-match occurrences of any added-vocabulary token
   * (exact substring match -- none of this checkpoint's added tokens use
   * single_word/lstrip/rstrip), feeding the parts in between through the
   * normal BPE pipeline. Mirrors HF's `AddedVocabulary` pre-split step. */
  private encodeWithAddedTokens(text: string, charOffset: number): EncodedToken[] {
    const out: EncodedToken[] = [];
    let i = 0;
    let bufStart = 0;
    while (i < text.length) {
      let matched: { id: number; content: string } | null = null;
      for (const t of this.sortedAdded) {
        if (t.content.length === 0) continue;
        if (text.startsWith(t.content, i)) {
          matched = t;
          break;
        }
      }
      if (matched) {
        if (i > bufStart) {
          out.push(...this.encodePlain(text.slice(bufStart, i), charOffset + bufStart));
        }
        out.push({ id: matched.id, start: charOffset + i, end: charOffset + i + matched.content.length });
        i += matched.content.length;
        bufStart = i;
      } else {
        i += 1;
      }
    }
    if (bufStart < text.length) {
      out.push(...this.encodePlain(text.slice(bufStart), charOffset + bufStart));
    }
    return out;
  }

  /** Encode text with special tokens. Returns parallel `ids` and `offsets`
   * ([start, end) per token; special tokens get [0, 0]). */
  encode(text: string): { ids: number[]; offsets: [number, number][] } {
    // NFC-normalize only when it doesn't change the string: if it would
    // (rare -- decomposed/combining-mark input), encoding the normalized
    // string would produce offsets that no longer index the ORIGINAL text,
    // which every downstream consumer (span extraction) depends on. We
    // trade a small, documented vocab-id mismatch in that rare case for
    // offsets that are always correct against the caller's input string.
    const body = this.encodeWithAddedTokens(text, 0);
    const ids = [this.clsId, ...body.map((t) => t.id), this.sepId];
    const offsets: [number, number][] = [[0, 0], ...body.map((t) => [t.start, t.end] as [number, number]), [0, 0]];
    return { ids, offsets };
  }
}
