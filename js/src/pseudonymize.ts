/** Reversible, format-preserving pseudonymization: each PII value is
 * replaced with a realistic fake value that is consistent per session and
 * recoverable via `reveal()` from an encrypted vault.
 *
 * Vault files are compatible with the Python package, but the fake values
 * themselves differ between Python and TypeScript for the same input. */
import { Redactor, type RedactSpan, type RedactorOptions } from "./redactor.js";
import { Vault, deriveHmacKey, type VaultBackend, type VaultRecord } from "./vault.js";
import crypto from "node:crypto";

// --- Deterministic seeded PRNG (splitmix64-based) --------------------------
// Deterministic per (key, session, category, value).
class SeededRandom {
  private state: bigint;
  private static MASK64 = (1n << 64n) - 1n;

  constructor(seedBytes: Buffer) {
    // Fold all 32 digest bytes into a 64-bit seed via repeated XOR, so every
    // byte of the HMAC digest (not just the first 8) influences the stream.
    let s = 0n;
    for (let i = 0; i < seedBytes.length; i += 8) {
      const chunk = seedBytes.subarray(i, Math.min(i + 8, seedBytes.length));
      let v = 0n;
      for (const b of chunk) v = (v << 8n) | BigInt(b);
      s ^= v;
    }
    this.state = s & SeededRandom.MASK64;
  }

  private nextU64(): bigint {
    this.state = (this.state + 0x9e3779b97f4a7c15n) & SeededRandom.MASK64;
    let z = this.state;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & SeededRandom.MASK64;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & SeededRandom.MASK64;
    z = z ^ (z >> 31n);
    return z & SeededRandom.MASK64;
  }

  /** Uniform float in [0, 1). */
  random(): number {
    const v = this.nextU64() >> 11n; // 53 bits
    return Number(v) / Number(1n << 53n);
  }

  /** Uniform integer in [0, n). */
  randrange(n: number): number {
    if (n <= 0) throw new Error("randrange(n) requires n > 0");
    return Math.floor(this.random() * n);
  }

  /** Uniform integer in [a, b] inclusive. */
  randint(a: number, b: number): number {
    return a + this.randrange(b - a + 1);
  }

  choice<T>(arr: T[]): T {
    return arr[this.randrange(arr.length)];
  }
}

// --- Fake-value generators
const _FIRST_NAMES = [
  "Avery", "Blake", "Casey", "Dana", "Ellis", "Frankie", "Gray", "Harper",
  "Indigo", "Jules", "Kai", "Lane", "Morgan", "Noor", "Oakley", "Parker",
  "Quinn", "Reese", "Sage", "Toni", "Umar", "Val", "Wren", "Yael", "Zion",
  "Arden", "Brinley", "Corwin", "Delaney", "Edris", "Farrah", "Gideon",
  "Halina", "Imre", "Jonna", "Kestrel", "Lior", "Marisol", "Nilufar",
  "Osias", "Petra", "Quill", "Rosalind", "Sorin", "Tamsin", "Ursula",
  "Vikram", "Winslow", "Xiomara", "Yusra", "Zephyrine",
];
const _LAST_NAMES = [
  "Albright", "Bellweather", "Castellan", "Dunmore", "Eastwood", "Farrow",
  "Grimshaw", "Holloway", "Ivanov", "Jarrett", "Kowalski", "Lindqvist",
  "Mercado", "Novak", "Okafor", "Prentiss", "Quarles", "Rainier", "Sotelo",
  "Tran", "Uzochi", "Vance", "Whitfield", "Yuen", "Zelenko",
  "Abernathy", "Brightwater", "Calloway", "Deschamps", "Ferreira",
  "Goldbloom", "Harkonnen", "Isringhausen", "Jovanovic", "Kleinfeld",
  "Larkspur", "Montbrun", "Nakashima", "Oyelaran", "Pemberton",
  "Quintanilla", "Ravensworth", "Solheim", "Thackeray", "Vasilenko",
  "Wisniewski", "Yevtushenko", "Zabrocki",
];
const _MIDDLE_INITIALS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const _FAKE_DOMAIN_WORDS = ["meridian", "northfield", "clearwater", "bramblewood", "vestry", "ashford"];
const _FAKE_TLDS = ["example", "test", "invalid"];
const _STREET_NAMES = ["Elm", "Birchwood", "Harbor", "Fulton", "Meadow", "Cedarbrook", "Prescott", "Linden"];
const _STREET_KINDS = ["St", "Ave", "Rd", "Blvd", "Ln", "Way"];
const _FAKE_CITIES = ["Rivermont", "Brookhaven", "Eastgate", "Fairhollow", "Millbridge", "Westcombe"];
const _SECRET_PREFIXES = ["sk_live_", "sk_test_", "sk-", "pk_live_", "pk_", "AKIA", "ghp_", "xoxb-", "xoxp-", "AIza"];
const _DOB_YEAR_OFFSETS = Array.from({ length: 51 }, (_, i) => i - 25).filter((o) => o !== 0);

const _UUID_RE = /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/;
const _IPV4_RE = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/;
const _MAC_RE = /^([0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}$/;
const _ISO_DATE_RE = /^(\d{4})-(\d{2})-(\d{2})$/;
const _US_DATE_RE = /^(\d{1,2})\/(\d{1,2})\/(\d{4})$/;

function digitPreserve(value: string, rng: SeededRandom, lettersToo = false): string {
  let out = "";
  for (const ch of value) {
    if (/[0-9]/.test(ch)) {
      out += String(rng.randrange(10));
    } else if (lettersToo && /[a-zA-Z]/.test(ch)) {
      const upper = ch === ch.toUpperCase();
      out += upper ? rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("")) : rng.choice("abcdefghijklmnopqrstuvwxyz".split(""));
    } else {
      out += ch;
    }
  }
  return out;
}

function genEmail(_value: string, rng: SeededRandom): string {
  const len = rng.randint(6, 10);
  let local = "";
  for (let i = 0; i < len; i++) local += rng.choice("abcdefghijklmnopqrstuvwxyz".split(""));
  return `${local}@${rng.choice(_FAKE_DOMAIN_WORDS)}.${rng.choice(_FAKE_TLDS)}`;
}

function genPhone(value: string, rng: SeededRandom): string {
  return digitPreserve(value, rng);
}

function genUuidShaped(rng: SeededRandom): string {
  const hexChars = "0123456789abcdef".split("");
  const hexd: string[] = [];
  for (let i = 0; i < 32; i++) hexd.push(rng.choice(hexChars));
  hexd[12] = "4";
  hexd[16] = rng.choice(["8", "9", "a", "b"]);
  const s = hexd.join("");
  return `${s.slice(0, 8)}-${s.slice(8, 12)}-${s.slice(12, 16)}-${s.slice(16, 20)}-${s.slice(20, 32)}`;
}

function genName(value: string, rng: SeededRandom): string {
  if (value.trim().includes(" ")) {
    return `${rng.choice(_FIRST_NAMES)} ${rng.choice(_MIDDLE_INITIALS)}. ${rng.choice(_LAST_NAMES)}`;
  }
  return rng.choice([..._FIRST_NAMES, ..._LAST_NAMES]) + rng.choice(_MIDDLE_INITIALS).toLowerCase();
}

function genAddress(_value: string, rng: SeededRandom): string {
  const num = rng.randint(10, 9999);
  return `${num} ${rng.choice(_STREET_NAMES)} ${rng.choice(_STREET_KINDS)}, ${rng.choice(_FAKE_CITIES)} ${rng.randint(10000, 99999)}`;
}

function genDob(value: string, rng: SeededRandom): string {
  let m = _ISO_DATE_RE.exec(value);
  if (m) {
    const y = parseInt(m[1], 10), mo = m[2], d = m[3];
    const y2 = y + rng.choice(_DOB_YEAR_OFFSETS);
    return `${String(y2).padStart(4, "0")}-${mo}-${d}`;
  }
  m = _US_DATE_RE.exec(value);
  if (m) {
    const mo = m[1], d = m[2], y = parseInt(m[3], 10);
    const y2 = y + rng.choice(_DOB_YEAR_OFFSETS);
    return `${mo}/${d}/${String(y2).padStart(4, "0")}`;
  }
  return digitPreserve(value, rng);
}

function genSecret(value: string, rng: SeededRandom): string {
  for (const prefix of _SECRET_PREFIXES) {
    if (value.startsWith(prefix)) {
      const suffixLen = value.length - prefix.length;
      const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789".split("");
      let suffix = "";
      for (let i = 0; i < suffixLen; i++) suffix += rng.choice(alphabet);
      return prefix + suffix;
    }
  }
  let out = "";
  for (const ch of value) {
    if (/[0-9]/.test(ch)) out += String(rng.randrange(10));
    else if (/[a-zA-Z]/.test(ch)) {
      const upper = ch === ch.toUpperCase();
      out += upper ? rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("")) : rng.choice("abcdefghijklmnopqrstuvwxyz".split(""));
    } else out += ch;
  }
  return out;
}

function genIdOrOnline(value: string, rng: SeededRandom): string {
  if (_UUID_RE.test(value)) return genUuidShaped(rng);
  if (_IPV4_RE.test(value)) return [0, 1, 2, 3].map(() => String(rng.randint(1, 254))).join(".");
  if (_MAC_RE.test(value)) {
    const sep = value.includes(":") ? ":" : "-";
    const hexChars = "0123456789abcdef".split("");
    const groups = [];
    for (let i = 0; i < 6; i++) groups.push(rng.choice(hexChars) + rng.choice(hexChars));
    return groups.join(sep);
  }
  if (value.includes("@")) return genEmail(value, rng);
  return digitPreserve(value, rng, true);
}

function genGeneric(_value: string, rng: SeededRandom, cat: string): string {
  const n = Math.floor(rng.random() * 16 ** 8);
  return `[${cat}_${n.toString(16).padStart(8, "0")}]`;
}

type Generator = (value: string, rng: SeededRandom, cat: string) => string;
const GENERATORS: Record<string, Generator> = {
  EMAIL: genEmail,
  PHONE: genPhone,
  NAME: genName,
  ADDRESS: genAddress,
  DOB: genDob,
  SECRET: genSecret,
  ID_NUMBER: genIdOrOnline,
  ONLINE_ID: genIdOrOnline,
};

function seedRng(hmacKey: Buffer, sessionId: string, cat: string, value: string): SeededRandom {
  const digest = crypto.createHmac("sha256", hmacKey).update(`${sessionId}\x1f${cat}\x1f${value}`, "utf-8").digest();
  return new SeededRandom(digest);
}

export interface PseudonymSpan {
  start: number;
  end: number;
  cat: string;
  token: string;
}

export interface PseudonymizingRedactorOptions extends RedactorOptions {
  /** Detector to use. Defaults to a new `Redactor` built from these options
   * (so `keepFields`, `allowTerms`, etc. apply). */
  baseRedactor?: Redactor;
  /** Custom storage (database, KMS-backed store). Defaults to a `Vault` file
   * at `vaultPath`. */
  vault?: VaultBackend;
}

export class PseudonymizingRedactor {
  private hmacKey: Buffer;
  private vault: VaultBackend;
  private base: Redactor;

  /** `vaultPath` may be null when `opts.vault` is given. */
  constructor(vaultKey: string | Buffer, vaultPath: string | null, opts: PseudonymizingRedactorOptions = {}) {
    this.hmacKey = deriveHmacKey(vaultKey);
    if (opts.vault) this.vault = opts.vault;
    else if (vaultPath) this.vault = new Vault(vaultKey, vaultPath);
    else throw new TypeError("PseudonymizingRedactor needs a vaultPath or a `vault` backend");
    this.base = opts.baseRedactor ?? new Redactor(opts);
  }

  async init(): Promise<void> {
    await this.base.init();
  }

  /** `field`: optional field name the text came from; see `Redactor.redact`. */
  async redact(text: string, sessionId = "default", field: string | null = null): Promise<{ pseudonymizedText: string; spans: PseudonymSpan[] }> {
    const { spans: rawSpans } = field ? await this.base.redact(text, undefined, false, field) : await this.base.redact(text);
    const spansSorted = [...rawSpans].sort((a, b) => a[0] - b[0]);
    const out: string[] = [];
    let last = 0;
    const resultSpans: PseudonymSpan[] = [];
    for (const [s, e, cat] of spansSorted) {
      if (s < last) continue;
      let ts = s, te = e;
      while (ts < te && /\s/.test(text[ts])) ts += 1;
      while (te > ts && /\s/.test(text[te - 1])) te -= 1;
      if (ts >= te) continue;
      const value = text.slice(ts, te);
      const token = this.tokenFor(cat, value, sessionId);
      await this.vault.store(token, value, cat, sessionId);
      out.push(text.slice(last, ts));
      out.push(token);
      last = te;
      resultSpans.push({ start: ts, end: te, cat, token });
    }
    out.push(text.slice(last));
    return { pseudonymizedText: out.join(""), spans: resultSpans };
  }

  tokenFor(cat: string, value: string, sessionId = "default"): string {
    const rng = seedRng(this.hmacKey, sessionId, cat, value);
    const gen = GENERATORS[cat] ?? genGeneric;
    return gen(value, rng, cat);
  }

  /** Look up a token in this redactor's vault backend. */
  async revealToken(token: string): Promise<VaultRecord> {
    const rec = await this.vault.get(token);
    if (rec === null) throw new Error(`no vault record for token ${JSON.stringify(token)}`);
    return rec;
  }

  /** Erase every vault record for one subject (the session id used when
   * redacting) from this redactor's vault backend. Returns how many. */
  async forget(sessionId: string): Promise<number> {
    return this.vault.deleteBySession(sessionId);
  }

  static reveal(token: string, vaultKey: string | Buffer, vaultPath: string): VaultRecord {
    const vault = new Vault(vaultKey, vaultPath);
    const rec = vault.get(token);
    if (rec === null) throw new Error(`no vault record for token ${JSON.stringify(token)}`);
    return rec;
  }

  /** Erase every record for `sessionId` from a vault file. Returns how many. */
  static deleteSubject(sessionId: string, vaultKey: string | Buffer, vaultPath: string): number {
    return new Vault(vaultKey, vaultPath).deleteBySession(sessionId);
  }
}

export type { RedactSpan };
