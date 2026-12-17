/** Deterministic PII validators (checksums, key prefixes, structured
 * patterns), unioned with the model's predictions. Same rules as the Python
 * package. */

export type Span = [number, number, string]; // [start, end, cat]

const EMAIL_RX = /\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}\b/g;
const IPV4_RX = /\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b/g;
const IPV6_RX = /\b(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{0,4}\b/g;
const MAC_RX = /\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b/g;
const JWT_RX = /\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g;
const IBAN_RX = /\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b/g;
const SSN_RX = /\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b/g;
const CARD_RX = /\b(?:\d[ -]?){13,19}\b/g;
const KEY_PREFIX_RX = new RegExp(
  "\\b(?:sk-[A-Za-z0-9]{10,}|sk_live_[A-Za-z0-9]{10,}|sk_test_[A-Za-z0-9]{10,}|" +
    "pk_live_[A-Za-z0-9]{10,}|pk_test_[A-Za-z0-9]{10,}|pk-[A-Za-z0-9]{10,}|" +
    "rk_live_[A-Za-z0-9]{10,}|rk_test_[A-Za-z0-9]{10,}|whsec_[A-Za-z0-9]{10,}|" +
    "AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|gho_[A-Za-z0-9]{30,}|ghu_[A-Za-z0-9]{30,}|" +
    "ghs_[A-Za-z0-9]{30,}|ghr_[A-Za-z0-9]{30,}|" +
    "xoxe\\.xoxp-[A-Za-z0-9-]{10,}|xoxe-[A-Za-z0-9-]{10,}|xapp-[1-9]-[A-Za-z0-9-]{10,}|" +
    "xox[bpoasr]-[A-Za-z0-9-]{10,}|AIza[A-Za-z0-9_-]{35}|" +
    "npm_[A-Za-z0-9]{36}|pypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{50,})\\b",
  "g"
);
const PEM_RX = new RegExp(
  "-----BEGIN(?: RSA| EC| OPENSSH| ENCRYPTED| SSH2 ENCRYPTED| PGP)? PRIVATE KEY(?: BLOCK)?-----" +
    "[\\s\\S]*?" +
    "-----END(?: RSA| EC| OPENSSH| ENCRYPTED| SSH2 ENCRYPTED| PGP)? PRIVATE KEY(?: BLOCK)?-----",
  "g"
);
const CRED_URL_RX = /\b[a-zA-Z][a-zA-Z0-9+.\-]*:\/\/[^\s/@]+:[^\s/@]+@[^\s/'"<>]+/g;
const KV_SECRET_RX = /\b(?:password|passwd|pwd|token|secret|api[_-]?key|authorization|auth)\s*[:=]\s*(?:['"]?([A-Za-z0-9+/_\-.=]{6,})['"]?)/gi;
const AUTH_HEADER_RX = /\bAuthorization:\s*(Bearer|Basic)\s+([A-Za-z0-9+/_.=\-]{8,})/gi;

// `{"name": ..., "value": ...}` entries: browser cookies (Playwright, CDP, HAR)
// and similar lists. The value's own key is just "value", so the name and the
// cookie attributes next to it are the only sign that it is a secret.
const PAIR_SECRET_WORDS = new Set(["token", "secret", "password", "passwd", "pwd", "auth", "cookie", "session",
  "sess", "sid", "csrf", "xsrf", "jwt", "credential", "credentials", "apikey"]);
const PAIR_SECRET_PARTS = ["session", "sessid", "csrf", "xsrf"]; // JSESSIONID, PHPSESSID, csrftoken
const COOKIE_KEYS = new Set(["domain", "httponly", "samesite"]);
const TOKEN_VALUE_RX = /^(?=[^0-9]*[0-9])(?=[^A-Za-z]*[A-Za-z])[A-Za-z0-9+/=_.%:~\-]{16,4096}$/;
const FLAT_OBJECT_RX = /\{[^{}]*\}/g;
const JSON_KEY_RX = /(\\?)"([^"\\]{1,64})\1"\s*:/g;
const JSON_PAIR_FIELD_RX = /(\\?)"(name|value)\1"\s*:\s*\1"([^"\\]*)\1"/dg;
const ARRAY_KEY_RX = /(\\?)"([^"\\]{1,64})\1"\s*:\s*$/;

/** The key of the JSON array the object at `start` sits in, if any
 * (`"cookies": [{...}, {...}]`). */
function arrayKey(text: string, start: number): string | null {
  const before = text.slice(Math.max(0, start - 4096), start);
  const i = before.lastIndexOf("[");
  if (i === -1 || before.slice(i).includes("]")) return null;
  const m = ARRAY_KEY_RX.exec(before.slice(Math.max(0, i - 80), i));
  return m ? m[2] : null;
}

function words(name: string): string[] {
  return name.replace(/(?<=[a-z0-9])(?=[A-Z])/g, "_").toLowerCase().split(/[^a-z0-9]+/).filter((w) => w);
}

/** `auth_token`, `session_id`, `XSRF-TOKEN`, `PHPSESSID`; not `auth_method`
 * or `token_type` (the last word decides). */
function secretName(name: string): boolean {
  const w = words(name);
  if (w.length === 0) return false;
  const last = w[w.length - 1];
  return PAIR_SECRET_WORDS.has(last) || PAIR_SECRET_PARTS.some((p) => last.includes(p))
    || ((last === "id" || last === "key") && w.some((x) => PAIR_SECRET_WORDS.has(x)));
}

/** True if `obj` is a `{"name": ..., "value": ...}` entry holding a
 * credential: it is a cookie (has `domain`, `httpOnly` or `sameSite`, or sits
 * under a `cookies` key) or its name marks a secret (`session`, `sid`,
 * `csrf_token`), and the value looks like a token (16+ characters with
 * letters and digits, no spaces). `{"name": "theme", "value": "dark"}` and
 * `{"name": "session", "value": "morning"}` don't count. Same rule as the
 * Python package's `secret_pair`. */
export function secretPair(obj: Record<string, unknown>, parent?: string | null): boolean {
  const { name, value } = obj;
  if (typeof name !== "string" || typeof value !== "string" || !TOKEN_VALUE_RX.test(value)) return false;
  if (secretName(name)) return true;
  if (parent && words(parent).some((w) => w === "cookie" || w === "cookies")) return true;
  return Object.keys(obj).some((k) => COOKIE_KEYS.has(k.toLowerCase()));
}

const _DIGIT_WORDS: Record<string, string> = {
  zero: "0", oh: "0", o: "0", one: "1", two: "2", to: "2", too: "2",
  three: "3", four: "4", for: "4", five: "5", six: "6", seven: "7",
  eight: "8", ate: "8", nine: "9",
};
const _REPEATERS: Record<string, number> = { double: 2, triple: 3 };
const SPOKEN_DIGIT_RUN_RX =
  /\b(?:(?:zero|oh|o|one|two|to|too|three|four|for|five|six|seven|eight|ate|nine|double|triple)[\s,\-]+){3,}(?:zero|oh|o|one|two|to|too|three|four|for|five|six|seven|eight|ate|nine)\b/gi;

function spokenRunToDigits(runText: string): string {
  const toks = runText.toLowerCase().match(/[a-z]+/g) ?? [];
  const out: string[] = [];
  let i = 0;
  while (i < toks.length) {
    const t = toks[i];
    if (t in _REPEATERS && i + 1 < toks.length && toks[i + 1] in _DIGIT_WORDS) {
      out.push(_DIGIT_WORDS[toks[i + 1]].repeat(_REPEATERS[t]));
      i += 2;
      continue;
    }
    if (t in _DIGIT_WORDS) out.push(_DIGIT_WORDS[t]);
    i += 1;
  }
  return out.join("");
}

const _LAST_FOUR_CTX_RX = /\b(?:last\s+four|ending\s+in|last\s*4)\b/i;
const LAST4_FIELD_RX = /\b(?:ssn|card|cc)[_\s]*(?:last)?[_\s]*4(?:our)?\w*["']?\s*[:=]\s*["']?([0-9A-Za-z]{4})\b/gi;

export function luhnOk(digits: string): boolean {
  const d = [...digits].map(Number);
  if (d.length < 13 || d.length > 19) return false;
  let total = 0;
  const rev = [...d].reverse();
  for (let i = 0; i < rev.length; i++) {
    let x = rev[i];
    if (i % 2 === 1) {
      x *= 2;
      if (x > 9) x -= 9;
    }
    total += x;
  }
  return total % 10 === 0;
}

export function ibanMod97Ok(sIn: string): boolean {
  const s = sIn.replace(/ /g, "").toUpperCase();
  if (s.length < 15 || s.length > 34) return false;
  if (!/^[A-Z]{2}/.test(s) || !/^\d{2}/.test(s.slice(2, 4))) return false;
  const rearr = s.slice(4) + s.slice(0, 4);
  let digits = "";
  for (const c of rearr) {
    const v = parseInt(c, 36);
    if (Number.isNaN(v)) return false;
    digits += String(v);
  }
  // digits can be long (>15 chars): use BigInt, matching Python's arbitrary
  // precision int(...) % 97.
  try {
    return BigInt(digits) % 97n === 1n;
  } catch {
    return false;
  }
}

export const ALL_VALIDATORS = [
  "email", "ipv4", "ipv6", "mac", "jwt", "iban", "ssn", "card", "key_prefix",
  "pem", "cred_url", "kv_secret", "auth_header", "spoken_digits", "last4_field", "secret_pair",
] as const;
export type ValidatorName = (typeof ALL_VALIDATORS)[number];

function matchAll(rx: RegExp, text: string): RegExpExecArray[] {
  rx.lastIndex = 0;
  const out: RegExpExecArray[] = [];
  let m: RegExpExecArray | null;
  while ((m = rx.exec(text)) !== null) {
    out.push(m);
    if (m[0].length === 0) rx.lastIndex += 1; // guard against zero-width infinite loop
  }
  return out;
}

/** Validators enabled by default (same as the Python package). `ipv6`,
 * `pem` and `auth_header` are off because they cause false positives (e.g.
 * the ipv6 pattern matches timestamps like `[09:42:17]`). Pass
 * `enabledValidators` to override. */
export const DEFAULT_VALIDATORS: readonly ValidatorName[] = [
  "email", "key_prefix", "jwt", "iban", "spoken_digits", "card",
  "ipv4", "cred_url", "ssn", "mac", "kv_secret", "last4_field", "secret_pair",
];

export class Validators {
  enabled: Set<ValidatorName>;

  constructor(enabled?: Iterable<ValidatorName>) {
    this.enabled = new Set(enabled ?? ALL_VALIDATORS);
  }

  detect(text: string): Span[] {
    const spans: Span[] = [];
    const on = this.enabled;

    if (on.has("email")) {
      for (const m of matchAll(EMAIL_RX, text)) spans.push([m.index, m.index + m[0].length, "EMAIL"]);
    }
    if (on.has("ipv6")) {
      for (const m of matchAll(IPV6_RX, text)) {
        if ((m[0].match(/:/g) ?? []).length >= 2) spans.push([m.index, m.index + m[0].length, "ONLINE_ID"]);
      }
    }
    if (on.has("ipv4")) {
      for (const m of matchAll(IPV4_RX, text)) spans.push([m.index, m.index + m[0].length, "ONLINE_ID"]);
    }
    if (on.has("mac")) {
      for (const m of matchAll(MAC_RX, text)) spans.push([m.index, m.index + m[0].length, "ONLINE_ID"]);
    }
    if (on.has("jwt")) {
      for (const m of matchAll(JWT_RX, text)) spans.push([m.index, m.index + m[0].length, "SECRET"]);
    }
    if (on.has("iban")) {
      for (const m of matchAll(IBAN_RX, text)) {
        if (ibanMod97Ok(m[0])) spans.push([m.index, m.index + m[0].length, "ID_NUMBER"]);
      }
    }
    if (on.has("ssn")) {
      for (const m of matchAll(SSN_RX, text)) spans.push([m.index, m.index + m[0].length, "ID_NUMBER"]);
    }
    if (on.has("card")) {
      for (const m of matchAll(CARD_RX, text)) {
        const digits = m[0].replace(/[ -]/g, "");
        if (luhnOk(digits)) spans.push([m.index, m.index + m[0].length, "ID_NUMBER"]);
      }
    }
    if (on.has("key_prefix")) {
      for (const m of matchAll(KEY_PREFIX_RX, text)) spans.push([m.index, m.index + m[0].length, "SECRET"]);
    }
    if (on.has("pem")) {
      for (const m of matchAll(PEM_RX, text)) spans.push([m.index, m.index + m[0].length, "SECRET"]);
    }
    if (on.has("cred_url")) {
      for (const m of matchAll(CRED_URL_RX, text)) {
        const s = m.index, e = m.index + m[0].length;
        const at = text.lastIndexOf("@", e - 1) >= s ? text.lastIndexOf("@", e - 1) : -1;
        const schemeEnd = text.indexOf("://", s) !== -1 && text.indexOf("://", s) < e ? text.indexOf("://", s) : -1;
        if (schemeEnd !== -1 && at !== -1 && at >= s && at < e) {
          spans.push([schemeEnd + 3, at, "SECRET"]);
        }
      }
    }
    if (on.has("kv_secret")) {
      for (const m of matchAll(KV_SECRET_RX, text)) {
        if (m[1] === undefined) continue;
        const localIdx = findGroup1Span(m[0], m[1]);
        spans.push([m.index + localIdx[0], m.index + localIdx[1], "SECRET"]);
      }
    }
    if (on.has("auth_header")) {
      for (const m of matchAll(AUTH_HEADER_RX, text)) {
        if (m[2] === undefined) continue;
        const localIdx = findGroup1Span(m[0], m[2]);
        spans.push([m.index + localIdx[0], m.index + localIdx[1], "SECRET"]);
      }
    }
    if (on.has("spoken_digits")) {
      for (const m of matchAll(SPOKEN_DIGIT_RUN_RX, text)) {
        const s = m.index, e = m.index + m[0].length;
        const digits = spokenRunToDigits(m[0]);
        if (digits.length === 9 && !["000", "666"].includes(digits.slice(0, 3)) && !digits.slice(0, 3).startsWith("9")
            && digits.slice(3, 5) !== "00" && digits.slice(5) !== "0000") {
          spans.push([s, e, "ID_NUMBER"]);
        } else if (digits.length >= 13 && digits.length <= 19 && luhnOk(digits)) {
          spans.push([s, e, "ID_NUMBER"]);
        } else if (digits.length === 4) {
          const ctx = text.slice(Math.max(0, s - 40), s);
          if (_LAST_FOUR_CTX_RX.test(ctx)) spans.push([s, e, "ID_NUMBER"]);
        }
      }
    }
    if (on.has("last4_field")) {
      for (const m of matchAll(LAST4_FIELD_RX, text)) {
        if (m[1] === undefined) continue;
        const localIdx = findGroup1Span(m[0], m[1]);
        spans.push([m.index + localIdx[0], m.index + localIdx[1], "ID_NUMBER"]);
      }
    }
    if (on.has("secret_pair") && text.includes('"value')) {
      // Flat JSON objects, plain or escaped inside a JSON string.
      for (const obj of matchAll(FLAT_OBJECT_RX, text)) {
        const body = obj[0];
        const entry: Record<string, unknown> = {};
        for (const m of matchAll(JSON_KEY_RX, body)) entry[m[2]] = null;
        const found: Record<string, RegExpExecArray> = {};
        for (const m of matchAll(JSON_PAIR_FIELD_RX, body)) found[m[2]] ??= m;
        if (!found.name || !found.value) continue;
        entry.name = found.name[3];
        entry.value = found.value[3];
        if (secretPair(entry, arrayKey(text, obj.index))) {
          const [s, e] = found.value.indices![3]!;
          spans.push([obj.index + s, obj.index + e, "SECRET"]);
        }
      }
    }
    return spans;
  }
}

/** Find the [start,end) span of a captured group's text within its full
 * match text. JS RegExp (unlike Python's `re`) doesn't expose per-group
 * start/end, so we locate it by scanning for the captured substring; since
 * the call sites here all capture a short, specific, anchored run near the
 * end of the match, a last-occurrence search is correct for every pattern
 * used above. */
function findGroup1Span(fullMatch: string, group: string): [number, number] {
  const idx = fullMatch.lastIndexOf(group);
  return [idx, idx + group.length];
}
