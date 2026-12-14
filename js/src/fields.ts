/** Field-name rules for structured data (JSON keys, span attribute names).
 *
 * A value's field name is strong evidence the model never sees when it gets a
 * bare value like `"call_8f2k1"` or `"1532"`. `fieldRule(field, value)` returns:
 * - `KEEP` for system identifiers and metrics (`tool_call_id`, `response_id`,
 *   `trace_id`, `tokens.input`, `msToFinish`, ...) whose value looks like one;
 * - a category (`"EMAIL"`, `"ID_NUMBER"`, ...) for fields that name a person's
 *   data (`user_id`, `email`, `phone_number`, `first_name`, ...), redacting
 *   the whole value;
 * - `null` otherwise: the model decides, as for free text.
 * Identical to the Python package's `agnost_pii.fields.field_rule`. */
import { Validators, DEFAULT_VALIDATORS } from "./validators.js";

export const KEEP = "KEEP";
export type FieldRuleResult = typeof KEEP | string | null;

const CAMEL = /(?<=[a-z0-9])(?=[A-Z])/g;
const SPLIT = /[^a-z0-9]+/;

const PERSON_TOKENS = new Set([
  "user", "users", "customer", "customers", "account", "member", "person", "contact",
  "patient", "client", "employee", "recipient", "sender", "author", "username",
  "login", "handle", "email", "mail", "phone", "mobile", "tel", "telephone",
  "firstname", "lastname", "fullname", "displayname", "givenname", "surname",
  "ssn", "dob", "birthdate", "birthday", "ip",
  "lead", "prospect", "candidate", "applicant", "student", "guest", "subscriber",
  "buyer", "seller", "owner", "creator", "assignee", "reporter", "attendee",
  "participant", "caller", "passenger", "driver", "rider", "identity", "profile",
]);
/** Person tokens that, with an ID token, mark a person's identifier. */
const PERSON_ID_TOKENS = new Set([
  "user", "users", "customer", "customers", "account", "member", "person", "contact",
  "patient", "client", "employee", "lead", "prospect", "candidate", "applicant",
  "student", "guest", "subscriber", "buyer", "seller", "owner", "creator", "assignee",
  "reporter", "attendee", "participant", "caller", "passenger", "driver", "rider",
  "identity", "profile",
]);
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const SECRET_TOKENS = new Set(["token", "secret", "key", "password", "passwd", "pwd", "auth", "cookie",
  "session", "credential", "credentials", "apikey", "signature"]);
const ID_TOKENS = new Set(["id", "ids", "uuid", "guid", "hash", "sha", "etag", "digest", "fingerprint"]);
const METRIC_TOKENS = new Set(["tokens", "ms", "duration", "latency", "elapsed", "seconds", "secs",
  "count", "cost", "score", "temperature", "bytes", "retries"]);

// Python's `\d` matches any Unicode decimal digit; mirror that with \p{Nd}.
const NUMBER = /^-?\p{Nd}{1,9}(?:\.\p{Nd}+)?(?:[eE]-?\p{Nd}+)?$/u;
const IDENT = /^[A-Za-z0-9_.:\-]{1,128}$/;
const EMPTY = new Set(["", "null", "none", "unknown", "anonymous", "n/a", "na", "undefined", "-"]);

let validators: Validators | null = null;
/** True if a deterministic validator (card, email, JWT, key, IBAN, ...) fires
 * on the value. Field rules never keep such a value. */
export function hardPii(value: string): boolean {
  validators ??= new Validators(DEFAULT_VALIDATORS);
  return validators.detect(value).length > 0;
}

/** Matches Python's str.isspace(). */
function isSpace(ch: string): boolean {
  return (/\s/.test(ch) && ch !== "﻿") || (ch >= "\x1c" && ch <= "\x1f");
}

/** Python's str.strip(). */
function pyStrip(s: string): string {
  let a = 0;
  let b = s.length;
  while (a < b && isSpace(s[a])) a += 1;
  while (b > a && isSpace(s[b - 1])) b -= 1;
  return s.slice(a, b);
}

function tokensOf(field: string): string[] {
  return field.replace(CAMEL, "_").toLowerCase().split(SPLIT).filter(Boolean);
}

const any = (tokens: Set<string>, words: string[]) => words.some((w) => tokens.has(w));

function personCategory(tokens: string[]): string | null {
  const t = new Set(tokens);
  const joined = tokens.join("");
  if (any(t, ["email", "mail"]) || joined.includes("emailaddress")) return "EMAIL";
  if (any(t, ["phone", "mobile", "tel", "telephone"])) return "PHONE";
  if (any(t, ["dob", "birthdate", "birthday"]) || (t.has("birth") && t.has("date"))) return "DOB";
  if (t.has("ip")) return "ONLINE_ID";
  if (any(t, ["username", "login", "handle"]) || (t.has("user") && t.has("name"))) return "ONLINE_ID";
  if (any(t, ["firstname", "lastname", "fullname", "displayname", "givenname", "surname"])
    || (any(t, ["first", "last", "full", "display", "given", "family", "middle"]) && t.has("name"))
    || (any(t, ["customer", "patient", "contact", "client", "employee", "recipient", "sender", "author",
      "lead", "prospect", "candidate", "applicant", "student", "guest", "subscriber", "owner",
      "assignee", "reporter", "attendee", "participant", "caller", "passenger", "driver"]) && t.has("name"))) {
    return "NAME";
  }
  if (t.has("ssn")) return "ID_NUMBER";
  if ([...t].some((w) => PERSON_ID_TOKENS.has(w))
    && ([...ID_TOKENS].some((w) => t.has(w)) || tokens[tokens.length - 1] === "identity")) {
    return "ID_NUMBER";
  }
  return null;
}

/** See module doc. `field` is a JSON key or attribute name; `parent` is the
 * enclosing key, if any (so `{"user": {"id": ...}}` counts as a person's ID). */
export function fieldRule(field: string | null | undefined, value: unknown, parent?: string | null): FieldRuleResult {
  if (!field || typeof value !== "string") return null;
  let tokens = tokensOf(String(field));
  if (parent && tokens.length === 1 && ID_TOKENS.has(tokens[tokens.length - 1])) {
    tokens = [...tokensOf(String(parent)), ...tokens];
  }
  if (tokens.length === 0) return null;
  const v = pyStrip(value);
  const tset = new Set(tokens);

  const namePair = tset.has("name") && any(tset, ["first", "last", "full", "display", "given", "family", "middle"]);
  if ([...tset].some((w) => PERSON_TOKENS.has(w)) || namePair) {
    if (EMPTY.has(v.toLowerCase()) || [...v].length > 200) return null;
    return personCategory(tokens);
  }

  const isIdField = ID_TOKENS.has(tokens[tokens.length - 1]);
  if (tset.has("session") && isIdField && UUID.test(v)) return KEEP;

  if ([...tset].some((w) => SECRET_TOKENS.has(w)) && !(NUMBER.test(v) && any(tset, ["tokens", "token"]))) {
    return null;
  }

  if (NUMBER.test(v) && [...tset].some((w) => METRIC_TOKENS.has(w))) {
    // A decimal can't be a card or account number, so the guard only applies to integers.
    return v.includes(".") || !hardPii(v) ? KEEP : null;
  }

  if (isIdField && IDENT.test(v)) {
    return hardPii(v) ? null : KEEP;
  }
  return null;
}

/** `{"user": {"id": ...}}` -> "user.id", so field rules see the parent. */
export function joinField(parent: string | null | undefined, field: string | null | undefined): string | null | undefined {
  if (field && parent && ["id", "ids", "uuid", "guid"].includes(String(field).toLowerCase())) {
    return `${parent}.${field}`;
  }
  return field;
}

const SENSITIVE_NUMBER_TOKENS = new Set(["card", "cc", "pan", "iban", "ssn", "passport", "licence", "license",
  "tax", "nin", "sin", "routing", "account", "phone", "mobile", "tel", "zip", "postcode", "postal", "dob"]);
const TIME_TOKENS = new Set(["time", "timestamp", "ts", "date", "created", "updated", "modified", "epoch", "at",
  "ms", "ns", "us", "seconds", "secs", "duration", "latency", "elapsed", "expires", "exp", "iat", "nbf"]);

/** Whether an integer JSON value should go through redaction: its field names
 * a person or a sensitive number (`phone`, `ssn`, `card_number`), or it is
 * card-length and the field isn't a timestamp. Mirrors the Python package. */
export function shouldScanNumber(field: string | null | undefined, value: unknown, parent?: string | null): boolean {
  if (typeof value !== "number" || !Number.isInteger(value)) return false;
  let tokens = field ? tokensOf(String(field)) : [];
  if (parent && tokens.length === 1 && ID_TOKENS.has(tokens[0])) tokens = [...tokensOf(String(parent)), ...tokens];
  const tset = new Set(tokens);
  if ([...tset].some((w) => PERSON_TOKENS.has(w) || SENSITIVE_NUMBER_TOKENS.has(w))) return true;
  const digits = BigInt(Math.abs(value)).toString().length;
  return digits >= 13 && digits <= 19 && ![...tset].some((w) => TIME_TOKENS.has(w));
}
