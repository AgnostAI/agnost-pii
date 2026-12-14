/** File-based encrypted vault for pseudonymization tokens. File format is
 * compatible with the Python package: either can read the other's vault
 * given the same key. Vault compromise reveals every stored value. */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { Fernet } from "./fernet.js";

// Salt/info strings must stay fixed for compatibility with existing vaults.
const HKDF_SALT = Buffer.from("agnost-pii-pseudonymize-v1", "utf-8");

export function generateVaultKey(): string {
  return Fernet.generateKey();
}

function normalizeKey(vaultKey: string | Buffer): Buffer {
  const buf = typeof vaultKey === "string" ? Buffer.from(vaultKey, "utf-8") : vaultKey;
  if (buf.length < 16) throw new Error("vault_key is too short to be a real secret (<16 bytes)");
  return buf;
}

function hkdf(master: Buffer, info: Buffer, length = 32): Buffer {
  const out = crypto.hkdfSync("sha256", master, HKDF_SALT, info, length);
  return Buffer.from(out);
}

export function deriveHmacKey(vaultKey: string | Buffer): Buffer {
  return hkdf(normalizeKey(vaultKey), Buffer.from("agnost-pii:token-hmac-v1", "utf-8"));
}

export function deriveFernetKey(vaultKey: string | Buffer): string {
  const raw = hkdf(normalizeKey(vaultKey), Buffer.from("agnost-pii:vault-encryption-v1", "utf-8"));
  return raw.toString("base64").replace(/\+/g, "-").replace(/\//g, "_");
}

export interface VaultRecord {
  value: string;
  cat: string;
  session_id: string;
  ts?: number;
}

/** Storage interface for `PseudonymizingRedactor({ vault })`, e.g. a database
 * or KMS-backed store. Methods may be sync or async. */
export interface VaultBackend {
  store(token: string, value: string, cat: string, sessionId: string): void | Promise<void>;
  get(token: string): VaultRecord | null | Promise<VaultRecord | null>;
  deleteBySession(sessionId: string): number | Promise<number>;
}

const DECRYPT_ERROR = "could not decrypt vault record -- wrong vault_key, or the vault file is corrupted";

function readRows(file: string): Array<{ token: string; ct: string }> {
  if (!fs.existsSync(file)) return [];
  return fs
    .readFileSync(file, "utf-8")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l));
}

/** Replace `file` with `rows` atomically; the result has mode 0600. */
function writeRowsAtomic(file: string, rows: Array<{ token: string; ct: string }>): void {
  const tmp = `${file}.tmp`;
  const fd = fs.openSync(tmp, "w", 0o600);
  try {
    fs.writeSync(fd, rows.map((r) => JSON.stringify(r) + "\n").join(""));
  } finally {
    fs.closeSync(fd);
  }
  fs.chmodSync(tmp, 0o600);
  fs.renameSync(tmp, file);
}

/** Re-encrypt every record in the vault file with `newKey`, atomically.
 * Existing tokens keep resolving with the new key; tokens produced after
 * rotation differ for the same values (the token HMAC key is derived from the
 * vault key). Returns the number of records re-encrypted. */
export function rotateKey(vaultPath: string, oldKey: string | Buffer, newKey: string | Buffer): number {
  if (!fs.existsSync(vaultPath)) return 0;
  const oldF = new Fernet(deriveFernetKey(oldKey));
  const newF = new Fernet(deriveFernetKey(newKey));
  const rows = readRows(vaultPath).map((row) => {
    let plain: Buffer;
    try {
      plain = oldF.decrypt(row.ct);
    } catch {
      throw new Error("could not decrypt vault record with oldKey");
    }
    return { ...row, ct: newF.encrypt(plain) };
  });
  writeRowsAtomic(vaultPath, rows);
  return rows.length;
}

/** Append-only JSONL vault file (mode 0600), compatible with the Python
 * package. Lookups and deletions scan the file. */
export class Vault implements VaultBackend {
  private path: string;
  private fernet: Fernet;
  private writtenTokens = new Set<string>();

  constructor(vaultKey: string | Buffer, vaultPath: string) {
    this.path = vaultPath;
    this.fernet = new Fernet(deriveFernetKey(vaultKey));
    fs.mkdirSync(path.dirname(vaultPath), { recursive: true });
  }

  store(token: string, value: string, cat: string, sessionId: string): void {
    if (this.writtenTokens.has(token)) return;
    const payload: VaultRecord = { value, cat, session_id: sessionId, ts: Date.now() / 1000 };
    const ct = this.fernet.encrypt(Buffer.from(JSON.stringify(payload), "utf-8"));
    fs.appendFileSync(this.path, JSON.stringify({ token, ct }) + "\n", { encoding: "utf-8", mode: 0o600 });
    this.writtenTokens.add(token);
  }

  private decrypt(ct: string): VaultRecord {
    try {
      return JSON.parse(this.fernet.decrypt(ct).toString("utf-8"));
    } catch {
      throw new Error(DECRYPT_ERROR);
    }
  }

  get(token: string): VaultRecord | null {
    let foundCt: string | null = null;
    for (const row of readRows(this.path)) if (row.token === token) foundCt = row.ct;
    return foundCt === null ? null : this.decrypt(foundCt);
  }

  /** Every token stored under `sessionId`. */
  tokensForSession(sessionId: string): string[] {
    return readRows(this.path).filter((row) => this.decrypt(row.ct).session_id === sessionId).map((r) => r.token);
  }

  /** Erase every record stored under `sessionId`; returns how many. */
  deleteBySession(sessionId: string): number {
    const rows = readRows(this.path);
    const keep = rows.filter((row) => this.decrypt(row.ct).session_id !== sessionId);
    const deleted = rows.length - keep.length;
    if (deleted === 0) return 0;
    for (const row of rows) if (!keep.includes(row)) this.writtenTokens.delete(row.token);
    writeRowsAtomic(this.path, keep);
    return deleted;
  }
}
