/** Fernet (https://github.com/fernet/spec), byte-compatible with Python's
 * `cryptography.fernet`, so vault files are interchangeable with the Python
 * package.
 *
 * Token layout (big-endian, then base64url with padding):
 *   Version (0x80) | Timestamp (8 bytes) | IV (16) | AES-128-CBC ciphertext |
 *   HMAC-SHA256 (32, over everything before it)
 * The 32-byte key splits into a signing key (bytes 0-15) and an encryption
 * key (bytes 16-31). */
import crypto from "node:crypto";

const VERSION = 0x80;

function b64urlEncode(buf: Buffer): string {
  return buf.toString("base64").replace(/\+/g, "-").replace(/\//g, "_");
}

function b64urlDecode(s: string): Buffer {
  let t = s.replace(/-/g, "+").replace(/_/g, "/");
  while (t.length % 4 !== 0) t += "=";
  return Buffer.from(t, "base64");
}

export class Fernet {
  private signingKey: Buffer;
  private encryptionKey: Buffer;

  /** `key`: a 32-byte Fernet key, base64url-encoded (with padding) --
   * as produced by `generateVaultKey()` / `deriveFernetKey()`. */
  constructor(key: string | Buffer) {
    const raw = typeof key === "string" ? b64urlDecode(key) : key;
    if (raw.length !== 32) throw new Error("Fernet key must decode to exactly 32 bytes");
    this.signingKey = raw.subarray(0, 16);
    this.encryptionKey = raw.subarray(16, 32);
  }

  encrypt(data: Buffer, now: number = Math.floor(Date.now() / 1000), iv?: Buffer): string {
    const ivBuf = iv ?? crypto.randomBytes(16);
    const cipher = crypto.createCipheriv("aes-128-cbc", this.encryptionKey, ivBuf);
    const ciphertext = Buffer.concat([cipher.update(data), cipher.final()]);

    const tsBuf = Buffer.alloc(8);
    tsBuf.writeBigUInt64BE(BigInt(now), 0);

    const payload = Buffer.concat([Buffer.from([VERSION]), tsBuf, ivBuf, ciphertext]);
    const hmac = crypto.createHmac("sha256", this.signingKey).update(payload).digest();
    return b64urlEncode(Buffer.concat([payload, hmac]));
  }

  decrypt(token: string, ttl?: number): Buffer {
    const data = b64urlDecode(token);
    if (data.length < 1 + 8 + 16 + 32) throw new Error("invalid Fernet token (too short)");
    const version = data[0];
    if (version !== VERSION) throw new Error("invalid Fernet token (bad version)");
    const ts = Number(data.readBigUInt64BE(1));
    const iv = data.subarray(9, 25);
    const hmacTag = data.subarray(data.length - 32);
    const payload = data.subarray(0, data.length - 32);
    const ciphertext = data.subarray(25, data.length - 32);

    const expectedHmac = crypto.createHmac("sha256", this.signingKey).update(payload).digest();
    if (!crypto.timingSafeEqual(hmacTag, expectedHmac)) {
      throw new Error("invalid Fernet token (bad signature)");
    }
    if (ttl !== undefined) {
      const now = Math.floor(Date.now() / 1000);
      if (ts + ttl < now) throw new Error("Fernet token expired");
    }
    const decipher = crypto.createDecipheriv("aes-128-cbc", this.encryptionKey, iv);
    return Buffer.concat([decipher.update(ciphertext), decipher.final()]);
  }

  static generateKey(): string {
    return b64urlEncode(crypto.randomBytes(32));
  }
}
