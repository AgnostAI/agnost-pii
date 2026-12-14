/** Resolves the local directory holding the ONNX model files, downloading
 * them from Hugging Face (AgnostAI/agnost-pii) on first use. Order:
 * explicit `onnxDir` > `$AGNOST_PII_ONNX_DIR` > ~/.cache/agnost-pii/onnx/<revision>.
 *
 * Downloads are pinned to the model revision this package version was tested
 * against, and every model file is checked against a pinned SHA-256 before
 * use. `$AGNOST_PII_HF_ENDPOINT` points downloads at a mirror;
 * `AGNOST_PII_SKIP_VERIFY=1` disables checksum verification. */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

export const HF_MODEL_REVISION = "10d1632ddc962972b33c329b57c1445506ff4c47";

/** SHA-256 of each model file at `HF_MODEL_REVISION`. */
export const MODEL_SHA256: Readonly<Record<string, string>> = {
  "tokenizer.json": "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
  "thresholds.json": "3f582461ff22520c338e5f2ae0636ecf01c86ecbb6bfeff9b7bc216482e3a22e",
  "model.onnx": "78a7e5081d03e04792c05f27eebead0db1180ac980e04a4dd9dafed4e1704d94",
  "model.onnx.data": "fe8d272c1e3dbf153fdc784c872a7918cd59596c58c74ad751016f58876397a2",
  "model_int8.onnx": "15f6e102df47965c351241426ef3e1b988cd4ac655fd6ec45583b0103153d652",
  "model_int8_mixed.onnx": "79cf2b6096625c434f98b5abdfdcc76b3cdeb179216dfb14bdc03547ad13ca48",
};

/** Files that live at the repo root on Hugging Face rather than under `onnx/`. */
const ROOT_FILES = new Set(["tokenizer.json", "thresholds.json"]);

const skipVerify = () => process.env.AGNOST_PII_SKIP_VERIFY === "1";

function resolveBase(): string {
  const endpoint = (process.env.AGNOST_PII_HF_ENDPOINT || "https://huggingface.co").replace(/\/+$/, "");
  return `${endpoint}/AgnostAI/agnost-pii/resolve/${HF_MODEL_REVISION}`;
}

export function cacheDir(): string {
  return path.join(os.homedir(), ".cache", "agnost-pii", "onnx", HF_MODEL_REVISION.slice(0, 12));
}

function checksumError(file: string, expected: string, actual: string): Error {
  return new Error(
    `Checksum mismatch for model file ${file}: expected sha256 ${expected}, got ${actual}. ` +
      "The file is corrupted or has been modified. Delete it to re-download, or set " +
      "AGNOST_PII_SKIP_VERIFY=1 to skip verification (not recommended)."
  );
}

async function sha256File(file: string): Promise<string> {
  const hash = crypto.createHash("sha256");
  for await (const chunk of fs.createReadStream(file)) hash.update(chunk as Buffer);
  return hash.digest("hex");
}

const verifiedFiles = new Set<string>();

/** Check `file` against the pinned SHA-256 for `filename` (once per process
 * per path/size/mtime). Files not in `MODEL_SHA256` are not checked. */
export async function verifyModelFile(file: string, filename = path.basename(file)): Promise<void> {
  const expected = MODEL_SHA256[filename];
  if (!expected || skipVerify()) return;
  const st = fs.statSync(file);
  const key = `${path.resolve(file)}|${st.size}|${st.mtimeMs}`;
  if (verifiedFiles.has(key)) return;
  const actual = await sha256File(file);
  if (actual !== expected) throw checksumError(file, expected, actual);
  verifiedFiles.add(key);
}

async function downloadFile(filename: string, destPath: string): Promise<void> {
  const repoPath = ROOT_FILES.has(filename) ? filename : `onnx/${filename}`;
  const url = `${resolveBase()}/${repoPath}`;
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to download model file "${filename}" from ${url}: ${res.status} ${res.statusText}`);
  }
  fs.mkdirSync(path.dirname(destPath), { recursive: true });
  const body = Buffer.from(await res.arrayBuffer());
  const tmp = `${destPath}.part`;
  fs.writeFileSync(tmp, body);
  const expected = MODEL_SHA256[filename];
  if (expected && !skipVerify()) {
    const actual = crypto.createHash("sha256").update(body).digest("hex");
    if (actual !== expected) {
      fs.rmSync(tmp, { force: true });
      throw checksumError(url, expected, actual);
    }
  }
  fs.renameSync(tmp, destPath);
  const st = fs.statSync(destPath);
  verifiedFiles.add(`${path.resolve(destPath)}|${st.size}|${st.mtimeMs}`);
}

/** Files needed to run one ONNX export. `model.onnx` (fp32) keeps its
 * weights in a separate `model.onnx.data`. */
export function filesNeededFor(onnxFile: string): string[] {
  const files = [onnxFile, "tokenizer.json", "thresholds.json"];
  if (onnxFile === "model.onnx") files.push("model.onnx.data");
  return files;
}

/** Download (if missing) and verify the files for `onnxFile` into `dir`.
 * The result works as `onnxDir` / `$AGNOST_PII_ONNX_DIR`, e.g. offline. */
export async function downloadModel(dir: string, onnxFile = "model.onnx"): Promise<string> {
  for (const filename of filesNeededFor(onnxFile)) {
    const dest = path.join(dir, filename);
    if (fs.existsSync(dest)) await verifyModelFile(dest, filename);
    else await downloadFile(filename, dest);
  }
  return dir;
}

export async function resolveOnnxDir(requestedDir: string | undefined, onnxFile: string): Promise<string> {
  const localDir = requestedDir || process.env.AGNOST_PII_ONNX_DIR;
  if (localDir) {
    for (const filename of filesNeededFor(onnxFile)) {
      const file = path.join(localDir, filename);
      if (fs.existsSync(file)) await verifyModelFile(file, filename);
    }
    return localDir;
  }
  return downloadModel(cacheDir(), onnxFile);
}
