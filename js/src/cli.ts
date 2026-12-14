#!/usr/bin/env node
/** `agnost-pii download <dir> [--onnx-file model.onnx]`: fetch and verify the
 * pinned model files into <dir> for offline use (pass it as `onnxDir` or set
 * `AGNOST_PII_ONNX_DIR`). */
import path from "node:path";
import { downloadModel, HF_MODEL_REVISION } from "./modelCache.js";

const USAGE = "usage: agnost-pii download <dir> [--onnx-file model.onnx]";

async function main(argv: string[]): Promise<number> {
  const [command, ...rest] = argv;
  if (command !== "download") {
    console.error(USAGE);
    return 2;
  }
  let dir: string | undefined;
  let onnxFile = "model.onnx";
  for (let i = 0; i < rest.length; i++) {
    if (rest[i] === "--onnx-file") onnxFile = rest[++i];
    else if (!dir) dir = rest[i];
  }
  if (!dir || !onnxFile) {
    console.error(USAGE);
    return 2;
  }
  const out = await downloadModel(path.resolve(dir), onnxFile);
  console.log(`Model files (revision ${HF_MODEL_REVISION.slice(0, 12)}) verified in ${out}`);
  return 0;
}

main(process.argv.slice(2)).then(
  (code) => process.exit(code),
  (err) => {
    console.error(err instanceof Error ? err.message : err);
    process.exit(1);
  }
);
