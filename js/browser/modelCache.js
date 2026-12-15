// Browser replacement for src/modelCache.ts as imported by the Redactor. The
// worker downloads and verifies the files itself (with progress and the Cache
// API), so resolving the model directory is just a lookup.
export { HF_MODEL_REVISION, MODEL_SHA256 } from "../src/modelCache.ts";

export const MODEL_DIR = "/model";

export async function resolveOnnxDir() {
  return MODEL_DIR;
}
