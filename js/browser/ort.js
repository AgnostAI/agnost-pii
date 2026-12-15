// Stand-in for onnxruntime-node: same API surface the Predictor uses, backed
// by onnxruntime-web (WebAssembly, single-threaded so no COOP/COEP headers
// are needed). Model bytes come from the in-memory file system.
import * as ortWeb from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
import { existsSync, readBytes } from "./fs.js";
import { basename } from "./path.js";

ortWeb.env.wasm.numThreads = 1;

export const Tensor = ortWeb.Tensor;

export const InferenceSession = {
  create(onnxPath) {
    const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    // fp32 model.onnx keeps its weights in a sibling model.onnx.data file.
    const dataPath = `${onnxPath}.data`;
    if (existsSync(dataPath)) opts.externalData = [{ path: basename(dataPath), data: readBytes(dataPath) }];
    return ortWeb.InferenceSession.create(readBytes(onnxPath), opts);
  },
};
