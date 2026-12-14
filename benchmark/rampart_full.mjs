// Rampart as shipped (heuristics + classifier + default policy).
// cd benchmark && npm install @nationaldesignstudio/rampart && node rampart_full.mjs
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
const { createGuard, applyPolicy, KEEP_LABELS } = await import("@nationaldesignstudio/rampart");

const bench = path.dirname(fileURLToPath(import.meta.url));
const evalPath = process.env.AGNOST_EVAL_SET ?? path.join(bench, "data/eval_set.jsonl");
const docs = fs.readFileSync(evalPath, "utf8").trim().split("\n").map(JSON.parse);
const name = "rampart-full";
for (const d of ["results/preds", "results/timing"]) fs.mkdirSync(path.join(bench, d), { recursive: true });

const t0 = Date.now();
const guard = await createGuard({ device: "cpu" });
const load_s = (Date.now() - t0) / 1000;
await guard.detect(docs[0].text);
const out = fs.openSync(path.join(bench, `results/preds/${name}.jsonl`), "w");
const per = [];
const t1 = Date.now();
for (const d of docs) {
  const tb = Date.now();
  const spans = applyPolicy(await guard.detect(d.text), KEEP_LABELS);
  per.push(Date.now() - tb);
  fs.writeSync(out, JSON.stringify({ id: d.id, spans: spans.map((s) => [s.start, s.end, s.label]), dropped: 0 }) + "\n");
}
const total_s = (Date.now() - t1) / 1000;
const chars = docs.reduce((a, d) => a + d.text.length, 0);
per.sort((a, b) => a - b);
const timing = { name, docs: docs.length, chars, load_s, total_s, ms_per_1k_chars: (1000 * total_s) / (chars / 1000),
  p50_ms_doc: per[Math.floor(per.length / 2)], p95_ms_doc: per[Math.floor(per.length * 0.95)] };
fs.writeFileSync(path.join(bench, `results/timing/${name}.json`), JSON.stringify(timing, null, 1));
console.log(JSON.stringify(timing));
