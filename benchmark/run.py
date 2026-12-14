"""python benchmark/run.py <detector> [--limit N] -> benchmark/results/{preds,timing}/<detector>.*"""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from detectors import get, noncore

BENCH = Path(__file__).resolve().parent
EVAL = Path(os.environ.get("AGNOST_EVAL_SET", BENCH / "data/eval_set.jsonl"))
name = sys.argv[1]
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
docs = [json.loads(l) for l in open(EVAL)]
if limit:
    docs = docs[::max(1, len(docs) // limit)][:limit]

t0 = time.time()
det = get(name)
load_s = time.time() - t0
texts = [d["text"] for d in docs]
det.predict(texts[:3])  # warm-up

(BENCH / "results/preds").mkdir(parents=True, exist_ok=True)
(BENCH / "results/timing").mkdir(parents=True, exist_ok=True)
out = BENCH / f"results/preds/{name}{'.sample' if limit else ''}.jsonl"
batch = 16 if name.startswith("claude") else 1
t1 = time.time()
per_doc = []
with open(out, "w") as f:
    for i in range(0, len(docs), batch):
        tb = time.time()
        preds = det.predict(texts[i:i + batch])
        dt = (time.time() - tb) / len(preds)
        for d, p in zip(docs[i:i + batch], preds):
            kept = [(s, e, l) for s, e, l in p if not noncore(str(l)) and e > s]
            f.write(json.dumps({"id": d["id"], "spans": kept, "dropped": len(p) - len(kept)}) + "\n")
            per_doc.append(dt)
        if (i // batch) % 100 == 0:
            print(f"{name}: {i + len(preds)}/{len(docs)} {time.time() - t1:.0f}s", flush=True)
total = time.time() - t1
chars = sum(len(t) for t in texts)
per_doc.sort()
timing = {"name": name, "docs": len(docs), "chars": chars, "load_s": load_s, "total_s": total,
          "ms_per_1k_chars": 1000 * total / (chars / 1000), "p50_ms_doc": 1000 * per_doc[len(per_doc) // 2],
          "p95_ms_doc": 1000 * per_doc[int(len(per_doc) * 0.95)]}
if hasattr(det, "usage"):
    timing["usage"] = det.usage
json.dump(timing, open(BENCH / f"results/timing/{name}{'.sample' if limit else ''}.json", "w"), indent=1)
print(json.dumps(timing))
