"""Print the leaderboard table from benchmark/results/preds/*.jsonl.

F2 (clean) leaves out datasets from a model's own training-data family.
Eval set path: $AGNOST_EVAL_SET (default benchmark/data/eval_set.jsonl).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score import score

BENCH = Path(__file__).resolve().parent
EVAL = Path(os.environ.get("AGNOST_EVAL_SET", BENCH / "data/eval_set.jsonl"))
docs = [json.loads(l) for l in open(EVAL)]
byid = {d["id"]: d for d in docs}
public_ids = set(byid)

CONTAM = {
    "agnost-pii": ["nemotron", "gretel_finance"],
    "openmed-pf-nemotron-v2": ["nemotron"],
    "openmed-pf-multilingual-v2": ["nemotron"],
    "rampart": [],
    "rampart-full": [],
    "piiranha": [],
    "deberta-ai4privacy": [],
}

ROWS = [  # (pred-file stem, display name)
    ("claude-opus-5-5", "Claude Opus 5.5 (reference)"),
    ("claude-haiku-5-5", "Claude Haiku 5.5 (reference)"),
    ("agnost-pii", "Agnost PII"),
    ("nvidia-gliner-pii", "NVIDIA GLiNER-PII"),
    ("openmed-pii-434m", "OpenMed PII SuperClinical 434M"),
    ("openai-privacy-filter", "OpenAI Privacy Filter"),
    ("gliner2-pii", "GLiNER2-PII (Fastino)"),
    ("openmed-pf-multilingual-v2", "OpenMed privacy-filter-multilingual-v2"),
    ("knowledgator-gliner-pii-large", "Knowledgator GLiNER-PII large"),
    ("openmed-pf-nemotron-v2", "OpenMed privacy-filter-nemotron-v2"),
    ("deberta-ai4privacy", "DeBERTa-v3 ai4privacy (Isotonic)"),
    ("urchade-gliner-multi-pii", "urchade gliner_multi_pii-v1"),
    ("rampart", "Rampart (model only)"),
    ("piiranha", "Piiranha v1"),
    ("presidio", "Presidio (default, spaCy lg)"),
    ("rampart-full", "Rampart (rules + model, as shipped)"),
    ("regex", "Regex baseline"),
]


def load_preds(name):
    path = BENCH / f"results/preds/{name}.jsonl"
    preds = {}
    for l in open(path):
        r = json.loads(l)
        if r["id"] in public_ids:
            preds[r["id"]] = [tuple(s) for s in r["spans"]]
    return preds


ROWS = [(n, d) for n, d in ROWS if (BENCH / f"results/preds/{n}.jsonl").exists()]
results = {}
for name, _ in ROWS:
    preds = load_preds(name)
    gold = [byid[i] for i in preds]
    macro, per = score(gold, preds)
    clean_ds = [ds for ds in per if ds not in CONTAM.get(name, [])]
    f2_clean = sum(per[ds]["f2"] for ds in clean_ds) / len(clean_ds)
    results[name] = {"macro": macro, "f2_clean": f2_clean, "per": per}

order = sorted(ROWS, key=lambda r: -results[r[0]]["f2_clean"])

print("| # | Redactor | Recall | Precision | F2 | F2 (clean) | F2 (agent_traces) |")
print("|---|---|---|---|---|---|---|")
for i, (name, disp) in enumerate(order, 1):
    m = results[name]["macro"]
    at = results[name]["per"]["agent_traces"]["f2"]
    print(f"| {i} | {disp} | {m['recall']*100:.0f}% | {m['precision']*100:.0f}% "
          f"| {m['f2']:.2f} | {results[name]['f2_clean']:.2f} | {at:.2f} |")
