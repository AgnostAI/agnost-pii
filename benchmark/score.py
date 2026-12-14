"""Score every benchmark/results/preds/*.jsonl against the eval set.

Redaction view: a predicted span's label doesn't matter, only which characters
get masked. Gold spans in CORE categories must be masked; gold IGNORE spans
(city, company, generic date, age...) are neutral; everything else masked is a
false positive (over-redaction). Whitespace never counts.

Metrics per dataset (micro over chars / entities in that dataset):
  recall      share of core-PII characters masked
  precision   masked chars that were PII / masked chars (neutral chars excluded)
  f2          recall-weighted F (missing PII is worse than over-masking)
  leak_free   share of core entities masked completely (no character left)
  fp_free_docs share of PII-free docs where something got masked
Headline = macro average over datasets.
"""
import json, os, sys
from collections import defaultdict
from pathlib import Path

BENCH = Path(__file__).resolve().parent
EVAL = Path(os.environ.get("AGNOST_EVAL_SET", BENCH / "data/eval_set.jsonl"))
CORE = ["NAME", "EMAIL", "PHONE", "ADDRESS", "ID_NUMBER", "SECRET", "ONLINE_ID", "DOB"]


def f(p, r, b=2):
    return 0.0 if p + r == 0 else (1 + b * b) * p * r / (b * b * p + r)


def score(docs, preds):
    agg = defaultdict(lambda: defaultdict(float))
    for d in docs:
        t, ds = d["text"], d["dataset"]
        n = len(t)
        core = bytearray(n); ign = bytearray(n); pm = bytearray(n)
        for s in d["spans"]:
            arr = ign if s["cat"] == "IGNORE" else core
            for i in range(s["start"], s["end"]):
                arr[i] = 1
        for s, e, _ in preds.get(d["id"], []):
            for i in range(max(0, s), min(n, e)):
                pm[i] = 1
        a = agg[ds]
        tp = fp = gold = 0
        for i in range(n):
            if t[i].isspace():
                continue
            if core[i]:
                gold += 1
                tp += pm[i]
            elif pm[i] and not ign[i]:
                fp += 1
        a["tp"] += tp; a["fp"] += fp; a["gold"] += gold
        has_pii = gold > 0
        if not has_pii:
            a["free_docs"] += 1
            a["free_docs_hit"] += 1 if fp > 0 else 0
        for s in d["spans"]:
            if s["cat"] == "IGNORE":
                continue
            idx = [i for i in range(s["start"], s["end"]) if not t[i].isspace()]
            if not idx:
                continue
            cov = sum(pm[i] for i in idx) / len(idx)
            a["ent"] += 1; a["ent_full"] += cov == 1.0; a["ent_half"] += cov >= 0.5
            a[f"ent_{s['cat']}"] += 1; a[f"full_{s['cat']}"] += cov == 1.0
    res = {}
    for ds, a in agg.items():
        r = a["tp"] / a["gold"] if a["gold"] else 0
        p = a["tp"] / (a["tp"] + a["fp"]) if a["tp"] + a["fp"] else 0
        res[ds] = {"recall": r, "precision": p, "f2": f(p, r), "f1": f(p, r, 1),
                   "leak_free": a["ent_full"] / a["ent"] if a["ent"] else 0,
                   "fp_free_docs": a["free_docs_hit"] / a["free_docs"] if a["free_docs"] else None,
                   "n_free_docs": a["free_docs"],
                   "cat": {c: (a[f"full_{c}"], a[f"ent_{c}"]) for c in CORE if a[f"ent_{c}"]}}
    keys = ["recall", "precision", "f2", "f1", "leak_free"]
    macro = {k: sum(v[k] for v in res.values()) / len(res) for k in keys}
    free = [(agg[ds]["free_docs_hit"], agg[ds]["free_docs"]) for ds in agg]
    macro["fp_free_docs"] = sum(h for h, _ in free) / max(1, sum(n for _, n in free))
    cat = defaultdict(lambda: [0, 0])
    for v in res.values():
        for c, (full, tot) in v["cat"].items():
            cat[c][0] += full; cat[c][1] += tot
    macro["cat"] = {c: full / tot for c, (full, tot) in cat.items()}
    # precision only where gold labels are complete (SPY and Gretel leave real PII unlabelled)
    full_lab = [ds for ds in res if ds not in ("spy_legal", "spy_medical", "gretel_finance")]
    macro["precision_complete"] = sum(res[ds]["precision"] for ds in full_lab) / len(full_lab)
    return macro, res


if __name__ == "__main__":
    docs = [json.loads(l) for l in open(EVAL)]
    suffix = ".sample.jsonl" if "--sample" in sys.argv else ".jsonl"
    allres = {}
    for pf in sorted((BENCH / "results/preds").glob("*" + suffix)):
        name = pf.name[: -len(suffix)]
        if suffix == ".jsonl" and name.endswith(".sample"):
            continue
        preds = {}
        for l in open(pf):
            x = json.loads(l)
            preds[x["id"]] = x["spans"]
        sub = [d for d in docs if d["id"] in preds]
        macro, per = score(sub, preds)
        tp = BENCH / f"results/timing/{name}{'.sample' if suffix != '.jsonl' else ''}.json"
        timing = json.load(open(tp)) if tp.exists() else {}
        allres[name] = {"macro": macro, "per_dataset": per, "timing": timing, "n_docs": len(sub)}
        print(f"{name:32s} docs={len(sub):5d} R={macro['recall']:.3f} P={macro['precision']:.3f} F2={macro['f2']:.3f} "
              f"leakfree={macro['leak_free']:.3f} FPfree={macro['fp_free_docs']:.2f} "
              f"ms/1k={timing.get('ms_per_1k_chars', 0):.1f}")
    if suffix == ".jsonl":
        json.dump(allres, open(BENCH / "results/scores.json", "w"), indent=1)
