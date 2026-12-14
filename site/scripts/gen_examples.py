"""Generate the site's demo examples by running the real agnost-pii package.
Output: site/examples.js. All inputs are synthetic."""
import json
from pathlib import Path
from agnost_pii import Redactor
from agnost_pii.fields import KEEP, field_rule

r = Redactor()
DISP = {"ID_NUMBER": "ID"}

EXAMPLES = [
    {"id": "tool", "title": "Tool call", "kind": "json", "caption": "OpenAI-style tool call. IDs are kept so the trace stays debuggable.",
     "data": {"id": "call_8f2k1xQm", "type": "function", "function": {"name": "create_support_ticket", "arguments": json.dumps({
         "customer_name": "Priya Raman", "email": "priya.raman@northwind.io", "phone": "+1 (415) 555-0199",
         "shipping_address": "2213 Larkin Street, San Francisco, CA 94109", "order_id": "W3916020",
         "message": "Hi, my card ending 4417 was charged twice. Please call me back."})}}},
    {"id": "sql", "title": "SQL result", "kind": "text", "caption": "A database tool returning rows into the agent's context.",
     "text": "SELECT id, full_name, email, dob, ssn FROM patients WHERE clinic_id = 12 LIMIT 3;\n\n id  | full_name        | email                      | dob        | ssn\n-----+------------------+----------------------------+------------+-------------\n 881 | Marcus Webb      | m.webb@gmail.com           | 1984-03-12 | 521-44-9087\n 882 | Sofia Rossi      | sofia.rossi@outlook.com    | 1991-07-30 | 334-12-5561\n 883 | Daniel Okafor    | dokafor@proton.me          | 1979-11-02 | 612-90-1123\n(3 rows)"},
    {"id": "stack", "title": "Stack trace", "kind": "text", "caption": "Credentials and user data leak into exceptions all the time.",
     "text": "Traceback (most recent call last):\n  File \"/srv/app/billing/sync.py\", line 214, in push_invoice\n    conn = psycopg.connect(\"postgresql://billing_svc:Qx7!vR2pLm9@db-prod-3.internal:5432/billing\")\n  File \"/srv/app/billing/sync.py\", line 230, in push_invoice\n    raise SyncError(f\"invoice 88213 failed for jane.doe@acme.com (acct 0047-2210-8812)\")\nbilling.errors.SyncError: invoice 88213 failed for jane.doe@acme.com (acct 0047-2210-8812)"},
    {"id": "env", "title": ".env dump", "kind": "text", "caption": "An agent that cats a config file puts every secret in the trace.",
     "text": "$ cat .env\nNODE_ENV=production\nPORT=8080\nDATABASE_URL=postgres://admin:hunter2-Prod!@10.0.4.12:5432/core\nOPENAI_API_KEY=sk-proj-Xk29fLq8Rt7vPm2nWc4ZbH6yJd1sUe5aGo3iKl0QtVrNx8Mp\nSTRIPE_SECRET_KEY=sk_live_51Hq8kLmN2pQr7sTu9vWx3yZa4bCd6eFg\nAWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE\nSENTRY_DSN=https://4f2a91c7@o44123.ingest.sentry.io/552113\nADMIN_EMAIL=ops-lead@acme.com"},
    {"id": "voice", "title": "Voice transcript", "kind": "text", "caption": "Speech-to-text turns: spoken digits and spelled-out details.",
     "text": "Agent: Thanks for calling Acme Health, can I get your name?\nCaller: Yeah it's Hannah Schmidt.\nAgent: And your date of birth?\nCaller: March twelfth, nineteen eighty four. Actually it's on file as 03/12/1984.\nAgent: Best number to reach you?\nCaller: four one five, five five five, zero one four seven.\nAgent: Great, and the email on the account?\nCaller: hannah dot schmidt at gmail dot com."},
    {"id": "span", "title": "OTel span", "kind": "json", "caption": "Span attributes as an exporter sees them. Usage metrics, model names and IDs pass through.",
     "data": {"gen_ai.request.model": "gpt-4o", "gen_ai.response.id": "chatcmpl-AbX92kQ", "agnost.user_id": "u_88213",
              "gen_ai.prompt": "Draft a reply to Liam Murphy (liam.murphy@contoso.com) about his refund of $129.",
              "gen_ai.completion": "Hi Liam, I've processed your $129 refund. It should reach your card within 5 business days.",
              "gen_ai.usage.input_tokens": "812", "ai.response.msToFinish": "1843.6", "session.id": "9b2c1e4a-1f3d-4e8a-9c7b-2d4f6a8e0b1c"}},
]

counters, seen = {}, {}


def number(cat, value):
    d = DISP.get(cat, cat)
    if (d, value) not in seen:
        counters[d] = counters.get(d, 0) + 1
        seen[(d, value)] = counters[d]
    return f"[{d}_{seen[(d, value)]}]"


def segments(text, field=None):
    _, spans = r.redact(text, field=field)
    out, last = [], 0
    for s, e, c in spans:
        if s > last:
            out.append({"t": text[last:s]})
        out.append({"t": text[s:e], "cat": c, "ph": number(c, text[s:e])})
        last = e
    if last < len(text):
        out.append({"t": text[last:]})
    return out


def walk(obj, key=None, parent=None):
    if isinstance(obj, dict):
        return {"dict": [[k, walk(v, k, key)] for k, v in obj.items()]}
    if isinstance(obj, list):
        return {"list": [walk(v, key, parent) for v in obj]}
    if isinstance(obj, str):
        s = obj.strip()
        if s[:1] == "{":
            try:
                return {"jsonstr": walk(json.loads(s), key, parent)}
            except ValueError:
                pass
        field = f"{parent}.{key}" if parent and key in ("id",) else key
        kept = field_rule(field, obj) == KEEP if field else False
        return {"str": segments(obj, field=field), "kept": kept}
    return {"lit": obj}


out = []
for ex in EXAMPLES:
    counters.clear(); seen.clear()
    item = {k: ex[k] for k in ("id", "title", "kind", "caption")}
    item["body"] = walk(ex["data"]) if ex["kind"] == "json" else {"str": segments(ex["text"])}
    out.append(item)

Path(__file__).resolve().parent.parent.joinpath("examples.js").write_text(
    "// Generated by scripts/gen_examples.py from agnost-pii output. Do not edit.\nwindow.EXAMPLES = " + json.dumps(out, ensure_ascii=False, indent=1) + ";\n")
for ex in out:
    def collect(n, acc):
        if "str" in n: acc += [(s["cat"], s["t"]) for s in n["str"] if "cat" in s]
        for k in ("dict",):
            for _, v in n.get(k, []): collect(v, acc)
        for v in n.get("list", []): collect(v, acc)
        if "jsonstr" in n: collect(n["jsonstr"], acc)
        return acc
    print(ex["id"], collect(ex["body"], []))
