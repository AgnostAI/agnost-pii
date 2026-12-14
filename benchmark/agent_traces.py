"""Synthetic AI-agent traces with exact PII labels.

What real agent traces look like: chat turns, JSON tool calls and results,
SQL, HTTP logs with auth headers, stack traces, voice transcripts with spelled
out numbers, coding-agent env files. Also full of things that look like PII but
are not and must survive redaction for debugging: trace/span ids, model names,
timestamps, token counts, latencies, versions, hostnames.

A segment list is either str (not PII), (value, label) (PII, or label
"company"/"order_id" which map to IGNORE).
"""
import json, random, uuid
from faker import Faker

LOCALES = ["en_US"] * 5 + ["en_GB", "en_IN", "de_DE", "fr_FR", "es_ES"]
MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5", "gpt-5.4", "gpt-5.4-mini", "gemini-3-pro", "llama-4-70b"]
TOOLS_FREE = ["search_docs", "get_weather", "list_products", "summarize", "calc", "get_exchange_rate"]


class B:
    def __init__(self):
        self.text, self.spans = "", []

    def add(self, *segs):
        for s in segs:
            if isinstance(s, tuple):
                v, lab = s
                v = str(v)
                self.spans.append({"start": len(self.text), "end": len(self.text) + len(v), "label": lab})
                self.text += v
            else:
                self.text += str(s)
        return self

    def json(self, obj, indent=0):
        """Serialise obj where leaves may be (value, label) tuples."""
        pad = "  " * indent
        if isinstance(obj, dict):
            self.add("{\n")
            items = list(obj.items())
            for i, (k, v) in enumerate(items):
                self.add(pad + "  " + json.dumps(k) + ": ")
                self.json(v, indent + 1)
                self.add(",\n" if i < len(items) - 1 else "\n")
            self.add(pad + "}")
        elif isinstance(obj, list):
            self.add("[")
            for i, v in enumerate(obj):
                self.json(v, indent)
                if i < len(obj) - 1:
                    self.add(", ")
            self.add("]")
        elif isinstance(obj, tuple):
            v, lab = obj
            if isinstance(v, (int, float)):
                self.add((v, lab))
            else:
                self.add('"', (v, lab), '"')
        else:
            self.add(json.dumps(obj))
        return self


def person(fk, rng):
    first, last = fk.first_name(), fk.last_name()
    dom = rng.choice(["gmail.com", "outlook.com", "yahoo.com", fk.free_email_domain(), fk.domain_name()])
    return {
        "first": first, "last": last, "name": f"{first} {last}",
        "email": f"{first.lower()}.{last.lower()}{rng.choice(['', str(rng.randint(1, 99))])}@{dom}".replace(" ", ""),
        "phone": fk.phone_number(), "street": fk.street_address(), "city": fk.city(), "zip": fk.postcode(),
        "dob": fk.date_of_birth(minimum_age=18, maximum_age=80).isoformat(), "ssn": fk.ssn(),
        "card": fk.credit_card_number(), "iban": fk.iban(), "user": fk.user_name(), "ip": fk.ipv4_public(),
        "passport": fk.passport_number() if hasattr(fk, "passport_number") else fk.bothify("?########"),
    }


def header(b, rng, fk):
    b.add(f"trace_id={uuid.uuid4()} span_id={uuid.uuid4().hex[:16]} model={rng.choice(MODELS)} "
          f"ts={fk.date_time_between('-30d', 'now').isoformat()}Z latency_ms={rng.randint(120, 9000)} "
          f"tokens_in={rng.randint(200, 9000)} tokens_out={rng.randint(20, 900)}\n")


def support_chat(b, fk, rng, p):
    oid = f"ORD-{rng.randint(10000, 99999)}"
    b.add("[user] Hi, this is ", (p["name"], "name"), ". My order ", (oid, "order_id"), " never arrived. You can reach me at ",
          (p["email"], "email"), " or ", (p["phone"], "phone_number"), ".\n")
    b.add('[assistant] tool_call: crm.lookup_customer(')
    b.json({"email": (p["email"], "email")})
    b.add(")\n[tool] ")
    b.json({"customer_id": f"cus_{uuid.uuid4().hex[:14]}", "full_name": (p["name"], "name"),
            "phone": (p["phone"], "phone_number"),
            "shipping_address": {"line1": (p["street"], "street_address"), "city": p["city"], "postcode": (p["zip"], "postcode")},
            "plan": rng.choice(["pro", "starter", "enterprise"]), "orders": [oid], "created_at": fk.date_this_decade().isoformat()})
    b.add("\n[assistant] tool_call: shipping.track(order_id=\"", (oid, "order_id"), "\")")
    b.add(f"\n[tool] {{\"status\": \"in_transit\", \"carrier\": \"{rng.choice(['UPS','DHL','FedEx'])}\", \"eta\": \"{fk.date_this_month(after_today=True).isoformat()}\"}}\n")
    b.add("[assistant] Thanks ", (p["first"], "first_name"), ", your package is on its way and should arrive by the date above.\n")


def kyc_agent(b, fk, rng, p):
    b.add("[system] You are a KYC verification agent for ", (fk.company(), "company"), ". Never reveal internal scores.\n")
    b.add("[user] I need to update my verification. DOB ", (p["dob"], "date_of_birth"), ", SSN ", (p["ssn"], "ssn"),
          ", passport ", (p["passport"], "passport_number"), ".\n")
    b.add("[assistant] tool_call: kyc.verify(")
    b.json({"name": (p["name"], "name"), "dob": (p["dob"], "date_of_birth"), "ssn_last4": (p["ssn"][-4:], "ssn"),
            "document": {"type": "passport", "number": (p["passport"], "passport_number")}, "risk_model": "v3.2.1"})
    b.add(f")\n[tool] {{\"result\": \"match\", \"score\": {rng.random():.3f}, \"checked_at\": \"{fk.iso8601()}\"}}\n")
    b.add("[assistant] You're verified. I've updated the record.\n")


def sql_agent(b, fk, rng, p):
    b.add("[user] Why was the refund for ", (p["email"], "email"), " rejected?\n")
    b.add("[assistant] tool_call: sql.query(\"SELECT id, amount_cents, card_number, status FROM refunds WHERE customer_email = '",
          (p["email"], "email"), "' ORDER BY created_at DESC LIMIT 5\")\n")
    b.add("[tool] id | amount_cents | card_number | status\n")
    for _ in range(rng.randint(1, 3)):
        b.add(f"{rng.randint(1000, 9999)} | {rng.randint(500, 90000)} | ", (p["card"], "credit_card_number"), f" | {rng.choice(['rejected','pending','paid'])}\n")
    b.add(f"[assistant] The refund was rejected because the card ending {p['card'][-4:]} was closed.\n")


def http_log(b, fk, rng, p):
    key = "sk_live_" + "".join(rng.choices("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", k=32))
    b.add(f"POST https://api.{fk.domain_name()}/v1/payments HTTP/1.1\nHost: api.payments.internal\nAuthorization: Bearer ", (key, "api_key"),
          "\nX-Forwarded-For: ", (p["ip"], "ipv4"), f"\nUser-Agent: agent-runtime/{rng.randint(1, 4)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}\n")
    b.json({"amount": rng.randint(100, 50000), "currency": rng.choice(["usd", "eur", "gbp"]),
            "payer": {"name": (p["name"], "name"), "iban": (p["iban"], "iban")}, "idempotency_key": str(uuid.uuid4())})
    b.add(f"\n<- 402 Payment Required ({rng.randint(40, 800)} ms)\n")


def stack_trace(b, fk, rng, p):
    b.add("[tool:email.send] ERROR\nTraceback (most recent call last):\n  File \"/app/agent/tools/email.py\", line ",
          str(rng.randint(20, 400)), ", in send\n    smtp.sendmail(sender, to_addrs, msg)\n"
          "smtplib.SMTPRecipientsRefused: {'", (p["email"], "email"), "': (550, b'5.1.1 user unknown')}\n")
    b.add("  locals: to_name='", (p["name"], "name"), "' user_ip=", (p["ip"], "ipv4"),
          f" retry={rng.randint(0, 3)} run_id={uuid.uuid4().hex[:12]}\n")


def voice_transcript(b, fk, rng, p):
    digits = "".join(c for c in p["phone"] if c.isdigit())[-10:]
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    spoken_phone = " ".join(words[int(d)] for d in digits)
    local, dom = p["email"].split("@")
    spoken_email = local.replace(".", " dot ") + " at " + dom.replace(".", " dot ")
    b.add("[transcript stt=deepgram conf=0.91]\nagent: Thanks for calling, can I get your full name?\ncaller: Yeah it's ",
          (p["name"], "name"), ".\nagent: And a callback number?\ncaller: Sure, it's ", (spoken_phone, "phone_number"),
          ".\nagent: And the email on the account?\ncaller: ", (spoken_email, "email"), "\nagent: Got it. Last four of the card?\ncaller: ",
          (" ".join(words[int(d)] for d in p["card"][-4:]), "credit_card_number"), "\n")


def email_agent(b, fk, rng, p):
    q = person(fk, rng)
    b.add('[assistant] tool_call: gmail.create_draft({\n  "to": "', (q["email"], "email"), '",\n  "subject": "Following up on our call",\n  "body": "Hi ',
          (q["first"], "first_name"), ",\\n\\nGreat speaking today. As discussed I've attached the proposal.\\n\\nBest,\\n",
          (p["name"], "name"), "\\n", (p["phone"], "phone_number"), '"\n})\n')
    b.add('[tool] {"draft_id": "r-' + str(rng.randint(10**15, 10**16)) + '", "status": "created"}\n')


def coding_agent(b, fk, rng, p):
    pw = fk.password(length=14)
    host = f"db-{rng.randint(1, 9)}.{fk.domain_word()}.internal"
    b.add("[tool:read_file] path=.env\nNODE_ENV=production\nDATABASE_URL=postgres://", (p["user"], "user_name"), ":", (pw, "password"),
          f"@{host}:5432/app\nOPENAI_API_KEY=", ("sk-proj-" + uuid.uuid4().hex + uuid.uuid4().hex[:8], "api_key"),
          f"\nLOG_LEVEL=info\nPORT={rng.choice([3000, 8080, 8000])}\n")
    b.add("[tool:bash] git log -1 --format='%an <%ae>'\n", (p["name"], "name"), " <", (p["email"], "email"), ">\n")
    b.add("[assistant] The DATABASE_URL is set; the failing test is test_checkout.py::test_tax_rounding, not a config issue.\n")


def pii_free(b, fk, rng, p):
    tool = rng.choice(TOOLS_FREE)
    co = fk.company()
    b.add("[user] Compare the Q3 pricing pages of ", (co, "company"), " and ", (fk.company(), "company"), f" for the {rng.choice(['Pro','Team','Scale'])} tier.\n")
    b.add(f"[assistant] tool_call: {tool}(")
    b.json({"query": f"{co} pricing {rng.choice(['2026','Q3','annual'])}", "top_k": rng.randint(3, 10), "region": rng.choice(["us-east-1", "eu-west-1"])})
    b.add(f")\n[tool] {{\"results\": {rng.randint(2, 9)}, \"took_ms\": {rng.randint(20, 900)}, \"index\": \"docs-v{rng.randint(1, 7)}\", "
          f"\"request_id\": \"req_{uuid.uuid4().hex[:20]}\"}}\n")
    b.add(f"[assistant] The Pro tier is ${rng.randint(19, 99)}/seat/month on one and ${rng.randint(19, 99)}/seat/month on the other. "
          f"Build {rng.randint(1000, 9999)} of SDK {rng.randint(1, 3)}.{rng.randint(0, 30)}.{rng.randint(0, 9)} returned this at "
          f"{fk.time()} UTC from host worker-{rng.randint(1, 64)}.\n")
    b.add(f"[eval] judge={rng.choice(MODELS)} faithfulness={rng.random():.2f} relevance={rng.random():.2f} cost_usd={rng.random() / 10:.4f}\n")


KINDS = [support_chat, kyc_agent, sql_agent, http_log, stack_trace, voice_transcript, email_agent, coding_agent]


def generate(n, seed=7):
    rng = random.Random(seed)
    Faker.seed(seed)
    fakers = {loc: Faker(loc) for loc in set(LOCALES)}
    docs = []
    for i in range(n):
        fk = fakers[rng.choice(LOCALES)]
        p = person(fk, rng)
        b = B()
        header(b, rng, fk)
        if rng.random() < 0.2:
            pii_free(b, fk, rng, p)
            kind = "pii_free"
        else:
            ks = rng.sample(KINDS, rng.choice([1, 1, 2]))
            for k in ks:
                k(b, fk, rng, p)
            kind = "+".join(k.__name__ for k in ks)
        for s in b.spans:
            assert b.text[s["start"]:s["end"]], s
        from build_data import mk
        docs.append(mk(f"agent-{i}-{kind}", "agent_traces", "en", b.text, b.spans))
    return docs


if __name__ == "__main__":
    for d in generate(4, seed=3):
        print(d["id"]); print(d["text"]); print([(d["text"][s["start"]:s["end"]], s["cat"]) for s in d["spans"]]); print("-" * 60)
