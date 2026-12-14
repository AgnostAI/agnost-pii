"""One adapter per redactor. Each returns, per text, a list of (start, end, label).

Every model is run the way its card says to, with the labels / threshold the card
recommends, and configured for the same policy: redact personal identifiers,
not demographics or organisations. Predictions with clearly non-identifier
labels (age, gender, occupation, company...) are dropped for every model.
"""
import json, os, re
from pathlib import Path

BENCH = Path(__file__).resolve().parent
EVAL = Path(os.environ.get("AGNOST_EVAL_SET", BENCH / "data/eval_set.jsonl"))
NONCORE = ["age", "gender", "sex", "occupation", "job", "title", "company", "organization", "organisation", "org",
           "race", "ethnic", "religio", "political", "sexuality", "nationality", "nrp", "language", "marital",
           "education", "employment", "blood", "time", "amount", "currency", "money", "percent", "quantity", "cardinal",
           "ordinal", "event", "product", "work_of_art", "law", "norp", "fac", "gpe", "loc"]
KEEP_EXACT = {"location", "date_time", "date"}  # kept: these are judged by the gold, not dropped up front


def noncore(label):
    l = label.lower().replace("-", "_").replace(" ", "_")
    l = re.sub(r"^[bies]_", "", l)
    if l in KEEP_EXACT:
        return False
    parts = set(re.split(r"[_ ]", l))
    return any(n in parts or l == n for n in NONCORE) or l.startswith("org")


def chunks(text, max_chars, overlap=150):
    if len(text) <= max_chars:
        yield 0, text
        return
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            ws = text.rfind(" ", start + max_chars // 2, end)
            nl = text.rfind("\n", start + max_chars // 2, end)
            cut = max(ws, nl)
            if cut > start:
                end = cut
        yield start, text[start:end]
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- regex
class Regex:
    name = "regex"
    PATTERNS = {
        "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "ipv4": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
        "ipv6": r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b",
        "iban": r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b",
        "card": r"\b(?:\d[ -]?){13,19}\b",
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
        "phone": r"(?:\+?\d{1,3}[ .-]?)?\(?\d{2,4}\)?[ .-]?\d{3,4}[ .-]?\d{3,4}(?:\s?(?:x|ext\.?)\s?\d{1,5})?",
        "secret": r"\b(?:sk|pk|rk)[-_](?:live|test|proj)[-_][A-Za-z0-9_-]{16,}|\bAKIA[0-9A-Z]{16}\b|\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+|\bgh[pousr]_[A-Za-z0-9]{30,}",
        "conn_password": r"(?<=://)[^:/\s@]+:[^@\s/]+(?=@)",
        "url": r"https?://[^\s\"'<>)]+",
    }

    def __init__(self):
        self.rx = {k: re.compile(v) for k, v in self.PATTERNS.items()}

    @staticmethod
    def luhn(s):
        d = [int(c) for c in s if c.isdigit()]
        if not 13 <= len(d) <= 19:
            return False
        tot = 0
        for i, x in enumerate(reversed(d)):
            if i % 2:
                x *= 2
                x -= 9 if x > 9 else 0
            tot += x
        return tot % 10 == 0

    def predict(self, texts):
        out = []
        for t in texts:
            spans = []
            for lab, rx in self.rx.items():
                for m in rx.finditer(t):
                    s = m.group(0)
                    if lab == "card" and not self.luhn(s):
                        continue
                    if lab == "phone" and sum(c.isdigit() for c in s) < 9:
                        continue
                    spans.append((m.start(), m.end(), lab))
            out.append(spans)
        return out


# ---------------------------------------------------------------- presidio
class Presidio:
    name = "presidio"

    def __init__(self):
        from presidio_analyzer import AnalyzerEngine
        self.a = AnalyzerEngine()  # default: spaCy en_core_web_lg + all built-in recognizers

    def predict(self, texts):
        return [[(r.start, r.end, r.entity_type) for r in self.a.analyze(text=t, language="en")] for t in texts]


# ---------------------------------------------------------------- HF token classification
class HFTokenClf:
    def __init__(self, name, repo, max_chars=None, trust=False, dev=None):
        import torch
        from transformers import pipeline
        self.name, self.max_chars = name, max_chars
        kw = {"trust_remote_code": True} if trust else {}
        self.p = pipeline("token-classification", model=repo, aggregation_strategy="simple",
                          device=dev or device(), dtype=torch.float32, **kw)

    def predict(self, texts):
        out = []
        for t in texts:
            spans = []
            for off, c in (chunks(t, self.max_chars) if self.max_chars else [(0, t)]):
                for e in self.p(c):
                    lab = e.get("entity_group") or e.get("entity")
                    st, en = e["start"], e["end"]
                    while st < en and c[st].isspace():
                        st += 1
                    spans.append((off + st, off + en, lab))
            out.append(spans)
        return out


# ---------------------------------------------------------------- GLiNER
class Gliner:
    def __init__(self, name, repo, labels, threshold, max_chars=1000):
        from gliner import GLiNER
        self.name, self.labels, self.th, self.max_chars = name, labels, threshold, max_chars
        self.m = GLiNER.from_pretrained(repo)
        try:
            self.m.to(device())
        except Exception:
            pass

    def predict(self, texts):
        out = []
        for t in texts:
            spans = []
            for off, c in chunks(t, self.max_chars):
                for e in self.m.predict_entities(c, self.labels, threshold=self.th):
                    spans.append((off + e["start"], off + e["end"], e["label"]))
            out.append(spans)
        return out


class Gliner2:
    def __init__(self, name, repo, labels, threshold, max_chars=1000):
        from gliner2 import GLiNER2
        self.name, self.labels, self.th, self.max_chars = name, labels, threshold, max_chars
        self.m = GLiNER2.from_pretrained(repo)
        try:
            self.m.to(device())
        except Exception:
            pass

    def predict(self, texts):
        out = []
        for t in texts:
            spans = []
            for off, c in chunks(t, self.max_chars):
                r = self.m.extract_entities(c, self.labels, threshold=self.th, include_spans=True, include_confidence=True)
                for lab, ents in (r.get("entities") or {}).items():
                    for e in ents:
                        if isinstance(e, dict) and "start" in e:
                            spans.append((off + e["start"], off + e["end"], lab))
            out.append(spans)
        return out


# ---------------------------------------------------------------- Rampart (ONNX model only)
class Rampart:
    name = "rampart"

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer
        d = Path(snapshot_download("nationaldesignstudio/rampart", local_dir=str(BENCH / "models/rampart")))
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.no_truncation()
        self.sess = ort.InferenceSession(str(d / "onnx/model_q4.onnx"), providers=["CPUExecutionProvider"])
        cfg = json.load(open(d / "config.json"))
        self.id2label = {int(k): v for k, v in cfg["id2label"].items()}
        self.inputs = [i.name for i in self.sess.get_inputs()]

    def _run(self, c):
        import numpy as np
        enc = self.tok.encode(c)
        ids, offs = enc.ids[:512], enc.offsets[:512]
        feed = {"input_ids": np.array([ids], dtype=np.int64), "attention_mask": np.ones((1, len(ids)), dtype=np.int64)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros((1, len(ids)), dtype=np.int64)
        logits = self.sess.run(None, feed)[0][0]
        labs = [self.id2label[int(i)] for i in logits.argmax(-1)]
        spans, cur = [], None
        for (s, e), l in zip(offs, labs):
            if s == e:
                continue
            if l == "O":
                cur = None
                continue
            typ = l[2:]
            if cur and cur[2] == typ and (l.startswith("I-") or s <= cur[1] + 1):
                cur[1] = e
            else:
                cur = [s, e, typ]
                spans.append(cur)
        return [tuple(x) for x in spans]

    def predict(self, texts):
        out = []
        for t in texts:
            spans = []
            for off, c in chunks(t, 1200):
                spans += [(off + s, off + e, l) for s, e, l in self._run(c)]
            out.append(spans)
        return out


# ---------------------------------------------------------------- Agnost PII
class OurModel:
    """Agnost PII: the shipped model + validator layer, via the `agnost_pii` package."""

    def __init__(self, name):
        from agnost_pii import Redactor
        self.name = name
        self.r = Redactor()

    def predict(self, texts):
        return [self.r.redact(t)[1] for t in texts]


# ---------------------------------------------------------------- Claude reference
LLM_PROMPT = """You are a PII redaction engine. Find every piece of personally identifiable information in the document below that must be redacted before the text is stored in logs.

Redact: person names (full, first or last), email addresses, phone numbers (including spoken digits), street addresses and postcodes, government / financial / account / customer / medical / vehicle identifiers, card numbers, IBANs, secrets (passwords, API keys, tokens, PINs, CVVs), usernames, IP and MAC addresses, personal URLs, dates of birth.
Do not redact: organisation names, cities, states or countries on their own, generic dates and times, ages, genders, job titles, or system identifiers such as request IDs, trace IDs, model names and service hostnames.

Return each item as the exact substring as it appears in the document, character for character. If the same value appears several times, list it once.

<document>
{doc}
</document>"""

SCHEMA = {"type": "object", "properties": {"pii": {"type": "array", "items": {"type": "object", "properties": {
    "text": {"type": "string"}, "type": {"type": "string"}}, "required": ["text", "type"], "additionalProperties": False}}},
    "required": ["pii"], "additionalProperties": False}


class Claude:
    def __init__(self, name, model, workers=12):
        import anthropic
        self.name, self.model, self.workers = name, model, workers
        self.client = anthropic.Anthropic(max_retries=6)
        self.usage = {"input": 0, "output": 0, "unmatched": 0, "failed": 0}

    def _one(self, t):
        import anthropic
        try:
            r = self.client.messages.create(model=self.model, max_tokens=16000,
                                            messages=[{"role": "user", "content": LLM_PROMPT.format(doc=t)}],
                                            output_config={"format": {"type": "json_schema", "schema": SCHEMA}})
        except anthropic.APIStatusError as e:
            self.usage["failed"] += 1
            print("API error", e.status_code, str(e)[:200], flush=True)
            return []
        self.usage["input"] += r.usage.input_tokens
        self.usage["output"] += r.usage.output_tokens
        if r.stop_reason == "refusal":
            self.usage["failed"] += 1
            return []
        txt = next((b.text for b in r.content if b.type == "text"), "{}")
        try:
            items = json.loads(txt).get("pii", [])
        except json.JSONDecodeError:
            self.usage["failed"] += 1
            return []
        spans = []
        low = t.lower()
        for it in items:
            s = it["text"].strip()
            if not s:
                continue
            found = False
            for hay, needle in ((t, s), (low, s.lower())):
                i = hay.find(needle)
                while i != -1:
                    spans.append((i, i + len(s), it["type"]))
                    found = True
                    i = hay.find(needle, i + 1)
                if found:
                    break
            if not found:
                self.usage["unmatched"] += 1
        return spans

    def predict(self, texts):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self._one, texts))


# ---------------------------------------------------------------- registry
NEMOTRON_LABELS = ["first_name", "last_name", "email", "phone_number", "fax_number", "street_address", "postcode", "ssn",
                   "credit_debit_card", "cvv", "account_number", "bank_routing_number", "customer_id", "employee_id",
                   "medical_record_number", "health_plan_beneficiary_number", "certificate_license_number", "date_of_birth",
                   "user_name", "password", "api_key", "pin", "http_cookie", "ipv4", "ipv6", "mac_address", "url",
                   "license_plate", "vehicle_identifier", "device_identifier", "unique_id", "tax_id"]
KNOWLEDGATOR_LABELS = ["name", "first name", "last name", "email address", "phone number", "street address", "zip code",
                       "social security number", "passport number", "driver license number", "tax identification number",
                       "national id number", "credit card number", "cvv", "bank account number", "iban", "routing number",
                       "customer id", "employee id", "medical record number", "date of birth", "username", "password",
                       "api key", "access token", "ip address", "mac address", "url", "license plate number"]
URCHADE_LABELS = ["person", "email", "phone number", "address", "postal code", "social security number", "passport number",
                  "driver's license number", "tax identification number", "identity card number", "credit card number",
                  "bank account number", "iban", "date of birth", "username", "password", "api key", "ip address", "url"]
GLINER2_LABELS = ["person", "email", "phone_number", "street_address", "postal_code", "national_id_number", "passport_number",
                  "drivers_license_number", "tax_id", "bank_account", "account_number", "routing_number", "iban", "card_number",
                  "card_cvv", "username", "ip_address", "account_id", "password", "secret", "api_key", "access_token",
                  "date_of_birth"]


def get(name):
    if name == "regex":
        return Regex()
    if name == "presidio":
        return Presidio()
    if name == "openai-privacy-filter":
        return HFTokenClf(name, "openai/privacy-filter", dev="cpu")
    if name == "openmed-pf-nemotron-v2":
        return HFTokenClf(name, "OpenMed/privacy-filter-nemotron-v2", trust=True, dev="cpu")
    if name == "openmed-pf-multilingual-v2":
        return HFTokenClf(name, "OpenMed/privacy-filter-multilingual-v2", trust=True, dev="cpu")
    if name == "piiranha":
        return HFTokenClf(name, "iiiorg/piiranha-v1-detect-personal-information", max_chars=1000)
    if name == "deberta-ai4privacy":
        return HFTokenClf(name, "Isotonic/deberta-v3-base_finetuned_ai4privacy_v2", max_chars=1000)
    if name == "openmed-pii-434m":
        return HFTokenClf(name, "OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1", max_chars=1000)
    if name == "nvidia-gliner-pii":
        return Gliner(name, "nvidia/gliner-PII", NEMOTRON_LABELS, 0.3)
    if name == "knowledgator-gliner-pii-large":
        return Gliner(name, "knowledgator/gliner-pii-large-v1.0", KNOWLEDGATOR_LABELS, 0.3)
    if name == "urchade-gliner-multi-pii":
        return Gliner(name, "urchade/gliner_multi_pii-v1", URCHADE_LABELS, 0.5)
    if name == "gliner2-pii":
        return Gliner2(name, "fastino/gliner2-privacy-filter-PII-multi", GLINER2_LABELS, 0.5)
    if name == "rampart":
        return Rampart()
    if name == "claude-opus-5-5":
        return Claude(name, "claude-opus-5-5")
    if name == "claude-haiku-5-5":
        return Claude(name, "claude-haiku-5-5", workers=16)
    if name == "agnost-pii":
        return OurModel(name)
    raise KeyError(name)
