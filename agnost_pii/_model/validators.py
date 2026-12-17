"""Deterministic PII validators.

Each pattern is cheap, high-precision evidence for one PII shape.
`Validators.detect(text) -> list[(start, end, cat)]` is unioned with the
model's spans. Validators that hurt precision on held-out data are off by
default; see `validators_keep.json`.
"""
import re

EMAIL_RX = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}\b")
IPV4_RX = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
IPV6_RX = re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{0,4}\b")
MAC_RX = re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b")
JWT_RX = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
IBAN_RX = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
SSN_RX = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
CARD_RX = re.compile(r"\b(?:\d[ -]?){13,19}\b")
# A git-diff "index <sha>..<sha> <mode>" header (git SHAs are never PII) can
# collapse to a 13-19 digit run that passes Luhn by coincidence (e.g.
# "index 0000000..0000000 100644"). Card matches on such lines are dropped.
GIT_INDEX_LINE_RX = re.compile(r"(?m)^index [0-9a-f]{4,40}\.\.[0-9a-f]{4,40}(?: \d{6})?$")
KEY_PREFIX_RX = re.compile(
    r"\b(?:sk-[A-Za-z0-9]{10,}|sk_live_[A-Za-z0-9]{10,}|sk_test_[A-Za-z0-9]{10,}|"
    r"pk_live_[A-Za-z0-9]{10,}|pk_test_[A-Za-z0-9]{10,}|pk-[A-Za-z0-9]{10,}|"
    r"rk_live_[A-Za-z0-9]{10,}|rk_test_[A-Za-z0-9]{10,}|whsec_[A-Za-z0-9]{10,}|"
    r"AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|gho_[A-Za-z0-9]{30,}|ghu_[A-Za-z0-9]{30,}|"
    r"ghs_[A-Za-z0-9]{30,}|ghr_[A-Za-z0-9]{30,}|"
    r"xoxe\.xoxp-[A-Za-z0-9-]{10,}|xoxe-[A-Za-z0-9-]{10,}|xapp-[1-9]-[A-Za-z0-9-]{10,}|"
    r"xox[bpoasr]-[A-Za-z0-9-]{10,}|AIza[A-Za-z0-9_-]{35}|"
    r"npm_[A-Za-z0-9]{36}|pypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{50,})\b"
)
# Slack token shapes (per Slack's own docs): xoxb- (bot), xoxp- (user), xoxa- (workspace/legacy
# app), xoxr- (legacy refresh), xoxs- (legacy workspace) are the xox[bpoasr]- class above;
# xapp-1-... (app-level tokens) and xoxe-.../xoxe.xoxp-... (rotated/refresh-exchanged tokens,
# a real, distinct, documented Slack token-rotation shape) are listed separately above since
# their prefixes don't fit the single-char xox[class]- shape.
PEM_RX = re.compile(
    r"-----BEGIN(?: RSA| EC| OPENSSH| ENCRYPTED| SSH2 ENCRYPTED| PGP)? PRIVATE KEY(?: BLOCK)?-----"
    r"[\s\S]*?"
    r"-----END(?: RSA| EC| OPENSSH| ENCRYPTED| SSH2 ENCRYPTED| PGP)? PRIVATE KEY(?: BLOCK)?-----"
)
CRED_URL_RX = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.\-]*://[^\s/@]+:[^\s/@]+@[^\s/'\"<>]+")
KV_SECRET_RX = re.compile(
    r"(?i)\b(?:password|passwd|pwd|token|secret|api[_-]?key|authorization|auth)\s*[:=]\s*"
    r"['\"]?([A-Za-z0-9+/_\-.=]{6,})['\"]?"
)
AUTH_HEADER_RX = re.compile(r"(?i)\bAuthorization:\s*(Bearer|Basic)\s+([A-Za-z0-9+/_.=\-]{8,})")

# `{"name": ..., "value": ...}` entries: browser cookies (Playwright, CDP, HAR)
# and similar lists. The value's own key is just "value", so the name and the
# cookie attributes next to it are the only sign that it is a secret.
_PAIR_SECRET_WORDS = {"token", "secret", "password", "passwd", "pwd", "auth", "cookie", "session",
                      "sess", "sid", "csrf", "xsrf", "jwt", "credential", "credentials", "apikey"}
_PAIR_SECRET_PARTS = ("session", "sessid", "csrf", "xsrf")  # JSESSIONID, PHPSESSID, csrftoken
_COOKIE_KEYS = {"domain", "httponly", "samesite"}
_TOKEN_VALUE_RX = re.compile(r"(?=[^0-9]*[0-9])(?=[^A-Za-z]*[A-Za-z])[A-Za-z0-9+/=_.%:~\-]{16,4096}")
_FLAT_OBJECT_RX = re.compile(r"\{[^{}]*\}")
_JSON_KEY_RX = re.compile(r'(\\?)"([^"\\]{1,64})\1"\s*:')
_JSON_PAIR_FIELD_RX = re.compile(r'(\\?)"(name|value)\1"\s*:\s*\1"([^"\\]*)\1"')
_ARRAY_KEY_RX = re.compile(r'(\\?)"([^"\\]{1,64})\1"\s*:\s*$')


def _array_key(text, start):
    """The key of the JSON array the object at `start` sits in, if any
    (`"cookies": [{...}, {...}]`)."""
    before = text[max(0, start - 4096):start]
    i = before.rfind("[")
    if i == -1 or "]" in before[i:]:
        return None
    m = _ARRAY_KEY_RX.search(before[max(0, i - 80):i])
    return m.group(2) if m else None


def _words(name):
    return [w for w in re.split(r"[^a-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name)).lower()) if w]


def _secret_name(name):
    """`auth_token`, `session_id`, `XSRF-TOKEN`, `PHPSESSID`; not `auth_method`
    or `token_type` (the last word decides)."""
    words = _words(name)
    if not words:
        return False
    last = words[-1]
    return (last in _PAIR_SECRET_WORDS or any(p in last for p in _PAIR_SECRET_PARTS)
            or (last in ("id", "key") and bool(set(words) & _PAIR_SECRET_WORDS)))


def secret_pair(obj, parent=None):
    """True if `obj` is a `{"name": ..., "value": ...}` entry holding a
    credential: it is a cookie (has `domain`, `httpOnly` or `sameSite`, or
    sits under a `cookies` key) or its name marks a secret (`session`, `sid`,
    `csrf_token`), and the value looks like a token (16+ characters with
    letters and digits, no spaces). `{"name": "theme", "value": "dark"}` and
    `{"name": "session", "value": "morning"}` don't count."""
    name, value = obj.get("name"), obj.get("value")
    if not isinstance(name, str) or not isinstance(value, str) or not _TOKEN_VALUE_RX.fullmatch(value):
        return False
    if _secret_name(name):
        return True
    if parent and set(_words(parent)) & {"cookie", "cookies"}:
        return True
    return any(str(k).lower() in _COOKIE_KEYS for k in obj)

# Spoken-digit normalization: commercial voice-PII systems (Deepgram, ASAPP, Trustera
# arXiv:2303.09438) solve "eight nine four eight" / "double oh seven" style spoken
# numbers with a normalize-before-tag pass rather than expecting a token classifier to
# learn digit-word phonetics from raw text. This mirrors that: find runs of number
# words (optionally with "double"/"triple" repeaters and connector words), canonicalize
# to a digit string, and only emit a span if the canonical digits pass the same
# Luhn/SSN-shape checks the numeric validators above already use. Spans are reported
# over the ORIGINAL text's character range (no text rewriting/realignment needed).
#
# Digit-word tables for en, de, fr, es, pt, ja (katakana/kanji) and hi
# (Hinglish transliteration and Devanagari). All tables are merged and checked
# together, with no language detection, since agent traces often mix
# languages.
_DIGIT_WORDS_EN = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "to": "2", "too": "2",
    "three": "3", "four": "4", "for": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "ate": "8", "nine": "9",
}
_DIGIT_WORDS_DE = {
    "null": "0", "eins": "1", "ein": "1", "zwei": "2", "zwo": "2", "drei": "3",
    "vier": "4", "fünf": "5", "fuenf": "5", "sechs": "6", "sieben": "7", "acht": "8",
    "neun": "9",
}
_DIGIT_WORDS_FR = {
    "zéro": "0", "zero": "0", "un": "1", "une": "1", "deux": "2", "trois": "3",
    "quatre": "4", "cinq": "5", "six": "6", "sept": "7", "huit": "8", "neuf": "9",
}
_DIGIT_WORDS_ES = {
    "cero": "0", "uno": "1", "dos": "2", "tres": "3", "cuatro": "4", "cinco": "5",
    "seis": "6", "siete": "7", "ocho": "8", "nueve": "9",
}
_DIGIT_WORDS_PT = {
    "zero": "0", "um": "1", "uma": "1", "dois": "2", "duas": "2", "três": "3",
    "tres": "3", "quatro": "4", "cinco": "5", "seis": "6", "sete": "7", "oito": "8",
    "nove": "9",
}
_DIGIT_WORDS_JA = {
    # katakana (ASR-style transcription of digit-words, as used in voice transcripts)
    "ゼロ": "0", "マル": "0", "イチ": "1", "ニ": "2", "サン": "3", "ヨン": "4",
    "シ": "4", "ゴ": "5", "ロク": "6", "ナナ": "7", "シチ": "7", "ハチ": "8",
    "キュウ": "9", "ク": "9",
    # kanji (common written-digit-word form)
    "零": "0", "〇": "0", "一": "1", "二": "2", "三": "3", "四": "4", "五": "5",
    "六": "6", "七": "7", "八": "8", "九": "9",
}
_DIGIT_WORDS_HI = {
    # Hinglish (Latin transliteration), common in Indian voice transcripts
    "shunya": "0", "ek": "1", "do": "2", "teen": "3", "tin": "3", "chaar": "4",
    "paanch": "5", "panch": "5", "chhe": "6", "che": "6", "saat": "7", "aath": "8",
    "nau": "9",
    # Devanagari
    "शून्य": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पांच": "5",
    "पाँच": "5", "छह": "6", "सात": "7", "आठ": "8", "नौ": "9",
}
_DIGIT_WORDS = {}
for _tbl in (_DIGIT_WORDS_EN, _DIGIT_WORDS_DE, _DIGIT_WORDS_FR, _DIGIT_WORDS_ES,
             _DIGIT_WORDS_PT, _DIGIT_WORDS_JA, _DIGIT_WORDS_HI):
    _DIGIT_WORDS.update(_tbl)

_CONNECTORS = {"and", "-", ",", "then"}
_REPEATERS = {
    "double": 2, "triple": 3,
    "doppelt": 2, "dreifach": 3,  # de
    "doble": 2,  # es
    "duplo": 2, "triplo": 3,  # pt
}

_ALL_DIGIT_OR_REPEATER_WORDS = sorted(
    set(_DIGIT_WORDS) | set(_REPEATERS), key=len, reverse=True
)
_WORD_ALT = "|".join(re.escape(w) for w in _ALL_DIGIT_OR_REPEATER_WORDS)
# Boundary note: plain \b is wrong here for two reasons found while adding non-English
# words:
#  1. Devanagari digit-words ending in a dependent vowel sign (matra), e.g. "दो" (2)
#     ends in "ो", "नौ" (9) ends in "ौ" -- Python's unicode \w excludes those
#     combining-mark codepoints (category Mc/Mn), so \b at the end of such a word sees
#     non-word on *both* sides and fails to match at all, silently dropping the word.
#  2. A digit-word directly followed by terminal punctuation with no space (very
#     common in real transcripts, e.g. German "...eins neun." with a period right
#     after the last digit-word) -- \b itself handles this fine, but once \b is
#     replaced with a narrow separator-based boundary (fix for #1) the boundary set
#     must also list punctuation, or a trailing period gets misread as "still part of
#     the word" and the boundary fails the same way.
# Fix: define the run's boundary in terms of its own separator/"end of word" set
# (whitespace, comma, dash, plus common sentence punctuation incl. full-width CJK
# punctuation) rather than \w, so it doesn't depend on a script's Unicode word/mark
# categorization.
_SEP_CHARS = r"\s,\-.!?;:\"'()\[\]{}。、！？：；「」『』"
_NOT_SEP = r"[^" + _SEP_CHARS + r"]"
SPOKEN_DIGIT_RUN_RX = re.compile(
    r"(?<!" + _NOT_SEP + r")(?:(?:" + _WORD_ALT + r")[\s,\-]+){3,}(?:" + _WORD_ALT + r")(?!" + _NOT_SEP + r")",
    re.IGNORECASE,
)


def _spoken_run_to_digits(run_text):
    toks = re.findall(r"[^\s,\-]+", run_text.lower())
    out = []
    i = 0
    while i < len(toks):
        tok = toks[i]
        if tok in _REPEATERS and i + 1 < len(toks) and toks[i + 1] in _DIGIT_WORDS:
            out.append(_DIGIT_WORDS[toks[i + 1]] * _REPEATERS[tok])
            i += 2
            continue
        if tok in _DIGIT_WORDS:
            out.append(_DIGIT_WORDS[tok])
        i += 1
    return "".join(out)


def _is_trivial_digit_sequence(digits):
    """Reject all-same-digit runs and pure ascending/descending counting sequences
    (e.g. "one two three four five six seven") -- these show up as non-PII countdown/
    demo/example sequences in agent traces across all languages and would otherwise be
    a precision risk once the generic phone-length branch below is widened past the
    strict 9-digit SSN-shape check."""
    if len(set(digits)) == 1:
        return True
    asc = "".join(str((int(digits[0]) + i) % 10) for i in range(len(digits)))
    desc = "".join(str((int(digits[0]) - i) % 10) for i in range(len(digits)))
    return digits in (asc, desc)


# Multilingual "last 4 digits" context phrases (same languages as the digit-word
# tables above). Kept as plain substring/word alternatives rather than per-language
# grammar, mirroring the English phrase's own looseness ("last four" / "last 4").
_LAST_FOUR_CTX_RX = re.compile(
    r"(?i)\b(?:last\s+four|ending\s+in|last\s*4"
    r"|quatre\s+derniers|derniers?\s+chiffres|se\s+terminant\s+par"       # fr
    r"|letzten\s+vier|endet\s+auf"                                        # de
    r"|últimos\s+cuatro|ultimos\s+cuatro|terminaci[oó]n\s+en"             # es
    r"|últimos\s+quatro|ultimos\s+quatro|terminando\s+em"                 # pt
    r"|akhri\s+ch(?:a+)r|aakhri\s+ch(?:a+)r"                              # hi (hinglish)
    r")\b"
)

# Structured "last-4" fields: adjacent field-name context (not digit shape) is what
# actually distinguishes these from any other 4-digit number -- e.g. JSON/log lines
# like `"ssn_last4": "8654"` or `card_last_4: 1234`. Per policy ("last 4" next to an
# SSN/card is redact-worthy); the field name itself (ssn/card/cc/account + last/4) is
# the signal, so this is matched directly rather than via the spoken-digit path above.
#
# `account`/`acct` prefixes are included (`account_last4` is a common field
# name). Spans are attributed by character offset, not by searching for the
# key name, so duplicated key text elsewhere cannot misattribute a match.
LAST4_FIELD_RX = re.compile(
    r'(?i)\b(?:ssn|card|cc|account|acct)[_\s]*(?:last)?[_\s]*4(?:our)?\w*["\']?\s*[:=]\s*["\']?([0-9A-Za-z]{4})\b'
)


def luhn_ok(digits):
    d = [int(c) for c in digits]
    if not 13 <= len(d) <= 19:
        return False
    total = 0
    for i, x in enumerate(reversed(d)):
        if i % 2 == 1:
            x *= 2
            if x > 9:
                x -= 9
        total += x
    return total % 10 == 0


def iban_mod97_ok(s):
    s = s.replace(" ", "").upper()
    if not (15 <= len(s) <= 34) or not s[:2].isalpha() or not s[2:4].isdigit():
        return False
    rearr = s[4:] + s[:4]
    digits = "".join(str(int(c, 36)) for c in rearr)
    try:
        return int(digits) % 97 == 1
    except ValueError:
        return False


class Validators:
    """Validator set; `enabled` selects which rules run."""

    ALL = ["email", "ipv4", "ipv6", "mac", "jwt", "iban", "ssn", "card", "key_prefix",
           "pem", "cred_url", "kv_secret", "auth_header", "spoken_digits", "last4_field", "secret_pair"]

    def __init__(self, enabled=None):
        self.enabled = set(enabled) if enabled is not None else set(self.ALL)

    def detect(self, text):
        spans = []
        on = self.enabled

        if "email" in on:
            for m in EMAIL_RX.finditer(text):
                spans.append((m.start(), m.end(), "EMAIL"))

        if "ipv6" in on:
            for m in IPV6_RX.finditer(text):
                if m.group(0).count(":") >= 2:
                    spans.append((m.start(), m.end(), "ONLINE_ID"))

        if "ipv4" in on:
            for m in IPV4_RX.finditer(text):
                spans.append((m.start(), m.end(), "ONLINE_ID"))

        if "mac" in on:
            for m in MAC_RX.finditer(text):
                spans.append((m.start(), m.end(), "ONLINE_ID"))

        if "jwt" in on:
            for m in JWT_RX.finditer(text):
                spans.append((m.start(), m.end(), "SECRET"))

        if "iban" in on:
            for m in IBAN_RX.finditer(text):
                if iban_mod97_ok(m.group(0)):
                    spans.append((m.start(), m.end(), "ID_NUMBER"))

        if "ssn" in on:
            for m in SSN_RX.finditer(text):
                spans.append((m.start(), m.end(), "ID_NUMBER"))

        if "card" in on:
            for m in CARD_RX.finditer(text):
                digits = re.sub(r"[ -]", "", m.group(0))
                if luhn_ok(digits):
                    line_start = text.rfind("\n", 0, m.start()) + 1
                    line_end = text.find("\n", m.end())
                    line_end = len(text) if line_end == -1 else line_end
                    if GIT_INDEX_LINE_RX.match(text[line_start:line_end]):
                        continue
                    spans.append((m.start(), m.end(), "ID_NUMBER"))

        if "key_prefix" in on:
            for m in KEY_PREFIX_RX.finditer(text):
                spans.append((m.start(), m.end(), "SECRET"))

        if "pem" in on:
            for m in PEM_RX.finditer(text):
                spans.append((m.start(), m.end(), "SECRET"))

        if "cred_url" in on:
            for m in CRED_URL_RX.finditer(text):
                s, e = m.span()
                # narrow to the user:pass part only (avoid flagging the whole URL as PII)
                at = text.rfind("@", s, e)
                scheme_end = text.find("://", s, e)
                if scheme_end != -1 and at != -1:
                    spans.append((scheme_end + 3, at, "SECRET"))

        if "kv_secret" in on:
            for m in KV_SECRET_RX.finditer(text):
                spans.append((m.start(1), m.end(1), "SECRET"))

        if "auth_header" in on:
            for m in AUTH_HEADER_RX.finditer(text):
                spans.append((m.start(2), m.end(2), "SECRET"))

        if "spoken_digits" in on:
            for m in SPOKEN_DIGIT_RUN_RX.finditer(text):
                s, e = m.span()
                digits = _spoken_run_to_digits(m.group(0))
                if len(digits) < 4:
                    continue
                if 13 <= len(digits) <= 19 and luhn_ok(digits):
                    spans.append((s, e, "ID_NUMBER"))
                elif len(digits) == 9 and digits[:3] not in ("000", "666") and not digits[:3].startswith("9") \
                        and digits[3:5] != "00" and digits[5:] != "0000":
                    spans.append((s, e, "ID_NUMBER"))
                elif len(digits) == 4:
                    ctx = text[max(0, s - 60):s]
                    if _LAST_FOUR_CTX_RX.search(ctx):
                        spans.append((s, e, "ID_NUMBER"))
                elif len(digits) in (7, 8, 10, 11, 12) and not _is_trivial_digit_sequence(digits):
                    # generic spoken phone number: lengths vary by locale (e.g. 8-digit
                    # German, 10-digit Indian mobile numbers).
                    spans.append((s, e, "ID_NUMBER"))

        if "last4_field" in on:
            for m in LAST4_FIELD_RX.finditer(text):
                spans.append((m.start(1), m.end(1), "ID_NUMBER"))

        if "secret_pair" in on and '"value' in text:
            # Flat JSON objects, plain or escaped inside a JSON string.
            for obj in _FLAT_OBJECT_RX.finditer(text):
                body = obj.group(0)
                entry = {m.group(2): None for m in _JSON_KEY_RX.finditer(body)}
                found = {}
                for m in _JSON_PAIR_FIELD_RX.finditer(body):
                    found.setdefault(m.group(2), m)
                if len(found) < 2:
                    continue
                entry.update(name=found["name"].group(3), value=found["value"].group(3))
                if secret_pair(entry, _array_key(text, obj.start())):
                    v = found["value"]
                    spans.append((obj.start() + v.start(3), obj.start() + v.end(3), "SECRET"))

        return spans
