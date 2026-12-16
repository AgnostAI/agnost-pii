"""Field-name rules for structured data (JSON keys, span attribute names).

A value's field name is strong evidence the model never sees when it gets a
bare value like `"call_8f2k1"` or `"1532"`. `field_rule(field, value)` returns:

- `KEEP` for system identifiers and metrics (`tool_call_id`, `response_id`,
  `trace_id`, `tokens.input`, `msToFinish`, ...) whose value looks like one;
- a category (`"EMAIL"`, `"ID_NUMBER"`, ...) for fields that name a person's
  data (`user_id`, `email`, `phone_number`, `first_name`, ...), redacting the
  whole value;
- `None` otherwise: the model decides, as for free text.
"""
import re

KEEP = "KEEP"

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SPLIT = re.compile(r"[^a-z0-9]+")

# Field-name tokens that mark a person's identifier or data.
_PERSON_TOKENS = {
    "user", "users", "customer", "customers", "account", "member", "person", "contact",
    "patient", "client", "employee", "recipient", "sender", "author", "username",
    "login", "handle", "email", "mail", "phone", "mobile", "tel", "telephone",
    "firstname", "lastname", "fullname", "displayname", "givenname", "surname",
    "ssn", "dob", "birthdate", "birthday", "ip",
    "lead", "prospect", "candidate", "applicant", "student", "guest", "subscriber",
    "buyer", "seller", "owner", "creator", "assignee", "reporter", "attendee",
    "participant", "caller", "passenger", "driver", "rider", "identity", "profile",
}
# Person tokens that, with an ID token, mark a person's identifier.
_PERSON_ID_TOKENS = {
    "user", "users", "customer", "customers", "account", "member", "person", "contact",
    "patient", "client", "employee", "lead", "prospect", "candidate", "applicant",
    "student", "guest", "subscriber", "buyer", "seller", "owner", "creator", "assignee",
    "reporter", "attendee", "participant", "caller", "passenger", "driver", "rider",
    "identity", "profile",
}
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
# Tokens that mark credentials; never treated as a system ID.
_SECRET_TOKENS = {"token", "secret", "key", "password", "passwd", "pwd", "auth", "cookie",
                  "session", "credential", "credentials", "apikey", "signature"}
_ID_TOKENS = {"id", "ids", "uuid", "guid", "hash", "sha", "etag", "digest", "fingerprint"}
# Tokens that mark a numeric metric.
_METRIC_TOKENS = {"tokens", "ms", "duration", "latency", "elapsed", "seconds", "secs",
                  "count", "cost", "score", "temperature", "bytes", "retries"}

_NUMBER = re.compile(r"^-?\d{1,9}(?:\.\d+)?(?:e-?\d+)?$", re.I)
_IDENT = re.compile(r"^[A-Za-z0-9_.:\-]{1,128}$")
_EMPTY = {"", "null", "none", "unknown", "anonymous", "n/a", "na", "undefined", "-"}


_VALIDATORS = None


def _hard_pii(value):
    """True if a deterministic validator (card, email, JWT, key, IBAN, ...)
    fires on the value. Field rules never keep such a value."""
    global _VALIDATORS
    if _VALIDATORS is None:
        import json
        from pathlib import Path
        from ._model.validators import Validators
        keep = json.loads((Path(__file__).parent / "_model" / "validators_keep.json").read_text())["keep"]
        _VALIDATORS = Validators(enabled=keep)
    return bool(_VALIDATORS.detect(value))


def _tokens(field):
    return [t for t in _SPLIT.split(_CAMEL.sub("_", field).lower()) if t]


def _person_category(tokens):
    joined = "".join(tokens)
    if {"email", "mail"} & set(tokens) or "emailaddress" in joined:
        return "EMAIL"
    if {"phone", "mobile", "tel", "telephone"} & set(tokens):
        return "PHONE"
    if {"dob", "birthdate", "birthday"} & set(tokens) or ("birth" in tokens and "date" in tokens):
        return "DOB"
    if "ip" in tokens:
        return "ONLINE_ID"
    if {"username", "login", "handle"} & set(tokens) or ("user" in tokens and "name" in tokens):
        return "ONLINE_ID"
    if {"firstname", "lastname", "fullname", "displayname", "givenname", "surname"} & set(tokens) \
            or ({"first", "last", "full", "display", "given", "family", "middle"} & set(tokens) and "name" in tokens) \
            or ({"customer", "patient", "contact", "client", "employee", "recipient", "sender", "author",
                 "lead", "prospect", "candidate", "applicant", "student", "guest", "subscriber", "owner",
                 "assignee", "reporter", "attendee", "participant", "caller", "passenger", "driver"} & set(tokens)
                and "name" in tokens):
        return "NAME"
    if "ssn" in tokens:
        return "ID_NUMBER"
    if _PERSON_ID_TOKENS & set(tokens) and (_ID_TOKENS & set(tokens) or tokens[-1] == "identity"):
        return "ID_NUMBER"
    return None


def field_rule(field, value, parent=None):
    """See module docstring. `field` is a JSON key or attribute name;
    `parent` is the enclosing key, if any (so `{"user": {"id": ...}}` counts
    as a person's ID)."""
    if not field or not isinstance(value, str):
        return None
    tokens = _tokens(str(field))
    if parent and tokens and tokens[-1] in _ID_TOKENS and len(tokens) == 1:
        tokens = _tokens(str(parent)) + tokens
    if not tokens:
        return None
    v = value.strip()
    tset = set(tokens)

    name_pair = "name" in tset and tset & {"first", "last", "full", "display", "given", "family", "middle"}
    split_dob = "birth" in tset and "date" in tset  # birth_date, date_of_birth
    if tset & _PERSON_TOKENS or name_pair or split_dob:
        if v.lower() in _EMPTY or len(v) > 200:
            return None
        return _person_category(tokens)

    is_id_field = tokens[-1] in _ID_TOKENS
    if "session" in tset and is_id_field and _UUID.match(v):
        return KEEP

    if tset & _SECRET_TOKENS and not (_NUMBER.match(v) and tset & {"tokens", "token"}):
        return None

    if _NUMBER.match(v) and tset & _METRIC_TOKENS:
        # A decimal can't be a card or account number, so the guard only
        # applies to integers.
        return KEEP if "." in v or not _hard_pii(v) else None

    if is_id_field and _IDENT.match(v):
        return None if _hard_pii(v) else KEEP
    return None


_SENSITIVE_NUMBER_TOKENS = {"card", "cc", "pan", "iban", "ssn", "passport", "licence", "license",
                            "tax", "nin", "sin", "routing", "account", "phone", "mobile", "tel",
                            "zip", "postcode", "postal", "dob"}
_TIME_TOKENS = {"time", "timestamp", "ts", "date", "created", "updated", "modified", "epoch", "at",
                "ms", "ns", "us", "seconds", "secs", "duration", "latency", "elapsed", "expires",
                "exp", "iat", "nbf"}


def should_scan_number(field, number, parent=None):
    """Whether an integer JSON value should go through redaction: its field
    names a person or a sensitive number (`phone`, `ssn`, `card_number`), or it
    is card-length and the field isn't a timestamp. ID fields then follow the
    same rules as string values (kept unless a validator flags the value)."""
    if isinstance(number, bool) or not isinstance(number, int):
        return False
    tokens = _tokens(str(field)) if field else []
    if parent and tokens and tokens[-1] in _ID_TOKENS and len(tokens) == 1:
        tokens = _tokens(str(parent)) + tokens
    tset = set(tokens)
    if tset & _PERSON_TOKENS or tset & _SENSITIVE_NUMBER_TOKENS:
        return True
    digits = len(str(abs(number)))
    return 13 <= digits <= 19 and not tset & _TIME_TOKENS
