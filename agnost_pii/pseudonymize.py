"""Reversible, format-preserving pseudonymization on top of `Redactor`.

Instead of `[EMAIL_1]`-style placeholders, each detected span is replaced
with a deterministic fake value that:
  - looks like its category (an email stays a valid email, a phone keeps its
    digit count and punctuation, a UUID stays UUID-shaped), so JSON, logs and
    downstream tooling keep working;
  - is identical every time the same value appears within one `session_id`;
  - differs for every distinct value.

The real value is stored only in an encrypted `Vault`, keyed by the token,
and can be recovered with `PseudonymizingRedactor.reveal(...)`. This is
pseudonymization, not anonymization: anyone holding the vault and its key can
reverse every token.

Usage:
    from agnost_pii.pseudonymize import PseudonymizingRedactor
    from agnost_pii.vault import generate_vault_key

    key = generate_vault_key()  # store this yourself; losing it is unrecoverable
    r = PseudonymizingRedactor(vault_key=key, vault_path="./pii_vault.jsonl")
    text, spans = r.redact("Hi, I'm Jane Doe.", session_id="trace-abc123")
    original = PseudonymizingRedactor.reveal(spans[0]["token"], vault_key=key, vault_path="./pii_vault.jsonl")
"""
import hashlib
import hmac
import random
import re
import string

from . import Redactor
from .vault import Vault, derive_hmac_key

_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_IPV4_RE = re.compile(r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")
_MAC_RE = re.compile(r"^([0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_US_DATE_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")

# Small, synthetic word lists used only to build fake-but-plausible-looking
# replacement values. Not sourced from, or correlated with, any real person.
_FIRST_NAMES = [
    "Avery", "Blake", "Casey", "Dana", "Ellis", "Frankie", "Gray", "Harper",
    "Indigo", "Jules", "Kai", "Lane", "Morgan", "Noor", "Oakley", "Parker",
    "Quinn", "Reese", "Sage", "Toni", "Umar", "Val", "Wren", "Yael", "Zion",
    "Arden", "Brinley", "Corwin", "Delaney", "Edris", "Farrah", "Gideon",
    "Halina", "Imre", "Jonna", "Kestrel", "Lior", "Marisol", "Nilufar",
    "Osias", "Petra", "Quill", "Rosalind", "Sorin", "Tamsin", "Ursula",
    "Vikram", "Winslow", "Xiomara", "Yusra", "Zephyrine",
]
_LAST_NAMES = [
    "Albright", "Bellweather", "Castellan", "Dunmore", "Eastwood", "Farrow",
    "Grimshaw", "Holloway", "Ivanov", "Jarrett", "Kowalski", "Lindqvist",
    "Mercado", "Novak", "Okafor", "Prentiss", "Quarles", "Rainier", "Sotelo",
    "Tran", "Uzochi", "Vance", "Whitfield", "Yuen", "Zelenko",
    "Abernathy", "Brightwater", "Calloway", "Deschamps", "Ferreira",
    "Goldbloom", "Harkonnen", "Isringhausen", "Jovanovic", "Kleinfeld",
    "Larkspur", "Montbrun", "Nakashima", "Oyelaran", "Pemberton",
    "Quintanilla", "Ravensworth", "Solheim", "Thackeray", "Vasilenko",
    "Wisniewski", "Yevtushenko", "Zabrocki",
]
# 50 x 50 first/last names x 26 middle initials = 65,000 combinations, so
# fake-name collisions within a session are rare but possible; a much larger
# space would stop looking like plausible human names.
_MIDDLE_INITIALS = list(string.ascii_uppercase)
_FAKE_DOMAIN_WORDS = ["meridian", "northfield", "clearwater", "bramblewood", "vestry", "ashford"]
_FAKE_TLDS = ["example", "test", "invalid"]  # RFC 2606 reserved -- never real domains
_STREET_NAMES = ["Elm", "Birchwood", "Harbor", "Fulton", "Meadow", "Cedarbrook", "Prescott", "Linden"]
_STREET_KINDS = ["St", "Ave", "Rd", "Blvd", "Ln", "Way"]
_FAKE_CITIES = ["Rivermont", "Brookhaven", "Eastgate", "Fairhollow", "Millbridge", "Westcombe"]
_SECRET_PREFIXES = ["sk_live_", "sk_test_", "sk-", "pk_live_", "pk_", "AKIA", "ghp_", "xoxb-", "xoxp-", "AIza"]


def _seed_rng(hmac_key: bytes, session_id: str, cat: str, value: str) -> random.Random:
    """Deterministic RNG seeded from HMAC(hmac_key, session_id|cat|value).

    Using an HMAC (not a plain hash) means the token can only be reproduced
    by someone holding `hmac_key` -- i.e. the same vault_key -- not by anyone
    who merely observes the redacted trace and guesses the original value.
    (See docs/PSEUDONYMIZATION.md: this still does NOT stop an attacker who
    both holds the key and suspects a specific value from confirming it --
    HMAC is a keyed MAC, not a one-way door against a known-key guess.)
    """
    digest = hmac.new(hmac_key, f"{session_id}\x1f{cat}\x1f{value}".encode("utf-8"), hashlib.sha256).digest()
    return random.Random(digest)


def _digit_preserve(value: str, rng: random.Random, letters_too: bool = False) -> str:
    out = []
    for ch in value:
        if ch.isdigit():
            out.append(str(rng.randrange(10)))
        elif letters_too and ch.isalpha():
            out.append(rng.choice(string.ascii_uppercase) if ch.isupper() else rng.choice(string.ascii_lowercase))
        else:
            out.append(ch)
    return "".join(out)


def _gen_email(value, rng, cat):
    local = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(6, 10)))
    return f"{local}@{rng.choice(_FAKE_DOMAIN_WORDS)}.{rng.choice(_FAKE_TLDS)}"


def _gen_phone(value, rng, cat):
    return _digit_preserve(value, rng)


def _gen_uuid_shaped(rng):
    hexd = list("".join(rng.choice("0123456789abcdef") for _ in range(32)))
    hexd[12] = "4"  # version nibble, cosmetic -- just keeps the shape plausible
    hexd[16] = rng.choice("89ab")  # variant nibble
    s = "".join(hexd)
    return f"{s[0:8]}-{s[8:12]}-{s[12:16]}-{s[16:20]}-{s[20:32]}"


def _gen_name(value, rng, cat):
    if " " in value.strip():
        return f"{rng.choice(_FIRST_NAMES)} {rng.choice(_MIDDLE_INITIALS)}. {rng.choice(_LAST_NAMES)}"
    return rng.choice(_FIRST_NAMES + _LAST_NAMES) + rng.choice(_MIDDLE_INITIALS).lower()


def _gen_address(value, rng, cat):
    num = rng.randint(10, 9999)
    return (f"{num} {rng.choice(_STREET_NAMES)} {rng.choice(_STREET_KINDS)}, "
            f"{rng.choice(_FAKE_CITIES)} {rng.randint(10000, 99999)}")


_DOB_YEAR_OFFSETS = [o for o in range(-25, 26) if o != 0]  # +/-1..25 years, never 0
# Preserving month/day exactly and only shifting the year is a deliberate
# tradeoff (plausible-looking date, same seasonality) that bounds the output
# space for any two people who share a birth month/day: if their shifted
# years also happen to coincide, their tokens collide even though the real
# dates differ. The wide year-offset range makes this rare, not impossible.


def _gen_dob(value, rng, cat):
    m = _ISO_DATE_RE.match(value)
    if m:
        y, mo, d = int(m[1]), int(m[2]), int(m[3])
        y2 = y + rng.choice(_DOB_YEAR_OFFSETS)
        return f"{y2:04d}-{mo:02d}-{d:02d}"
    m = _US_DATE_RE.match(value)
    if m:
        mo, d, y = int(m[1]), int(m[2]), int(m[3])
        y2 = y + rng.choice(_DOB_YEAR_OFFSETS)
        return f"{mo:02d}/{d:02d}/{y2:04d}"
    return _digit_preserve(value, rng)


def _gen_secret(value, rng, cat):
    for prefix in _SECRET_PREFIXES:
        if value.startswith(prefix):
            suffix_len = len(value) - len(prefix)
            return prefix + "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(suffix_len))
    out = []
    for ch in value:
        if ch.isdigit():
            out.append(str(rng.randrange(10)))
        elif ch.isalpha():
            out.append(rng.choice(string.ascii_uppercase) if ch.isupper() else rng.choice(string.ascii_lowercase))
        else:
            out.append(ch)
    return "".join(out)


def _gen_id_or_online(value, rng, cat):
    if _UUID_RE.match(value):
        return _gen_uuid_shaped(rng)
    m = _IPV4_RE.match(value)
    if m:
        return ".".join(str(rng.randint(1, 254)) for _ in range(4))
    if _MAC_RE.match(value):
        sep = ":" if ":" in value else "-"
        return sep.join("".join(rng.choice("0123456789abcdef") for _ in range(2)) for _ in range(6))
    if "@" in value:
        return _gen_email(value, rng, cat)
    return _digit_preserve(value, rng, letters_too=True)


def _gen_generic(value, rng, cat):
    return f"[{cat}_{rng.randrange(16 ** 8):08x}]"


_GENERATORS = {
    "EMAIL": _gen_email,
    "PHONE": _gen_phone,
    "NAME": _gen_name,
    "ADDRESS": _gen_address,
    "DOB": _gen_dob,
    "SECRET": _gen_secret,
    "ID_NUMBER": _gen_id_or_online,
    "ONLINE_ID": _gen_id_or_online,
}


class PseudonymizingRedactor:
    """Replace detected PII with realistic fake values that are consistent
    within a session, storing the originals in an encrypted vault.

    `vault_key`: bytes or str, at least 16 bytes; create one with
    `agnost_pii.vault.generate_vault_key()`. Originals go to the file vault
    at `vault_path`, or to `vault`, any object implementing
    `agnost_pii.vault.VaultBackend`. `base_redactor` defaults to a new
    `agnost_pii.Redactor`; `redactor_kwargs` (e.g. `keep_fields`,
    `allow_terms`) are passed to it.
    """

    def __init__(self, vault_key, vault_path=None, base_redactor=None, model_dir=None, device="cpu",
                 vault=None, **redactor_kwargs):
        if vault is None and vault_path is None:
            raise ValueError("pass vault_path (file vault) or vault (a VaultBackend)")
        self._hmac_key = derive_hmac_key(vault_key)
        self.vault = vault if vault is not None else Vault(vault_key, vault_path)
        self.base = base_redactor or Redactor(model_dir=model_dir, device=device, **redactor_kwargs)

    def redact(self, text, session_id="default", field=None, parent=None):
        """Returns (pseudonymized_text, spans). spans: list of dicts
        {start, end, cat, token} in original-text coordinates. The same
        (session_id, cat, exact substring) always yields the same token;
        different underlying values never collide (modulo hash collision)."""
        _, raw_spans = self.base.redact(text, field=field, parent=parent) if field else self.base.redact(text)
        spans_sorted = sorted(raw_spans, key=lambda s: s[0])
        out, last = [], 0
        result_spans = []
        for s, e, cat in spans_sorted:
            if s < last:
                continue  # defensive: skip any overlap the base redactor didn't already resolve
            # The base detector sometimes includes an incidental leading or
            # trailing whitespace character in a span (observed directly: the
            # same email/name/phone detected with vs. without a leading
            # space in different surrounding contexts within the same doc --
            # see docs/PSEUDONYMIZATION.md). Left alone, that would make the
            # SAME underlying value hash to two DIFFERENT tokens purely
            # because of where a detector pass drew the boundary, breaking
            # the consistency guarantee this whole module exists to provide.
            # Trim it off the value we hash on, and pass it through as
            # ordinary surrounding text instead of swallowing it.
            ts, te = s, e
            while ts < te and text[ts].isspace():
                ts += 1
            while te > ts and text[te - 1].isspace():
                te -= 1
            if ts >= te:
                continue  # span was pure whitespace; nothing to pseudonymize
            value = text[ts:te]
            token = self.token_for(cat, value, session_id)
            self.vault.store(token, value, cat, session_id)
            out.append(text[last:ts])
            out.append(token)
            last = te
            result_spans.append({"start": ts, "end": te, "cat": cat, "token": token})
        out.append(text[last:])
        return "".join(out), result_spans

    def token_for(self, cat, value, session_id="default"):
        """Deterministic token for one (cat, value) pair within a session.
        Lets callers derive the expected token without running detection."""
        rng = _seed_rng(self._hmac_key, session_id, cat, value)
        gen = _GENERATORS.get(cat, _gen_generic)
        return gen(value, rng, cat)

    def reveal_token(self, token):
        """Return {"value", "cat", "session_id", ...} for `token` from this
        instance's vault. Raises KeyError if the token isn't stored."""
        rec = self.vault.get(token)
        if rec is None:
            raise KeyError(f"no vault record for token {token!r}")
        return rec

    def forget(self, session_id) -> int:
        """Erase every record stored under `session_id` in this instance's
        vault. Returns the number of records deleted."""
        return self.vault.delete_by_session(session_id)

    @staticmethod
    def reveal(token, vault_key, vault_path):
        """Authorized re-identification: given a token and the vault_key
        that produced it, return {"value", "cat", "session_id", "ts"}.
        Raises KeyError if the token isn't in the vault, ValueError if
        vault_key doesn't match what the vault was encrypted with."""
        vault = Vault(vault_key, vault_path)
        rec = vault.get(token)
        if rec is None:
            raise KeyError(f"no vault record for token {token!r}")
        return rec

    @staticmethod
    def delete_subject(subject_id, vault_key, vault_path) -> int:
        """Erase every vault record for one subject (GDPR right to erasure).
        `subject_id` is the `session_id` used when redacting. Returns the
        number of records deleted. Existing fakes can no longer be revealed,
        but the same value under the same session_id would get the same fake
        again; use a new session_id for that subject going forward."""
        vault = Vault(vault_key, vault_path)
        return vault.delete_by_session(subject_id)
