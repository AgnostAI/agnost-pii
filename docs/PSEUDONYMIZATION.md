# Reversible pseudonymization

`PseudonymizingRedactor` replaces each detected value with a realistic fake
instead of a placeholder, and stores the real value in an encrypted vault so
authorized users can recover it later. This is **pseudonymization, not
anonymization**: whoever holds the vault file and the key can recover every
original value.

## How it works

- Each fake value is derived from `HMAC(vault_key, session_id, category, value)`,
  so the same real value maps to the same fake everywhere within a
  `session_id`.
- Fakes keep the type of the original: names become plausible names, emails
  become valid emails on reserved domains (`.example`, `.test`, `.invalid`),
  phone numbers keep their digit count and punctuation, ID numbers keep their
  character pattern, dates keep their format.
- `session_id` sets the scope of consistency. Pass a trace ID for
  per-trace correlation, or a stable customer ID to correlate across traces.
- The real value is written to an append-only vault file, encrypted with
  Fernet. Token and encryption keys are derived separately from `vault_key`
  with HKDF.

```python
from agnost_pii.pseudonymize import PseudonymizingRedactor
from agnost_pii.vault import generate_vault_key

key = generate_vault_key()
r = PseudonymizingRedactor(vault_key=key, vault_path="./pii_vault.jsonl")
text, spans = r.redact("Hi, I'm Jane Doe (jane.doe@acme.com).", session_id="trace-abc123")

PseudonymizingRedactor.reveal(spans[0]["token"], vault_key=key, vault_path="./pii_vault.jsonl")
PseudonymizingRedactor.delete_subject("trace-abc123", vault_key=key, vault_path="./pii_vault.jsonl")
```

Vaults are compatible between the Python and JavaScript packages. The fake
values themselves differ between the two, because each uses its own seeded
random generator.

## Threat model

Protects against downstream systems (tracing backends, log stores, eval
tools) ever seeing real PII, while still letting them tell that two spans
refer to the same entity.

Does not protect against:

- **Key or vault compromise.** The key plus the vault file reveals
  everything. The key alone lets an attacker confirm a guessed value, which
  is enough to break low-entropy fields such as PINs.
- **Missed detections.** Anything the detector misses passes through
  unchanged.
- **Shape.** Phone numbers, IDs and dates keep their format on purpose,
  so an unusual format can itself be identifying.

Key rotation: `agnost_pii.vault.rotate_key(path, old_key, new_key)`
re-encrypts the vault in place; fakes produced after rotation differ for the
same values. Storage: the default vault is a local file created owner-only
(0600); pass `vault=` with your own backend (for example a KMS-encrypted
database) for per-tenant keys or access control. Not built in: access control
or audit logging on `reveal()`/`delete_subject()`.

## Deletion

`delete_subject(session_id, ...)` removes every vault record for that
`session_id` and rewrites the vault atomically. After deletion, existing
fakes can no longer be resolved. It does not alter copies of the redacted
text already stored elsewhere. If the same value is processed again under
the same `session_id`, it gets the same fake again.

## Limitations

- The vault is a single JSONL file, and every lookup and deletion scans it
  in full. That's fine for one pipeline. At high volume, replace the
  storage layer with an indexed store; the key derivation stays the same.
- NAME fakes come from a fixed word list, and DOB fakes only shift the
  year, so rare collisions between fakes in these two categories are
  possible.
- Consistency depends on the detector producing the same span boundaries
  each time a value appears. Spans are trimmed of whitespace before
  hashing, but other boundary differences produce different fakes.
