"""Encrypted, file-based vault for reversible pseudonymization.

`vault_key` is never used directly: HKDF-SHA256 derives two separate keys
from it, one for the HMAC that produces fake values and one for Fernet
encryption of vault records. The vault is an append-only JSONL file holding
each fake value next to the encrypted original. Lookups and deletions scan
the file. Anyone with the key and the file can recover every original value.

New vault files are created readable by the owner only (mode 0600). For a
database or KMS-backed store, implement `VaultBackend` and pass it to
`PseudonymizingRedactor(vault=...)`.
"""
import base64
import json
import os
import time
from pathlib import Path
from typing import Optional, Protocol

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

# HKDF salt/info strings are part of the on-disk format: changing them breaks
# compatibility with existing vaults (and with the TypeScript SDK).
_HKDF_SALT = b"agnost-pii-pseudonymize-v1"  # not secret; only the vault_key is.


def generate_vault_key() -> bytes:
    """Generate a new random vault key. Store it securely: without it, vault
    records can't be decrypted. See `rotate_key` to change it."""
    return Fernet.generate_key()


class VaultBackend(Protocol):
    """Storage interface for `PseudonymizingRedactor(vault=...)`."""

    def store(self, token: str, value: str, cat: str, session_id: str) -> None: ...

    def get(self, token: str) -> Optional[dict]: ...

    def delete_by_session(self, session_id: str) -> int: ...


def _append_private(path: Path, line: str) -> None:
    """Append one line, creating the file with mode 0600 if it is new."""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _write_private_atomic(path: Path, lines) -> None:
    """Replace `path` with `lines` atomically; the result has mode 0600."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, path)


def rotate_key(vault_path, old_key, new_key) -> int:
    """Re-encrypt every record in the vault file with `new_key`, atomically.
    Existing tokens keep resolving with the new key. Tokens produced after
    rotation differ for the same values, because the token HMAC key is
    derived from the vault key. Returns the number of records re-encrypted."""
    path = Path(vault_path)
    if not path.exists():
        return 0
    old, new = Fernet(derive_fernet_key(old_key)), Fernet(derive_fernet_key(new_key))
    lines = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            try:
                pt = old.decrypt(row["ct"].encode("ascii"))
            except InvalidToken as e:
                raise ValueError("could not decrypt vault record with old_key") from e
            row["ct"] = new.encrypt(pt).decode("ascii")
            lines.append(json.dumps(row, ensure_ascii=False))
    _write_private_atomic(path, lines)
    return len(lines)


def _normalize_key(vault_key) -> bytes:
    if isinstance(vault_key, str):
        vault_key = vault_key.encode("utf-8")
    if not isinstance(vault_key, (bytes, bytearray)):
        raise TypeError("vault_key must be bytes or str")
    if len(vault_key) < 16:
        raise ValueError("vault_key is too short to be a real secret (<16 bytes)")
    return bytes(vault_key)


def _hkdf(master: bytes, info: bytes, length: int = 32) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=_HKDF_SALT, info=info).derive(master)


def derive_hmac_key(vault_key) -> bytes:
    """32-byte key used to derive deterministic pseudonymization tokens.
    Domain-separated from the vault's at-rest encryption key below."""
    return _hkdf(_normalize_key(vault_key), b"agnost-pii:token-hmac-v1")


def derive_fernet_key(vault_key) -> bytes:
    raw = _hkdf(_normalize_key(vault_key), b"agnost-pii:vault-encryption-v1")
    return base64.urlsafe_b64encode(raw)


class Vault:
    """Encrypted append-only JSONL store: token -> {value, cat, session_id, ts}.
    Single file, single key; for high volume, swap in an indexed store."""

    def __init__(self, vault_key, path):
        self.path = Path(path)
        self.fernet = Fernet(derive_fernet_key(vault_key))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._written_tokens = set()  # avoid re-appending the same token repeatedly in one process

    def store(self, token: str, value, cat=None, session_id=None) -> None:
        """Append a record for `token`: either `store(token, value, cat,
        session_id)` (the `VaultBackend` form) or `store(token, record_dict)`.
        A token already written by this instance is not written again."""
        if token in self._written_tokens:
            return
        record = value if isinstance(value, dict) else {"value": value, "cat": cat, "session_id": session_id}
        payload = dict(record)
        payload.setdefault("ts", time.time())
        ct = self.fernet.encrypt(json.dumps(payload, ensure_ascii=False).encode("utf-8")).decode("ascii")
        line = json.dumps({"token": token, "ct": ct}, ensure_ascii=False)
        _append_private(self.path, line)
        self._written_tokens.add(token)

    def get(self, token: str):
        """Return the decrypted record dict for `token`, or None if not
        found. Raises ValueError if the vault_key doesn't match what the
        vault was written with (wrong key, or the file is corrupted)."""
        if not self.path.exists():
            return None
        found_ct = None
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row["token"] == token:
                    found_ct = row["ct"]
        if found_ct is None:
            return None
        try:
            return json.loads(self.fernet.decrypt(found_ct.encode("ascii")).decode("utf-8"))
        except InvalidToken as e:
            raise ValueError(
                "could not decrypt vault record -- wrong vault_key, or the vault file is corrupted"
            ) from e

    def tokens_for_session(self, session_id: str):
        """Return every token stored under `session_id` (scans the whole vault)."""
        if not self.path.exists():
            return []
        matches = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                try:
                    rec = json.loads(self.fernet.decrypt(row["ct"].encode("ascii")).decode("utf-8"))
                except InvalidToken as e:
                    raise ValueError(
                        "could not decrypt vault record -- wrong vault_key, or the vault file is corrupted"
                    ) from e
                if rec.get("session_id") == session_id:
                    matches.append(row["token"])
        return matches

    def delete_by_session(self, session_id: str) -> int:
        """Erase every record stored under `session_id` and atomically rewrite
        the vault file. Returns the number of records erased. `session_id`
        is the only subject handle the vault has: map people to session IDs
        yourself."""
        if not self.path.exists():
            return 0
        keep_lines = []
        deleted = 0
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                try:
                    rec = json.loads(self.fernet.decrypt(row["ct"].encode("ascii")).decode("utf-8"))
                except InvalidToken as e:
                    raise ValueError(
                        "could not decrypt vault record -- wrong vault_key, or the vault file is corrupted"
                    ) from e
                if rec.get("session_id") == session_id:
                    deleted += 1
                    self._written_tokens.discard(row["token"])
                else:
                    keep_lines.append(stripped)
        if deleted == 0:
            return 0
        _write_private_atomic(self.path, keep_lines)
        return deleted
