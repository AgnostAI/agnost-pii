"""Unit tests for agnost_pii.pseudonymize and agnost_pii.vault: deterministic
tokens, format preservation, vault encryption, reveal, and subject deletion."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agnost_pii.pseudonymize import PseudonymizingRedactor
from agnost_pii.vault import Vault, derive_fernet_key, derive_hmac_key, generate_vault_key


class _StubRedactor:
    """Returns pre-baked (start, end, cat) spans instead of running the model."""

    def __init__(self, spans):
        self._spans = spans

    def redact(self, text):
        return text, self._spans


def _find(text, needle):
    i = text.index(needle)
    return i, i + len(needle)


class TestTokenDeterminism(unittest.TestCase):
    def setUp(self):
        self.key = generate_vault_key()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.vault_path = Path(self.tmpdir.name) / "vault.jsonl"

    def tearDown(self):
        self.tmpdir.cleanup()

    def _redactor(self, spans):
        stub = _StubRedactor(spans)
        return PseudonymizingRedactor(vault_key=self.key, vault_path=self.vault_path, base_redactor=stub)

    def test_same_value_same_session_same_token(self):
        text = "Contact jane@acme.com or jane@acme.com again."
        s1, e1 = _find(text, "jane@acme.com")
        s2 = text.index("jane@acme.com", e1)
        spans = [(s1, e1, "EMAIL"), (s2, s2 + len("jane@acme.com"), "EMAIL")]
        r = self._redactor(spans)
        _, out_spans = r.redact(text, session_id="trace-1")
        self.assertEqual(out_spans[0]["token"], out_spans[1]["token"])

    def test_different_values_no_collision(self):
        r = self._redactor([])
        tokens = {r.token_for("EMAIL", f"user{i}@acme.com", "trace-1") for i in range(500)}
        self.assertEqual(len(tokens), 500)

    def test_same_value_different_session_different_token(self):
        r = self._redactor([])
        t1 = r.token_for("NAME", "Jane Smith", "trace-1")
        t2 = r.token_for("NAME", "Jane Smith", "trace-2")
        self.assertNotEqual(t1, t2)

    def test_same_value_same_session_across_redactor_instances(self):
        # determinism must come from (vault_key, session_id, cat, value), not
        # from any in-process state -- a fresh instance with the same key
        # must reproduce the same token.
        r1 = self._redactor([])
        r2 = self._redactor([])
        t1 = r1.token_for("PHONE", "+1-555-201-9933", "trace-7")
        t2 = r2.token_for("PHONE", "+1-555-201-9933", "trace-7")
        self.assertEqual(t1, t2)

    def test_different_vault_key_different_token(self):
        stub = _StubRedactor([])
        r1 = PseudonymizingRedactor(vault_key=generate_vault_key(), vault_path=self.vault_path, base_redactor=stub)
        r2 = PseudonymizingRedactor(vault_key=generate_vault_key(), vault_path=self.vault_path, base_redactor=stub)
        t1 = r1.token_for("NAME", "Jane Smith", "trace-1")
        t2 = r2.token_for("NAME", "Jane Smith", "trace-1")
        self.assertNotEqual(t1, t2)


class TestFormatPreservation(unittest.TestCase):
    def setUp(self):
        self.key = generate_vault_key()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.vault_path = Path(self.tmpdir.name) / "vault.jsonl"
        self.r = PseudonymizingRedactor(vault_key=self.key, vault_path=self.vault_path, base_redactor=_StubRedactor([]))

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_email_shape(self):
        tok = self.r.token_for("EMAIL", "john.smith@example.org", "s1")
        self.assertRegex(tok, r"^[a-z]+@[a-z]+\.(example|test|invalid)$")

    def test_phone_shape_preserved(self):
        original = "+1 (555) 201-9933"
        tok = self.r.token_for("PHONE", original, "s1")
        self.assertEqual(len(tok), len(original))
        for a, b in zip(original, tok):
            self.assertEqual(a.isdigit(), b.isdigit())
            if not a.isdigit():
                self.assertEqual(a, b)

    def test_uuid_shape_preserved(self):
        original = "f47ac10b-58cc-4372-a567-0e02b2c3d479"
        tok = self.r.token_for("ID_NUMBER", original, "s1")
        import re
        self.assertRegex(tok, r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
        self.assertNotEqual(tok, original)

    def test_ipv4_shape_preserved(self):
        tok = self.r.token_for("ONLINE_ID", "192.168.1.42", "s1")
        parts = tok.split(".")
        self.assertEqual(len(parts), 4)
        self.assertTrue(all(p.isdigit() and 1 <= int(p) <= 254 for p in parts))

    def test_dob_shape_preserved_and_plausible(self):
        tok = self.r.token_for("DOB", "1988-04-12", "s1")
        self.assertRegex(tok, r"^\d{4}-\d{2}-\d{2}$")
        self.assertNotEqual(tok, "1988-04-12")

    def test_secret_prefix_preserved(self):
        tok = self.r.token_for("SECRET", "sk_live_abcdEFGH1234", "s1")
        self.assertTrue(tok.startswith("sk_live_"))
        self.assertEqual(len(tok), len("sk_live_abcdEFGH1234"))
        self.assertNotEqual(tok, "sk_live_abcdEFGH1234")


class TestBoundaryWhitespaceConsistency(unittest.TestCase):
    """Regression test for a real failure found while building the
    pseudonymization-consistency benchmark: the base detector sometimes
    includes an incidental leading/trailing space in one occurrence of a
    value but not another (observed directly on real agent_traces docs),
    which would otherwise hash to two different tokens for the same value."""

    def setUp(self):
        self.key = generate_vault_key()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.vault_path = Path(self.tmpdir.name) / "vault.jsonl"

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_leading_space_in_one_span_does_not_break_consistency(self):
        text = "Contact: jane.doe@acme.com and again jane.doe@acme.com."
        s1 = text.index("jane.doe@acme.com")  # no leading space captured
        e1 = s1 + len("jane.doe@acme.com")
        s2_word_start = text.index("and again") + len("and again")  # the space right after "again"
        e2 = s2_word_start + len(" jane.doe@acme.com")
        self.assertEqual(text[s2_word_start:e2], " jane.doe@acme.com")  # sanity-check the fixture
        stub = _StubRedactor([(s1, e1, "EMAIL"), (s2_word_start, e2, "EMAIL")])
        r = PseudonymizingRedactor(vault_key=self.key, vault_path=self.vault_path, base_redactor=stub)
        _, spans = r.redact(text, session_id="trace-1")
        self.assertEqual(spans[0]["token"], spans[1]["token"])
        # the trimmed span shouldn't have swallowed the leading space into the token
        self.assertEqual(spans[1]["start"], s2_word_start + 1)


class TestVaultReveal(unittest.TestCase):
    def setUp(self):
        self.key = generate_vault_key()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.vault_path = Path(self.tmpdir.name) / "vault.jsonl"

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_reveal_roundtrip(self):
        text = "Email me at priya.nair@example.org please."
        s, e = _find(text, "priya.nair@example.org")
        stub = _StubRedactor([(s, e, "EMAIL")])
        r = PseudonymizingRedactor(vault_key=self.key, vault_path=self.vault_path, base_redactor=stub)
        redacted, spans = r.redact(text, session_id="trace-9")
        self.assertNotIn("priya.nair@example.org", redacted)
        token = spans[0]["token"]
        self.assertIn(token, redacted)
        rec = PseudonymizingRedactor.reveal(token, vault_key=self.key, vault_path=self.vault_path)
        self.assertEqual(rec["value"], "priya.nair@example.org")
        self.assertEqual(rec["cat"], "EMAIL")
        self.assertEqual(rec["session_id"], "trace-9")

    def test_vault_file_never_contains_plaintext(self):
        text = "SSN 123-45-6789 on file."
        s, e = _find(text, "123-45-6789")
        stub = _StubRedactor([(s, e, "ID_NUMBER")])
        r = PseudonymizingRedactor(vault_key=self.key, vault_path=self.vault_path, base_redactor=stub)
        r.redact(text, session_id="trace-1")
        raw = self.vault_path.read_text()
        self.assertNotIn("123-45-6789", raw)

    def test_reveal_with_wrong_key_fails(self):
        text = "Email me at priya.nair@example.org please."
        s, e = _find(text, "priya.nair@example.org")
        stub = _StubRedactor([(s, e, "EMAIL")])
        r = PseudonymizingRedactor(vault_key=self.key, vault_path=self.vault_path, base_redactor=stub)
        _, spans = r.redact(text, session_id="trace-9")
        token = spans[0]["token"]
        wrong_key = generate_vault_key()
        with self.assertRaises((ValueError, KeyError)):
            PseudonymizingRedactor.reveal(token, vault_key=wrong_key, vault_path=self.vault_path)

    def test_reveal_unknown_token_raises_keyerror(self):
        with self.assertRaises(KeyError):
            PseudonymizingRedactor.reveal("nope@meridian.example", vault_key=self.key, vault_path=self.vault_path)

    def test_repeated_value_does_not_duplicate_vault_rows(self):
        text = "a@b.com a@b.com a@b.com"
        spans = []
        idx = 0
        for _ in range(3):
            s = text.index("a@b.com", idx)
            e = s + len("a@b.com")
            spans.append((s, e, "EMAIL"))
            idx = e
        stub = _StubRedactor(spans)
        r = PseudonymizingRedactor(vault_key=self.key, vault_path=self.vault_path, base_redactor=stub)
        r.redact(text, session_id="trace-1")
        lines = [l for l in self.vault_path.read_text().splitlines() if l.strip()]
        self.assertEqual(len(lines), 1)


class TestKeyDerivation(unittest.TestCase):
    def test_hmac_and_fernet_keys_are_independent(self):
        key = generate_vault_key()
        self.assertNotEqual(derive_hmac_key(key), derive_fernet_key(key))

    def test_short_key_rejected(self):
        with self.assertRaises(ValueError):
            Vault(b"short", Path(tempfile.mkdtemp()) / "v.jsonl")


class TestSubjectDeletion(unittest.TestCase):
    """Per-subject (session_id-indexed) vault deletion -- GDPR 'right to be
    forgotten' support."""

    def setUp(self):
        self.key = generate_vault_key()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.vault_path = Path(self.tmpdir.name) / "vault.jsonl"

    def tearDown(self):
        self.tmpdir.cleanup()

    def _redact(self, text, spans, session_id):
        stub = _StubRedactor(spans)
        r = PseudonymizingRedactor(vault_key=self.key, vault_path=self.vault_path, base_redactor=stub)
        return r.redact(text, session_id=session_id)

    def test_delete_subject_erases_only_that_subjects_tokens(self):
        t1 = "Email jane@acme.com, phone 555-201-9933."
        s1, e1 = _find(t1, "jane@acme.com")
        s2, e2 = _find(t1, "555-201-9933")
        _, spans_a = self._redact(t1, [(s1, e1, "EMAIL"), (s2, e2, "PHONE")], "subject-A")

        t2 = "Email bob@acme.com."
        s3, e3 = _find(t2, "bob@acme.com")
        _, spans_b = self._redact(t2, [(s3, e3, "EMAIL")], "subject-B")

        token_a_email = spans_a[0]["token"]
        token_a_phone = spans_a[1]["token"]
        token_b_email = spans_b[0]["token"]

        # sanity: all three are revealable before deletion
        for tok in (token_a_email, token_a_phone, token_b_email):
            PseudonymizingRedactor.reveal(tok, vault_key=self.key, vault_path=self.vault_path)

        n = PseudonymizingRedactor.delete_subject("subject-A", vault_key=self.key, vault_path=self.vault_path)
        self.assertEqual(n, 2)

        for tok in (token_a_email, token_a_phone):
            with self.assertRaises(KeyError):
                PseudonymizingRedactor.reveal(tok, vault_key=self.key, vault_path=self.vault_path)
        # subject B's record survives untouched
        rec_b = PseudonymizingRedactor.reveal(token_b_email, vault_key=self.key, vault_path=self.vault_path)
        self.assertEqual(rec_b["value"], "bob@acme.com")

    def test_delete_subject_unknown_session_is_a_noop(self):
        n = PseudonymizingRedactor.delete_subject("never-seen", vault_key=self.key, vault_path=self.vault_path)
        self.assertEqual(n, 0)

    def test_delete_subject_on_empty_vault_file_is_a_noop(self):
        # vault_path doesn't even exist yet -- no redact() call made.
        n = PseudonymizingRedactor.delete_subject("whoever", vault_key=self.key, vault_path=self.vault_path)
        self.assertEqual(n, 0)
        self.assertFalse(self.vault_path.exists())

    def test_tokens_for_session_lookup(self):
        t1 = "Email jane@acme.com again jane@acme.com."
        s1, e1 = _find(t1, "jane@acme.com")
        s2 = t1.index("jane@acme.com", e1)
        _, spans = self._redact(
            t1, [(s1, e1, "EMAIL"), (s2, s2 + len("jane@acme.com"), "EMAIL")], "subject-C"
        )
        vault = Vault(self.key, self.vault_path)
        toks = vault.tokens_for_session("subject-C")
        self.assertEqual(len(toks), 1)  # same value -> same token -> one vault row
        self.assertEqual(toks[0], spans[0]["token"])

    def test_deletion_is_crash_safe_atomic_rewrite(self):
        # After delete_by_session, the vault file itself must contain no
        # stray .tmp artifact and must still be valid JSONL.
        t1 = "Email jane@acme.com."
        s1, e1 = _find(t1, "jane@acme.com")
        self._redact(t1, [(s1, e1, "EMAIL")], "subject-D")
        vault = Vault(self.key, self.vault_path)
        vault.delete_by_session("subject-D")
        tmp_path = self.vault_path.with_suffix(self.vault_path.suffix + ".tmp")
        self.assertFalse(tmp_path.exists())
        self.assertTrue(self.vault_path.exists())  # rewritten (now empty) file still present

    def test_redact_again_after_deletion_reproduces_same_token(self):
        # deterministic token derivation is a pure function of
        # (vault_key, session_id, cat, value) -- it doesn't depend on
        # whether a vault row for it currently exists. Documented explicitly
        # in delete_subject()'s docstring, verified here.
        t1 = "Email jane@acme.com."
        s1, e1 = _find(t1, "jane@acme.com")
        _, spans_before = self._redact(t1, [(s1, e1, "EMAIL")], "subject-E")
        token_before = spans_before[0]["token"]
        PseudonymizingRedactor.delete_subject("subject-E", vault_key=self.key, vault_path=self.vault_path)
        _, spans_after = self._redact(t1, [(s1, e1, "EMAIL")], "subject-E")
        self.assertEqual(token_before, spans_after[0]["token"])
        # and it's revealable again, since redact() re-stores it
        rec = PseudonymizingRedactor.reveal(token_before, vault_key=self.key, vault_path=self.vault_path)
        self.assertEqual(rec["value"], "jane@acme.com")


class TestRealModelIntegration(unittest.TestCase):
    """One true end-to-end test against the shipped model (slow: loads the
    32M checkpoint)."""

    def test_with_real_model(self):
        from agnost_pii import Redactor
        key = generate_vault_key()
        tmpdir = tempfile.TemporaryDirectory()
        try:
            vault_path = Path(tmpdir.name) / "vault.jsonl"
            base = Redactor()
            r = PseudonymizingRedactor(vault_key=key, vault_path=vault_path, base_redactor=base)
            text1 = "Hi, I'm Jane Doe, reach me at jane.doe@acme.com."
            text2 = "Follow-up: jane.doe@acme.com confirmed the order."
            red1, spans1 = r.redact(text1, session_id="trace-real-1")
            red2, spans2 = r.redact(text2, session_id="trace-real-1")
            self.assertNotIn("jane.doe@acme.com", red1)
            self.assertNotIn("jane.doe@acme.com", red2)
            email_tokens_1 = [s["token"] for s in spans1 if s["cat"] == "EMAIL"]
            email_tokens_2 = [s["token"] for s in spans2 if s["cat"] == "EMAIL"]
            self.assertTrue(email_tokens_1)
            self.assertTrue(email_tokens_2)
            self.assertEqual(email_tokens_1[0], email_tokens_2[0])
            rec = PseudonymizingRedactor.reveal(email_tokens_1[0], vault_key=key, vault_path=vault_path)
            # strip() keeps this robust to span-boundary whitespace.
            self.assertEqual(rec["value"].strip(), "jane.doe@acme.com")
        finally:
            tmpdir.cleanup()


if __name__ == "__main__":
    unittest.main()
