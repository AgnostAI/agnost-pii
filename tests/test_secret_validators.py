"""Unit tests for the secret/API-key validator patterns."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from agnost_pii._model.validators import Validators, KEY_PREFIX_RX, PEM_RX  # noqa: E402


def secret_spans(text):
    v = Validators(enabled=["key_prefix", "pem"])
    return v.detect(text)


class TestNewKeyPrefixPatterns(unittest.TestCase):
    def assert_secret(self, text, needle=None):
        spans = secret_spans(text)
        self.assertTrue(spans, f"expected a SECRET span in: {text!r}")
        for s, e, cat in spans:
            self.assertEqual(cat, "SECRET")
        if needle is not None:
            matched = "".join(sorted(text[s:e] for s, e, _ in spans))
            self.assertIn(needle, text[spans[0][0]:spans[0][1]])

    def test_stripe_restricted_live(self):
        self.assert_secret("key=rk_live_51H8xyzabcd1234567890abc stored in env")

    def test_stripe_restricted_test(self):
        self.assert_secret("rk_test_51H8xyzabcd1234567890abc")

    def test_stripe_webhook_secret(self):
        self.assert_secret("STRIPE_WEBHOOK_SECRET=whsec_1234567890abcdefghijklmno")

    def test_slack_app_level_token(self):
        self.assert_secret("export SLACK_APP_TOKEN=xapp-1-A01234567-1234567890-abcdefabcdefabcdefabcdef1234")

    def test_slack_rotated_token_xoxe(self):
        self.assert_secret("token: xoxe-1-abcdefghijklmno1234567890")

    def test_slack_refresh_token_xoxe_xoxp(self):
        self.assert_secret("refresh_token=xoxe.xoxp-1-abcdefghijklmno1234567890")

    def test_slack_legacy_refresh_xoxr(self):
        self.assert_secret("xoxr-1234567890-abcdefghij")

    def test_npm_token(self):
        self.assert_secret("//registry.npmjs.org/:_authToken=npm_1234567890abcdefghijklmnopqrstuvwxyz")

    def test_pypi_token(self):
        self.assert_secret(
            "password = pypi-AgEIcHlwaS5vcmcAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        )

    def test_gcp_api_key_correct_length(self):
        # AIza + 35 chars = 39 total, per Google's documented API key shape.
        key = "AIza" + "A" * 35
        self.assertEqual(len(key), 39)
        self.assert_secret(f"GOOGLE_API_KEY={key}")

    def test_gcp_api_key_too_short_not_flagged(self):
        # Fewer than 35 trailing chars should not match the exact-length pattern.
        short = "AIza" + "A" * 20
        m = KEY_PREFIX_RX.search(short)
        self.assertIsNone(m)


class TestNewPemPatterns(unittest.TestCase):
    def test_ssh2_encrypted_private_key(self):
        text = "-----BEGIN SSH2 ENCRYPTED PRIVATE KEY-----\nAAAAB3NzaC1yc2EAAAA\n-----END SSH2 ENCRYPTED PRIVATE KEY-----"
        m = PEM_RX.search(text)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(0), text)

    def test_pgp_private_key_block(self):
        text = "-----BEGIN PGP PRIVATE KEY BLOCK-----\nlQOYBF...\n-----END PGP PRIVATE KEY BLOCK-----"
        m = PEM_RX.search(text)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(0), text)

    def test_existing_rsa_still_works(self):
        text = "-----BEGIN RSA PRIVATE KEY-----\nAAAA\n-----END RSA PRIVATE KEY-----"
        self.assertIsNotNone(PEM_RX.search(text))


class TestNegativesNotFlagged(unittest.TestCase):
    """Strings on POLICY.md's 'Never redact' list must not match the new patterns."""

    def assert_clean(self, text):
        spans = secret_spans(text)
        self.assertEqual(spans, [], f"should not have flagged anything in: {text!r}, got {spans}")

    def test_uuid(self):
        self.assert_clean("request_id: 550e8400-e29b-41d4-a716-446655440000")

    def test_git_sha(self):
        self.assert_clean("commit a1b2c3d4e5f67890123456789012345678901234")

    def test_order_id(self):
        self.assert_clean("order-20231201-0001234")

    def test_k8s_pod_name(self):
        self.assert_clean("pod/payments-api-7d4f8b9c6-xk2lp restarted")

    def test_trace_span_id(self):
        self.assert_clean("trace_id=4bf92f3577b34da6a3ce929d0e0e4736 span_id=00f067aa0ba902b7")

    def test_short_aiza_lookalike(self):
        self.assert_clean("AIzaTooShortToBeAKey")

    def test_base64_blob_no_prefix(self):
        # A bare base64-looking blob with no secret-shaped prefix and no keyword
        # context must not be flagged (no entropy heuristic, by design).
        self.assert_clean("payload: SGVsbG8gd29ybGQgdGhpcyBpcyBhIHRlc3Qgb2YgYmFzZTY0IGVuY29kaW5n")

    def test_hex_hash_no_prefix(self):
        self.assert_clean("sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")


if __name__ == "__main__":
    unittest.main()
