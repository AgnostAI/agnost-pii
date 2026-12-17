"""Cookie and credential values in `{"name": ..., "value": ...}` entries
(Playwright / CDP / HAR cookies) are redacted; ordinary name/value pairs are
not."""
import json
import unittest

from agnost_pii import Redactor
from agnost_pii._model.validators import Validators, secret_pair

AUTH = "6f1ed002ab5595859014ebf0951522d9e6b3ff8a"
CT0 = ("a3b1f6c2d8e94a7b5c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b"
       "3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d"
       "5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b")
SID = "9b74c9897bac770ffc029102a200c5de2f1a0c7e"

SET_COOKIES = {
    "tool": "browser.set_cookies",
    "args": {"cookies": [
        {"name": "auth_token", "value": AUTH, "domain": ".x.com"},
        {"name": "ct0", "value": CT0, "domain": ".x.com"},
    ]},
}

BENIGN = [
    {"name": "theme", "value": "dark"},
    {"name": "session", "value": "morning"},
    {"name": "lang", "value": "en-US", "domain": ".x.com"},
    {"name": "auth_method", "value": "oauth2_client_credentials"},
    {"name": "token_type", "value": "Bearer"},
    {"name": "commit", "value": "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3", "url": "https://github.com/acme/app"},
]


def flagged(text):
    return {text[s:e] for s, e, _ in Validators(enabled=["secret_pair"]).detect(text)}


class SecretPairRuleTest(unittest.TestCase):
    def test_cookies_and_secret_names(self):
        for obj, parent in [
            ({"name": "ct0", "value": CT0, "domain": ".x.com"}, None),
            ({"name": "ct0", "value": CT0, "url": "https://x.com"}, "cookies"),
            ({"name": "session", "value": SID}, None),
            ({"name": "sid", "value": SID}, None),
            ({"name": "JSESSIONID", "value": SID.upper()}, None),
            ({"name": "XSRF-TOKEN", "value": SID}, None),
        ]:
            with self.subTest(obj=obj):
                self.assertTrue(secret_pair(obj, parent))

    def test_ordinary_pairs(self):
        for obj in BENIGN + [{"name": "auth_token", "value": "short1"}]:
            with self.subTest(obj=obj):
                self.assertFalse(secret_pair(obj))

    def test_flat_json_text(self):
        text = json.dumps(SET_COOKIES)
        self.assertEqual(flagged(text), {AUTH, CT0})
        self.assertEqual(flagged(json.dumps({"arguments": text})), {AUTH, CT0})  # escaped JSON string
        self.assertEqual(flagged(json.dumps({"name": "sid", "value": SID})), {SID})
        self.assertEqual(flagged(json.dumps({"cookies": [{"name": "li_at", "value": SID, "url": "https://x.com"}]})),
                         {SID})
        self.assertEqual(flagged(json.dumps(BENIGN)), set())


class SecretPairRedactionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Redactor()

    def test_redact_text(self):
        out, _ = self.r.redact(json.dumps(SET_COOKIES))
        self.assertNotIn(AUTH, out)
        self.assertNotIn(CT0, out)
        self.assertIn('"name": "auth_token"', out)
        out, _ = self.r.redact(json.dumps({"name": "session", "value": SID}))
        self.assertNotIn(SID, out)

    def test_redact_value(self):
        out = self.r.redact_value(SET_COOKIES)
        cookies = out["args"]["cookies"]
        self.assertEqual([c["value"] for c in cookies], ["[SECRET_1]", "[SECRET_2]"])
        self.assertEqual([c["name"] for c in cookies], ["auth_token", "ct0"])
        self.assertEqual(self.r.redact_value({"name": "sid", "value": SID})["value"], "[SECRET_1]")

    def test_ordinary_pairs_untouched(self):
        self.assertEqual(self.r.redact_value(BENIGN), BENIGN)
        self.assertEqual(self.r.redact(json.dumps(BENIGN))[0], json.dumps(BENIGN))


if __name__ == "__main__":
    unittest.main()
