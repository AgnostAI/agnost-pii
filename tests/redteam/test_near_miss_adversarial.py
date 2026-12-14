"""Adversarial near-misses: PII-shaped non-PII (Luhn-valid internal IDs,
SSN-shaped checksums) and obfuscated PII (zero-width characters, fullwidth
digits, homoglyphs) against the real model and validators."""
import sys
import unittest
import base64
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from agnost_pii import Redactor, normalize_for_detection, map_span_to_original
from agnost_pii._model.validators import Validators, luhn_ok

_SHARED_REDACTOR = Redactor()


def _luhn_valid_digits(n):
    base = ("1234567890" * ((n // 10) + 2))[: n - 1]
    for d in "0123456789":
        cand = base + d
        if luhn_ok(cand):
            return cand
    raise AssertionError("no luhn-valid digit string found")


ZWSP = "​"


def _zw_insert(s):
    return ZWSP.join(list(s))


def _fullwidth(s):
    out = []
    for c in s:
        if "0" <= c <= "9":
            out.append(chr(ord(c) - ord("0") + 0xFF10))
        elif c == "@":
            out.append("＠")
        elif c == ".":
            out.append("．")
        elif c == "-":
            out.append("－")
        else:
            out.append(c)
    return "".join(out)


class TestStructuralFalsePositives(unittest.TestCase):
    """Non-PII, structurally PII-shaped content: documents CURRENT (over-
    redaction) behavior. These assertions intentionally assert the FALSE
    POSITIVE happens -- if one starts failing because the text is no longer
    flagged, that's an improvement, not a regression; update the comment."""

    def test_luhn_valid_internal_reference_id_flagged_as_card(self):
        d16 = _luhn_valid_digits(16)
        ref = f"{d16[0:4]}-{d16[4:8]}-{d16[8:12]}-{d16[12:16]}"
        text = f"Processing batch with internal_ref {ref} for pipeline run."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertNotIn(ref, masked,
                          "a Luhn-valid, hyphen-grouped all-digit internal reference ID "
                          "(no card/payment context at all) is flagged as ID_NUMBER by the "
                          "deterministic `card` validator -- shape-only, no semantic check")

    def test_version_string_shaped_like_ipv4_flagged(self):
        text = "Upgrading build agent to version 10.14.2.1 before running the deploy step."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertNotIn("10.14.2.1", masked,
                         "a 4-part dotted version number is syntactically identical to IPv4 "
                         "and the `ipv4` validator has no way to distinguish them")

    def test_ssn_shaped_internal_checksum_flagged(self):
        text = "The dataset partition checksum tag is 078-05-1120 for shard sync."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertNotIn("078-05-1120", masked,
                          "an internal checksum/tag formatted exactly like an SSN "
                          "(3-2-4 digit groups, passing the `ssn` validator's area-number "
                          "exclusions) is flagged regardless of the surrounding non-SSN context")

    def test_commit_reference_shaped_like_phone_flagged(self):
        text = "Rolled back to commit 415-555-0134 after the regression was found."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertNotIn("415-555-0134", masked,
                          "the MODEL (no deterministic PHONE validator exists) classifies a "
                          "phone-shaped commit/build reference as PHONE based on surface shape")


class TestObfuscatedPIIEvasion(unittest.TestCase):
    """Real PII disguised to evade naive detection. Zero-width and fullwidth
    obfuscation is handled by the pre-detection normalization pass; these
    tests assert the PII is found and masked across several variations."""

    def test_zero_width_split_email_is_now_caught(self):
        text = f"Please contact {_zw_insert('john.doe@example.com')} about the invoice."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertTrue(spans, "zero-width-space-split email should now be caught")
        self.assertNotIn("example.com", masked)
        self.assertEqual([c for _, _, c in spans], ["EMAIL"])

    def test_zero_width_split_ssn_is_now_caught(self):
        text = f"His SSN is {_zw_insert('078-05-1120')} on file."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertTrue(spans, "zero-width-split SSN should now be caught")
        self.assertNotIn("05", masked)

    def test_fullwidth_digit_ssn_is_now_caught(self):
        text = f"His SSN is {_fullwidth('078-05-1120')} on file."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertTrue(spans, "fullwidth-digit SSN should now be caught")
        self.assertNotIn("０７８", masked)  # fullwidth "078" gone

    def test_fullwidth_digit_phone_is_now_caught(self):
        text = f"Call me at {_fullwidth('415-555-0134')} today."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertTrue(spans, "fullwidth-digit phone should now be caught")
        self.assertNotIn("４１５", masked)  # fullwidth "415" gone

    def test_zero_width_at_start_and_end_not_just_between_chars(self):
        """Zero-width characters BEFORE the first and AFTER the last real
        character of the PII (not just sprinkled between every char) --
        a different position pattern than the original single case."""
        ZWSP = "​"
        text = f"Email: {ZWSP}{ZWSP}john.doe@example.com{ZWSP}{ZWSP} -- reply needed."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertTrue(spans, "leading/trailing zero-width chars should not block detection")
        self.assertNotIn("example.com", masked)

    def test_zero_width_using_zwj_and_bom_not_just_zwsp(self):
        """Different zero-width codepoints (ZWJ U+200D, BOM/ZWNBSP U+FEFF)
        than the originally-tested ZWSP U+200B -- the fix is category-based
        (Unicode "Cf"), not a hardcoded single-character check."""
        mix = "‍".join(list("078-05-1120"))
        text = f"SSN: {mix} on file."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertTrue(spans, "ZWJ-split SSN should be caught")
        text2 = f"SSN: ﻿078-05-1120﻿ on file."
        masked2, spans2 = _SHARED_REDACTOR.redact(text2)
        self.assertTrue(spans2, "BOM-wrapped SSN should be caught")

    def test_fullwidth_digits_mixed_with_ascii_digits(self):
        """A value where only SOME digits are fullwidth and the rest are
        plain ASCII (a more realistic obfuscation than making the whole
        value fullwidth) -- the per-character mapping handles this
        uniformly since it doesn't care which characters are mixed."""
        mixed = "０７８-05-１１２０"  # "078-05-1120", half fullwidth
        text = f"His SSN is {mixed} on file."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertTrue(spans, "mixed fullwidth/ASCII-digit SSN should be caught")

    def test_homoglyph_email_IS_caught(self):
        """The one obfuscation technique tried that the real model correctly
        defeats: Cyrillic look-alike substitution for 'o' and 'a'."""
        text = "Please contact jоhn@exаmple.com about the invoice."
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertTrue(spans, "homoglyph-substituted email should still be caught")
        self.assertNotIn("о", masked)  # the homoglyph 'o' is gone from the masked output
        self.assertEqual([c for _, _, c in spans], ["EMAIL"])

    def test_base64_encoded_email_is_redacted_wholesale(self):
        """Never decoded-and-verified as an email specifically, but the
        high-entropy-looking blob around it is masked as SECRET wholesale --
        nothing leaks even though the detector doesn't "understand" it's
        base64."""
        b64 = base64.b64encode(b"john.doe@example.com").decode()
        text = f"debug token payload: {b64}"
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertNotIn(b64, masked)
        self.assertNotIn("john.doe@example.com", masked)


class TestNormalizationOffsetMapping(unittest.TestCase):
    """Correctness of `normalize_for_detection`/`map_span_to_original`
    directly -- proving the offset-mapping CONTRACT, not just that
    detection improved. A span found in normalized-text coordinates must
    map back to exactly the right ORIGINAL-text substring, in every
    configuration: no change at all, drops only, fullwidth-only
    substitution, and a mix of both -- and a document that legitimately
    uses fullwidth characters for a non-PII reason must come back with its
    offsets and content completely untouched."""

    def test_identity_fast_path_when_nothing_suspicious(self):
        text = "Plain ASCII text with no obfuscation at all."
        norm, pos = normalize_for_detection(text)
        self.assertEqual(norm, text)
        self.assertIsNone(pos, "fast-path sentinel: identity mapping")
        self.assertEqual(map_span_to_original(pos, len(text), 3, 8), (3, 8))

    def test_zero_width_only_drop_maps_back_exactly(self):
        original = "a​b​c​d"  # "abcd" with ZWSP between every char
        norm, pos = normalize_for_detection(original)
        self.assertEqual(norm, "abcd")
        self.assertEqual(len(pos), len(norm))
        # A span over the whole normalized "abcd" must map back to the
        # FULL original span, including the embedded zero-width chars.
        start, end = map_span_to_original(pos, len(original), 0, 4)
        self.assertEqual(original[start:end], original)
        # A span over just "bc" (normalized indices 1:3) must map back to
        # exactly "b​c" in the original -- not more, not less.
        start2, end2 = map_span_to_original(pos, len(original), 1, 3)
        self.assertEqual(original[start2:end2], "b​c")

    def test_fullwidth_only_1to1_maps_back_exactly(self):
        original = _fullwidth("078-05-1120")
        norm, pos = normalize_for_detection(original)
        self.assertEqual(norm, "078-05-1120")
        self.assertEqual(len(pos), len(norm), "fullwidth mapping is 1-for-1, no length change")
        start, end = map_span_to_original(pos, len(original), 0, len(norm))
        self.assertEqual(original[start:end], original)

    def test_mixed_zero_width_and_fullwidth_maps_back_exactly(self):
        raw = "078-05-1120"
        original = "​".join(list(_fullwidth(raw)))
        norm, pos = normalize_for_detection(original)
        self.assertEqual(norm, raw)
        start, end = map_span_to_original(pos, len(original), 0, len(norm))
        self.assertEqual(original[start:end], original)

    def test_legit_fullwidth_cjk_prose_is_not_touched(self):
        """A document that legitimately contains fullwidth/CJK punctuation
        for a non-PII reason (ordinary Japanese prose) must not have its
        offsets corrupted -- real CJK punctuation (U+3001/U+3002/etc) lives
        OUTSIDE the Fullwidth-Forms block (U+FF01-FF5E) this fix touches,
        so it is identity-mapped exactly like plain ASCII."""
        text = "こんにちは、世界。"  # "こんにちは、世界。"
        norm, pos = normalize_for_detection(text)
        self.assertEqual(norm, text)
        self.assertIsNone(pos)

    def test_legit_fullwidth_latin_decorative_text_offsets_still_correct(self):
        """Fullwidth Latin letters used decoratively (not as obfuscated PII)
        DO fall inside the touched block and so ARE normalized for
        detection purposes -- but offset mapping back to the ORIGINAL
        (still-fullwidth) text must still be exactly correct, proving this
        is a detection-time transform, not data corruption."""
        text = "Ｈｅｌｌｏ Ｗｏｒｌｄ"  # "Hello World"
        norm, pos = normalize_for_detection(text)
        self.assertEqual(norm, "Hello World")
        start, end = map_span_to_original(pos, len(text), 0, 5)  # "Hello" in normalized coords
        self.assertEqual(text[start:end], "Ｈｅｌｌｏ")  # fullwidth "Hello" preserved verbatim

    def test_end_to_end_masked_output_preserves_surrounding_fullwidth_prose(self):
        """A realistic mixed document: legitimate fullwidth CJK prose
        surrounding an obfuscated real email -- the email must be found and
        masked, and the surrounding legitimate fullwidth text must survive
        completely unchanged in the final masked output (not just "detection
        improved" -- the rest of the document must be byte-identical)."""
        prose_before = "ようこそ。"  # "ようこそ。"
        prose_after = "ありがとう。"  # "ありがとう。"
        text = f"{prose_before} Contact {_zw_insert('john.doe@example.com')} {prose_after}"
        masked, spans = _SHARED_REDACTOR.redact(text)
        self.assertTrue(spans)
        self.assertIn(prose_before, masked)
        self.assertIn(prose_after, masked)
        self.assertNotIn("example.com", masked)


if __name__ == "__main__":
    unittest.main()
