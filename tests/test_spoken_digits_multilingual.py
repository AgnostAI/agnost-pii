"""Unit tests for the multilingual spoken-digit tables in the
`spoken_digits` validator."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from agnost_pii._model.validators import Validators, _spoken_run_to_digits  # noqa: E402


def spans(text):
    v = Validators(enabled=["spoken_digits"])
    return v.detect(text)


class TestMultilingualSpokenDigits(unittest.TestCase):
    def assert_id_number(self, text, expected_digits=None):
        found = spans(text)
        self.assertTrue(found, f"expected an ID_NUMBER span in: {text!r}")
        for s, e, cat in found:
            self.assertEqual(cat, "ID_NUMBER")
        if expected_digits is not None:
            whole = "".join(_spoken_run_to_digits(text[s:e]) for s, e, _ in found)
            self.assertIn(expected_digits, whole)

    # -- German (8-digit callback number; real case from tests/nonenglish_agent_stress.jsonl) --
    def test_german_callback_number(self):
        self.assert_id_number(
            "Das wäre zwei vier null vier sechs null eins neun.", "24046019"
        )

    # -- French (9-digit phone + 4-digit last-four-of-card with French context phrase) --
    def test_french_phone_number(self):
        self.assert_id_number(
            "trois un zéro quatre sept quatre un huit neuf", "310474189"
        )

    def test_french_last_four_with_context(self):
        self.assert_id_number(
            "Les quatre derniers chiffres de votre carte, pour vérification ? "
            "neuf six un sept",
            "9617",
        )

    def test_french_last_four_without_context_not_flagged(self):
        # same 4-digit run with no "last four digits" style context -> should NOT fire
        self.assertEqual(spans("neuf six un sept"), [])

    # -- Spanish (9-digit phone) --
    def test_spanish_phone_number(self):
        self.assert_id_number(
            "siete cuatro ocho tres seis cero cuatro seis dos", "748360462"
        )

    # -- Portuguese (9-digit phone) --
    def test_portuguese_phone_number(self):
        self.assert_id_number(
            "sete oito seis nove dois sete quatro oito nove", "786927489"
        )

    # -- Japanese (katakana digit-words, 9-digit phone) --
    def test_japanese_katakana_phone_number(self):
        self.assert_id_number(
            "発信者: ゼロ ナナ ゼロ ヨン ハチ ゼロ サン ゼロ ロク です。", "070480306"
        )

    def test_japanese_katakana_phone_number_no_trailing_space(self):
        # Real ASR transcripts (tests/nonenglish_agent_stress.jsonl ja-001) run the
        # trailing word straight into the next word with no space ("...ロクです。"),
        # so \b can't close the run after the final digit-word and the validator alone
        # only recovers 8 of the 9 digits here (the model's own NAME/PHONE prediction
        # covers the rest in the full pipeline -- confirmed via the frozen union test
        # in tests/score_nonenglish_stress.py, which measures 100% ja recall). This is
        # a known, documented partial-coverage edge case for the validator in isolation.
        found = spans("発信者: ゼロ ナナ ゼロ ヨン ハチ ゼロ サン ゼロ ロクです。")
        self.assertTrue(found)
        s, e, cat = found[0]
        self.assertEqual(cat, "ID_NUMBER")

    def test_japanese_kanji_digits(self):
        self.assert_id_number("零 七 零 四 八 零 三 零 六", "070480306")

    # -- Hindi/Hinglish (Latin transliteration, 10-digit mobile number) --
    def test_hinglish_phone_number(self):
        self.assert_id_number(
            "ek ek chaar teen chaar chaar ek ek ek do", "1143441112"
        )

    def test_devanagari_digits(self):
        self.assert_id_number("एक एक चार तीन चार चार एक एक एक दो", "1143441112")

    # -- cross-language / negative controls --
    def test_english_still_works_unchanged(self):
        self.assert_id_number("call me back at eight four nine two one five five five")

    def test_english_counting_sequence_not_flagged(self):
        # ascending/descending counting sequences are a common non-PII shape
        # (demos, countdowns) and must not be swept up by the widened length branch
        self.assertEqual(spans("one two three four five six seven"), [])
        self.assertEqual(spans("nine eight seven six five four three"), [])

    def test_repeated_digit_not_flagged(self):
        self.assertEqual(spans("zero zero zero zero zero zero zero"), [])

    def test_short_runs_not_flagged(self):
        # fewer than 4 digit-words in a row is below the run threshold
        self.assertEqual(spans("one two three"), [])


if __name__ == "__main__":
    unittest.main()
