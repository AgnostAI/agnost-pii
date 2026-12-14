"""Tests for `cross_span_context=True`: a value split across two spans of one
trace. The trailing half should be caught; the leading half is out of scope
for this mode (see the buffered processor)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agnost_pii import Redactor
from agnost_pii.otel.cross_span_context import CrossSpanContextBuffer, redact_with_cross_span_context

CASES = [
    # (name, span1, span2, substring_in_span2_that_should_get_caught)
    ("spoken_phone_en", "My phone number is five five five, one two three", "four, five six seven eight", "five six seven eight"),
    ("spoken_phone_split_mid_group", "Call me at five five five one", "two three four five six seven", "two three four five six seven"),
    ("email_split_dictation", "My email is j dot smith at", "example dot com, that's the one", "example dot com"),
    ("card_number_split", "The card number starts with 4111 1111", "1111 1111, expiring next year", "1111 1111"),
    ("ssn_split", "My social is 123-45", "-6789, for the loan application", "6789"),
    ("name_split_awkward", "This is regarding Jonathan", "Winterbourne's account renewal", "Winterbourne"),
    ("address_split", "I live at 42 Rue de la", "Paix, 75002 Paris", "Paix, 75002 Paris"),
]


def main():
    r = Redactor()
    buf = CrossSpanContextBuffer()
    n_baseline_catches_span2 = 0
    n_crosscontext_catches_span2 = 0
    for name, span1, span2, _frag in CASES:
        base1, bspans1 = r.redact(span1)
        base2, bspans2 = r.redact(span2)
        cc1 = redact_with_cross_span_context(r, f"trace-{name}", span1, CrossSpanContextBuffer())
        buf2 = CrossSpanContextBuffer()
        _ = redact_with_cross_span_context(r, f"trace-{name}-2", span1, buf2)
        cc2 = redact_with_cross_span_context(r, f"trace-{name}-2", span2, buf2)

        baseline_hit = bool(bspans2)
        cc_hit = cc2 != span2
        n_baseline_catches_span2 += baseline_hit
        n_crosscontext_catches_span2 += cc_hit
        print(f"{name:28s} baseline_span2_masked={baseline_hit!s:5s} cross_span_context_span2_masked={cc_hit!s:5s}  "
              f"span2_before={span2!r} span2_after={cc2!r}")

    print(f"\nTotals: baseline caught {n_baseline_catches_span2}/{len(CASES)} split values' back half; "
          f"cross-span-context caught {n_crosscontext_catches_span2}/{len(CASES)}.")

    # Regression check: an ordinary, non-split, complete PII value in one span
    # should be masked IDENTICALLY with or without cross_span_context enabled
    # when there is no prior context for that trace (pure-addition guarantee).
    print("\nRegression check (no prior context => must be identical to baseline):")
    regressions = 0
    for text in ["Call me at 555-123-4567.", "My email is anna.lee@example.com", "No PII here at all, just text."]:
        base, _ = r.redact(text)
        cc = redact_with_cross_span_context(r, "fresh-trace-" + text[:8], text, CrossSpanContextBuffer())
        ok = base == cc
        regressions += not ok
        print(f"  {'OK' if ok else 'MISMATCH'}: {text!r} -> base={base!r} cc={cc!r}")
    print(f"\nRegressions found: {regressions}/3 (must be 0)")


if __name__ == "__main__":
    main()
