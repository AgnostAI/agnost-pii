# Redaction policy

What Agnost PII redacts and what it leaves alone. Training data, evaluation
labels and the benchmark all follow this policy.

8 categories: `NAME, EMAIL, PHONE, ADDRESS, ID_NUMBER, SECRET, ONLINE_ID, DOB`.
Anything not covered by "Redact" below is out of scope (`IGNORE`): never mask it,
and it is never penalised if left unmasked.

## Redact

- Person names (full, first or last, including in emails' display names and git
  authors) → `NAME`
- Emails, including obfuscated forms (`john dot smith at gmail dot com`) → `EMAIL`
- Phone numbers, including spoken digits and extensions → `PHONE`
- Street addresses and postcodes → `ADDRESS`
- Government, tax, passport, licence and medical-record numbers → `ID_NUMBER`
- Bank and account numbers, IBANs, routing numbers, cards (full numbers or
  "last 4" next to an SSN) → `ID_NUMBER`
- Customer and employee IDs that identify a person → `ID_NUMBER`
- Secrets: passwords, API keys, bearer tokens, cookies, session IDs, JWTs,
  private keys, PINs, CVVs, and credentials inside connection strings → `SECRET`
- Usernames and handles used as a person (`@ulno`, `author = "carlkidcrypto"`,
  `user: jdoe`, commit authors) → `ONLINE_ID`
- IP and MAC addresses → `ONLINE_ID`
- URLs to a personal profile or page (`linkedin.com/in/jdoe`, a personal
  homepage) → `ONLINE_ID`
- Dates of birth and dates tied to a specific person's private event → `DOB`

## Never redact

- Organisation names; cities, states or countries on their own
- Generic dates, times and timestamps; ages; genders; job titles
- Trace, span, request, run and idempotency IDs; UUIDs and hashes with no
  personal meaning; git SHAs
- Model names, tool and function names, hostnames of services, file paths,
  versions
- Prices, token counts, latencies, HTTP status codes, order or SKU references
- Owner names inside repository paths, URLs, package names and container
  image names (`github.com/acme/app`, `/home/runner/work/app/app`,
  `docker pull acme/app`, `@acme/pkg`): a personal account and an
  organisation look the same there
- Product, order, item, gift-card and payment-method IDs; CI run, job and
  comment IDs; random seeds
- Code identifiers and environment variable names, even when they contain
  words like `token` or `password` (`ACTIONS_RUNTIME_TOKEN`, `auth:sanctum`)

## Edge cases

- Every occurrence of a value is redacted, not just the first.
- Opaque IDs (order numbers, internal references) are left alone unless they
  identify a person: SSN-style numbers, account numbers, medical record
  numbers.
- A bare "last 4 digits" of a card is redacted only when it appears next to
  other identifying details.
- Dates are redacted only when they are a birth date or tied to a person's
  private event (surgery, anniversary). Log timestamps, meeting dates and
  order dates are left alone.
- Model names, tool names, hostnames, file paths, versions, prices, SKUs,
  trace/span/request IDs, UUIDs and git SHAs are left alone even when they
  sit next to real PII in the same JSON object.
