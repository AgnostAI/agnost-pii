"""Agnost PII: redact PII from text, JSON values and agent traces.

`Redactor` runs a 32M-parameter token-classification model (BIOES tagging,
constrained Viterbi decoding, sliding-window inference, per-category
thresholds) and unions its spans with deterministic validators (Luhn, IBAN
mod-97, JWT shape, API-key prefixes, spoken digits, ...).

Default inference is PyTorch fp32 on CPU. Weights download from Hugging Face
(AgnostAI/agnost-pii) on first use. ONNX alternatives need `agnost-pii[onnx]`:
`use_int8_onnx_mixed=True` is smaller (51 MB) with a small quality cost;
`use_int8_onnx=True` (naive int8) loses real recall and is not recommended.

    from agnost_pii import Redactor
    r = Redactor()
    r.redact("Email john@example.com or call 555-0100.")[0]
    # 'Email [EMAIL_1] or call [PHONE_1].'
"""
import fnmatch
import hashlib
import json
import logging
import os
import re
import threading
import unicodedata
from pathlib import Path
from . import _safe_json

from ._model.validators import secret_pair
from .audit import AuditLogger
from .fields import KEEP, field_rule, should_scan_number

HF_MODEL_REPO = "AgnostAI/agnost-pii"
# Model weights this package version was tested against.
HF_MODEL_REVISION = "10d1632ddc962972b33c329b57c1445506ff4c47"
VALIDATORS_KEEP = Path(__file__).resolve().parent / "_model" / "validators_keep.json"
# SHA-256 of every file at HF_MODEL_REVISION. Downloaded files are verified
# against these before use (set AGNOST_PII_SKIP_VERIFY=1 for a custom model).
HF_MODEL_SHA256 = {
    "config.json": "ce60c4245486d82d26d876bde5303659f9a763c2e08f5e70d9b4434df986bdab",
    "model.safetensors": "908b3ce3a16f79e4497cd446a34cc25ada1b3353a59b961cf46bfb368c5fa993",
    "tokenizer.json": "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
    "tokenizer_config.json": "fb54f027372062b2ca52282efb04d178a8b57167a00cd8f4e816515823a2c016",
    "thresholds.json": "3f582461ff22520c338e5f2ae0636ecf01c86ecbb6bfeff9b7bc216482e3a22e",
    "onnx/model.onnx": "78a7e5081d03e04792c05f27eebead0db1180ac980e04a4dd9dafed4e1704d94",
    "onnx/model.onnx.data": "fe8d272c1e3dbf153fdc784c872a7918cd59596c58c74ad751016f58876397a2",
    "onnx/model_int8.onnx": "15f6e102df47965c351241426ef3e1b988cd4ac655fd6ec45583b0103153d652",
    "onnx/model_int8_mixed.onnx": "79cf2b6096625c434f98b5abdfdcc76b3cdeb179216dfb14bdc03547ad13ca48",
}


_NAME_WORD = re.compile(r"[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?")
_NOT_NAME_WORDS = frozenset("""
a an and or the at in on of for to from with by via per as is are was be
i hi hello hey dear thanks thank regards cheers best sincerely
call contact email send reach ping message text phone mobile tel fax user customer client
patient ticket order invoice account team support sales admin manager owner
mr mrs ms miss dr prof sir madam inc llc ltd corp co company group
monday tuesday wednesday thursday friday saturday sunday
january february march april may june july august september october november december
""".split())


_PROPAGATE_MIN_LEN = 4
# Handles, secrets and single-word names repeat structurally (paths, code),
# so only these categories are propagated; names only when multi-word.
_PROPAGATE_CATS = {"NAME", "EMAIL", "PHONE", "ADDRESS", "DOB", "ID_NUMBER"}


def _propagate(text, spans):
    """Redact every other exact occurrence of a value already detected in the
    same text. Long, repetitive inputs (retries, repeated log lines, replayed
    chat history) otherwise lose detections on later copies. Matches are
    case-sensitive and must not touch a letter or digit on either side."""
    if not spans:
        return spans
    occupied = [(sp[0], sp[1]) for sp in spans]
    added = []
    seen = set()
    for sp in sorted(spans, key=lambda x: -(x[1] - x[0])):
        value = text[sp[0]:sp[1]]
        if sp[2] not in _PROPAGATE_CATS or len(value) < _PROPAGATE_MIN_LEN or value in seen:
            continue
        if sp[2] == "NAME" and " " not in value.strip():
            continue
        seen.add(value)
        for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?![A-Za-z0-9])", text):
            a, b = m.span()
            if any(a < e and s < b for s, e in occupied):
                continue
            occupied.append((a, b))
            added.append((a, b) + tuple(sp[2:]))
    if not added:
        return spans
    return sorted(list(spans) + added, key=lambda x: (x[0], x[1]))


def _complete_names(text, spans):
    """Join NAME spans separated only by spaces, and extend a NAME span by one
    adjacent capitalized word on each side (e.g. a detected first name
    followed by a surname the model missed)."""
    spans = sorted(spans, key=lambda x: (x[0], x[1]))
    joined = []
    for span in spans:
        if (joined and span[2] == "NAME" and joined[-1][2] == "NAME"
                and span[0] >= joined[-1][1] and text[joined[-1][1]:span[0]].strip() == ""):
            prev = joined.pop()
            joined.append((prev[0], span[1]) + tuple(prev[2:]))
        else:
            joined.append(span)

    def taken(a, b, idx):
        return any(i != idx and sp[0] < b and a < sp[1] for i, sp in enumerate(joined))

    out = []
    for idx, span in enumerate(joined):
        s, e = span[0], span[1]
        if span[2] == "NAME":
            m = _NAME_WORD.match(text, e + 1) if e < len(text) and text[e] == " " else None
            if (m and m.group().lower() not in _NOT_NAME_WORDS
                    and (m.end() == len(text) or not text[m.end()].isalnum())
                    and not taken(e, m.end(), idx)):
                e = m.end()
            if s >= 2 and text[s - 1] == " ":
                k = s - 1
                while k > 0 and (text[k - 1].isalpha() or text[k - 1] in "-'"):
                    k -= 1
                word = text[k:s - 1]
                if (_NAME_WORD.fullmatch(word) and word.lower() not in _NOT_NAME_WORDS
                        and (k == 0 or not text[k - 1].isalnum()) and not taken(k, s, idx)):
                    s = k
        out.append((s, e) + tuple(span[2:]))
    return out


def _drop_allowed(allow_terms, text, spans):
    if not allow_terms:
        return spans
    return [sp for sp in spans if text[sp[0]:sp[1]].strip().lower() not in allow_terms]


def _whole_value_span(text, cat):
    s, e = 0, len(text)
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return [(s, e, cat, 1.0, "field")] if s < e else []


def _field_spans(text, field, parent=None):
    """Apply `agnost_pii.fields.field_rule`: None (no rule, use the model),
    [] (keep the value), or one span covering the whole value."""
    if not field:
        return None
    rule = field_rule(field, text, parent)
    if rule is None:
        return None
    if rule == KEEP:
        return []
    return _whole_value_span(text, rule)


def _trim_spans(text, spans):
    """Shrink each span so it never starts or ends on whitespace; drop spans
    that are whitespace-only. Spans are tuples whose first two items are
    (start, end); any trailing items are carried through unchanged."""
    out = []
    for span in spans:
        s, e = span[0], span[1]
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s < e:
            out.append((s, e) + tuple(span[2:]))
    return out


_TORCH_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "thresholds.json"]


_VERIFIED = {}
_VERIFY_LOCK = threading.Lock()


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_files(local_dir, rel_paths, missing_ok=False):
    """Check files against HF_MODEL_SHA256 (once per file per process)."""
    for rel in rel_paths:
        expected = HF_MODEL_SHA256.get(rel)
        path = Path(local_dir) / rel
        if expected is None or (missing_ok and not path.exists()):
            continue
        st = path.stat()
        cache_key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
        with _VERIFY_LOCK:
            if _VERIFIED.get(cache_key) == expected:
                continue
        actual = _sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"Model file {rel!r} in {local_dir} failed checksum verification "
                f"(expected sha256 {expected}, got {actual}). Delete it and download again. "
                "For a custom model, set AGNOST_PII_SKIP_VERIFY=1.")
        with _VERIFY_LOCK:
            _VERIFIED[cache_key] = expected


def _model_files(onnx_file=None):
    if not onnx_file:
        return list(_TORCH_FILES)
    files = ["tokenizer.json", "tokenizer_config.json", "thresholds.json", f"onnx/{onnx_file}"]
    if onnx_file == "model.onnx":
        files.append("onnx/model.onnx.data")
    return files


def download_model(local_dir=None, onnx_file=None):
    """Download the pinned model files (verified against HF_MODEL_SHA256).
    With `local_dir`, files are written there in the Hugging Face layout, so
    the directory works offline as `model_dir` / $AGNOST_PII_MODEL_DIR.
    Mirrors: huggingface_hub honours the HF_ENDPOINT environment variable."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import are_progress_bars_disabled, disable_progress_bars, enable_progress_bars
    files = _model_files(onnx_file)
    was_disabled = are_progress_bars_disabled()
    disable_progress_bars()
    try:
        kwargs = {"local_dir": str(local_dir)} if local_dir else {}
        path = snapshot_download(HF_MODEL_REPO, revision=HF_MODEL_REVISION, allow_patterns=files, **kwargs)
    finally:
        if not was_disabled:
            enable_progress_bars()
    if os.environ.get("AGNOST_PII_SKIP_VERIFY") != "1":
        _verify_files(path, files)
    return str(path)


def _resolve_model_dir(model_dir, onnx_file=None):
    """Local directory holding the model files. Order: explicit `model_dir`
    (a local path, or another Hugging Face repo id), $AGNOST_PII_MODEL_DIR,
    else this package's pinned revision of AgnostAI/agnost-pii, downloaded
    once, cached by huggingface_hub and checksum-verified."""
    src = model_dir or os.environ.get("AGNOST_PII_MODEL_DIR")
    files = _model_files(onnx_file)
    if src and Path(src).exists():
        if os.environ.get("AGNOST_PII_SKIP_VERIFY") != "1":
            _verify_files(src, files, missing_ok=True)
        return str(src)
    if not src:
        return download_model(onnx_file=onnx_file)
    patterns = files
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import are_progress_bars_disabled, disable_progress_bars, enable_progress_bars
    was_disabled = are_progress_bars_disabled()
    disable_progress_bars()
    try:
        return snapshot_download(str(src), allow_patterns=patterns)
    finally:
        if not was_disabled:
            enable_progress_bars()


def _load_error(src, err):
    return RuntimeError(
        f"Could not load the Agnost PII model from {src!r}: {err}\n"
        "On first use the model downloads from Hugging Face. For offline use, "
        "download https://huggingface.co/AgnostAI/agnost-pii once and pass "
        "model_dir=... or set AGNOST_PII_MODEL_DIR.")


logger = logging.getLogger(__name__)

# Structural recursion depth cap for `redact_value`. Deeper subtrees are
# redacted as one flat text blob instead (fail closed: still redacted, never
# raw, never a RecursionError).
_MAX_TREE_DEPTH = 60

# Pre-detection normalization. Detection runs on a normalized copy of the
# text; spans are always mapped back to original-text offsets. Only 1:1 (or
# 1:0) character mappings are used, so offsets stay exact:
#   1. drop Unicode "Cf" format characters (zero-width space/joiner, BOM,
#      bidi marks, ...), which can be used to split PII and evade detection;
#   2. map fullwidth ASCII forms (U+FF01-U+FF5E) and U+3000 to ASCII.
# `_SUSPECT_RX` gates the per-character path, so ordinary text costs one
# regex search.
_SUSPECT_RX = re.compile(
    "[​‌‍﻿⁠᠎‎‏"
    "‪-‮⁦-⁩­！-～　]"
)
_FULLWIDTH_LO = 0xFF01
_FULLWIDTH_HI = 0xFF5E
_FULLWIDTH_OFFSET = 0xFEE0
_FULLWIDTH_SPACE = "　"


def _normalize_char(c):
    """Return the detector-visible normalized form of one character, or
    None if it should be dropped entirely (zero-width/invisible-formatting
    characters). Never returns more than one character, so every KEPT
    output character corresponds to exactly one input character -- the
    property `map_span_to_original` below relies on."""
    if unicodedata.category(c) == "Cf":
        return None
    if c == _FULLWIDTH_SPACE:
        return " "
    cp = ord(c)
    if _FULLWIDTH_LO <= cp <= _FULLWIDTH_HI:
        return chr(cp - _FULLWIDTH_OFFSET)
    return c


def normalize_for_detection(text):
    """Returns (normalized_text, orig_positions). `orig_positions[i]` is the
    index into the ORIGINAL `text` that `normalized_text[i]` was derived
    from (characters dropped during normalization simply have no entry, so
    `len(orig_positions) == len(normalized_text)` always holds). Fast path:
    if `_SUSPECT_RX` finds nothing, returns `(text, None)` without doing any
    per-character work at all -- `None` is a sentinel meaning "identity,
    normalized coordinates == original coordinates", handled by
    `map_span_to_original` below."""
    if not _SUSPECT_RX.search(text):
        return text, None
    out_chars, orig_positions = [], []
    for i, c in enumerate(text):
        nc = _normalize_char(c)
        if nc is None:
            continue
        out_chars.append(nc)
        orig_positions.append(i)
    return "".join(out_chars), orig_positions


def map_span_to_original(orig_positions, orig_len, start, end):
    """Maps a (start, end) span in NORMALIZED-text coordinates back to the
    equivalent (start, end) span in ORIGINAL-text coordinates.
    `orig_positions=None` (the `normalize_for_detection` fast-path sentinel)
    means the two coordinate spaces are identical -- returned unchanged.
    Otherwise: `orig_start` is the original index of the span's first
    normalized character; `orig_end` extends one PAST the original index of
    the span's LAST normalized character -- which deliberately pulls in any
    dropped (zero-width) characters that fall BETWEEN those two real
    characters (they were part of the obfuscated original span and should
    be masked along with it), while correctly excluding any dropped
    characters before/after the matched range."""
    if orig_positions is None:
        return start, end
    if start >= end:
        return start, end
    orig_start = orig_positions[start] if start < len(orig_positions) else orig_len
    last_idx = min(end, len(orig_positions)) - 1
    orig_end = orig_positions[last_idx] + 1 if last_idx >= 0 else orig_start
    return orig_start, orig_end


PLACEHOLDER_CAT = {
    "NAME": "NAME", "EMAIL": "EMAIL", "PHONE": "PHONE", "ADDRESS": "ADDRESS",
    "ID_NUMBER": "ID", "SECRET": "SECRET", "ONLINE_ID": "ONLINE_ID", "DOB": "DOB",
}


class Redactor:
    # Disabled by default; __init__ replaces it. Kept at class level so
    # instances built without __init__ (test doubles) still have it.
    audit = AuditLogger()
    _keep_fields = ()
    _redact_fields = ()
    _allow_terms = frozenset()
    _deny_terms = ()

    def __init__(self, model_dir=None, device="cpu", use_int8_onnx=False, use_int8_onnx_mixed=False,
                 audit_log_path=None, audit_callback=None,
                 keep_fields=None, redact_fields=None, allow_terms=None, deny_terms=None):
        """model_dir: local checkpoint directory. Default: $AGNOST_PII_MODEL_DIR,
        else the pinned model from Hugging Face (AgnostAI/agnost-pii),
        checksum-verified.

        keep_fields: field names or globs (case-insensitive, e.g.
        "agnost.session_id", "gen_ai.*") whose values are kept, unless a
        deterministic validator (card, email, key, ...) fires on the value.
        redact_fields: {field name or glob: category}; the whole value is
        redacted. Both take precedence over the built-in field rules.
        allow_terms: strings never redacted (case-insensitive exact match).
        deny_terms: {term: category}; every case-insensitive whole-word
        occurrence is redacted.

        audit_log_path / audit_callback: opt-in audit trail (see
        `agnost_pii.audit.AuditLogger`). Off by default; when off, the only
        cost is one boolean check per call.

        device: "cpu" (default) or "cuda".

        use_int8_onnx_mixed=True: mixed-precision int8 ONNX (51 MB). Similar
        CPU speed, small quality cost. Requires `agnost-pii[onnx]`.

        use_int8_onnx=True: naive full int8 ONNX. Loses substantial recall on
        some categories (ADDRESS, ONLINE_ID, SECRET, DOB); not recommended."""
        from ._model.validators import Validators

        keep = json.loads(VALIDATORS_KEEP.read_text())["keep"] if VALIDATORS_KEEP.exists() else Validators.ALL
        self.validators = Validators(enabled=keep)
        self.use_int8_onnx = use_int8_onnx or use_int8_onnx_mixed
        self.audit = AuditLogger(path=audit_log_path, callback=audit_callback)
        self._configure(keep_fields, redact_fields, allow_terms, deny_terms)

        if use_int8_onnx_mixed:
            self._init_onnx(model_dir, filename="model_int8_mixed.onnx")
        elif use_int8_onnx:
            self._init_onnx(model_dir, filename="model_int8.onnx")
        else:
            from ._model.infer import Predictor
            try:
                local = _resolve_model_dir(model_dir)
                self.pred = Predictor(local, device=device)
                self.pred.set_thresholds(json.loads((Path(local) / "thresholds.json").read_text()))
            except OSError as e:
                raise _load_error(model_dir or HF_MODEL_REPO, e) from e

    def _init_onnx(self, model_dir, filename):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ImportError('ONNX inference needs onnxruntime: pip install "agnost-pii[onnx]"') from e
        from transformers import AutoTokenizer

        try:
            local = Path(_resolve_model_dir(model_dir, onnx_file=filename))
            self._ort_sess = ort.InferenceSession(str(local / "onnx" / filename), providers=["CPUExecutionProvider"])
            self._tok = AutoTokenizer.from_pretrained(str(local))
            self._thresholds = json.loads((local / "thresholds.json").read_text())
        except OSError as e:
            raise _load_error(model_dir or HF_MODEL_REPO, e) from e

    def _model_spans(self, text, return_scores=False):
        """(start, end, cat) tuples, or (start, end, cat, confidence) with
        return_scores=True (mean per-token softmax probability)."""
        if not text.strip():
            return []
        if self.use_int8_onnx:
            return self._onnx_predict(text, return_scores=return_scores)
        return self.pred.predict_one(text, return_scores=return_scores)

    def _onnx_predict(self, text, return_scores=False):
        import numpy as np
        from ._model.infer import viterbi, windows, LABEL2ID, ID2LABEL, NUM_LABELS

        enc = self._tok(text, return_offsets_mapping=True, add_special_tokens=True, truncation=False)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        n = len(ids)
        probs_max = np.full((n, NUM_LABELS), -1.0, dtype=np.float32)
        covered = np.zeros(n, dtype=bool)
        for ws, we in windows(n, 1024, 128):
            feed = {"input_ids": np.array([ids[ws:we]], dtype=np.int64),
                    "attention_mask": np.ones((1, we - ws), dtype=np.int64)}
            logits = self._ort_sess.run(None, feed)[0][0]
            ex = np.exp(logits - logits.max(-1, keepdims=True))
            probs = ex / ex.sum(-1, keepdims=True)
            probs_max[ws:we] = np.maximum(probs_max[ws:we], probs)
            covered[ws:we] = True
        if not covered.all():
            probs_max[~covered, :] = 0.0
            probs_max[~covered, LABEL2ID["O"]] = 1.0
        log_probs = np.log(np.clip(probs_max, 1e-9, 1.0))
        path = viterbi(log_probs)
        spans, cur = [], None
        for i, lab_id in enumerate(path):
            lab = ID2LABEL[lab_id]
            cs, ce = offsets[i]
            if cs == ce or lab == "O":
                if cur:
                    spans.append(cur)
                cur = None
                continue
            cat, p = lab[2:], probs_max[i, lab_id]
            if lab.startswith("S-"):
                if cur:
                    spans.append(cur)
                spans.append([cs, ce, cat, [p]]); cur = None
            elif lab.startswith("B-"):
                if cur:
                    spans.append(cur)
                cur = [cs, ce, cat, [p]]
            elif lab.startswith("I-"):
                if cur and cur[2] == cat:
                    cur[1] = ce; cur[3].append(p)
                else:
                    cur = [cs, ce, cat, [p]]
            elif lab.startswith("E-"):
                if cur and cur[2] == cat:
                    cur[1] = ce; cur[3].append(p); spans.append(cur)
                else:
                    spans.append([cs, ce, cat, [p]])
                cur = None
        if cur:
            spans.append(cur)
        out = []
        for s, e, c, pl in spans:
            conf = sum(pl) / len(pl)
            if conf >= self._thresholds.get(c, 0.5):
                out.append((s, e, c, float(conf)) if return_scores else (s, e, c))
        return out

    def _configure(self, keep_fields=None, redact_fields=None, allow_terms=None, deny_terms=None):
        self._keep_fields = tuple(str(f).lower() for f in (keep_fields or ()))
        self._redact_fields = tuple((str(f).lower(), c) for f, c in (redact_fields or {}).items())
        self._allow_terms = frozenset(str(t).strip().lower() for t in (allow_terms or ()))
        deny = []
        for term, cat in (deny_terms or {}).items():
            term = str(term)
            if not term:
                continue
            pre = r"\b" if (term[0].isalnum() or term[0] == "_") else ""
            post = r"\b" if (term[-1].isalnum() or term[-1] == "_") else ""
            deny.append((re.compile(pre + re.escape(term) + post, re.IGNORECASE), cat))
        self._deny_terms = tuple(deny)

    def _field_spans(self, text, field, parent=None):
        """Customer field overrides, then the built-in field rules. Returns
        None (run detection), [] (keep the value) or one whole-value span."""
        if field and (self._redact_fields or self._keep_fields):
            names = [str(field).lower()]
            if parent:
                names.append(f"{parent}.{field}".lower())
            for pattern, cat in self._redact_fields:
                if any(fnmatch.fnmatchcase(n, pattern) for n in names):
                    return _whole_value_span(text, cat)
            if any(fnmatch.fnmatchcase(n, pattern) for pattern in self._keep_fields for n in names):
                from .fields import _hard_pii
                return None if _hard_pii(text) else []
        return _field_spans(text, field, parent)

    def _ruled_with_terms(self, text, ruled):
        """Field-ruled spans plus deny-term hits (longer span wins), then the
        allow-list filter."""
        deny = Redactor._deny_spans(self, text)
        if deny:
            extra = [(s, e, c, 1.0, "deny_term") for s, e, c in _trim_spans(text, deny)]
            candidates = sorted(list(ruled) + extra, key=lambda x: (x[0], -(x[1] - x[0])))
            ruled, last_end = [], -1
            for sp in candidates:
                if sp[0] < last_end:
                    continue
                ruled.append(sp)
                last_end = sp[1]
        return _drop_allowed(getattr(self, "_allow_terms", None), text, ruled)

    def _deny_spans(self, text):
        deny = getattr(self, "_deny_terms", ())
        return [(m.start(), m.end(), cat) for rx, cat in deny for m in rx.finditer(text)]

    def _merge(self, text, model_spans, validator_spans):
        """Union model + validator spans, resolving overlaps (longer span wins)."""
        model_spans, validator_spans = _trim_spans(text, model_spans), _trim_spans(text, validator_spans)
        all_spans = sorted(set(model_spans) | set(validator_spans), key=lambda s: (s[0], -(s[1] - s[0])))
        merged = []
        last_end = -1
        for s, e, c in all_spans:
            if s < last_end:
                continue
            merged.append((s, e, c))
            last_end = e
        return _drop_allowed(getattr(self, "_allow_terms", None), text,
                             _propagate(text, _trim_spans(text, _complete_names(text, _trim_spans(text, merged)))))

    def _merge_scored(self, text, model_spans, validator_spans):
        """Like `_merge`, but over (start, end, cat, confidence) tuples, also
        recording which side (model and/or validator) produced each span.
        Validator matches are deterministic, so they carry confidence 1.0 by
        convention. Returns (start, end, cat, confidence, source) tuples; the
        kept spans are exactly those `_merge` would keep."""
        model_spans, validator_spans = _trim_spans(text, model_spans), _trim_spans(text, validator_spans)
        best_conf, sources = {}, {}
        for spans, tag in ((model_spans, "model"), (validator_spans, "validator")):
            for s, e, c, conf in spans:
                key = (s, e, c)
                if key not in best_conf or conf > best_conf[key]:
                    best_conf[key] = conf
                sources.setdefault(key, set()).add(tag)
        all_keys = sorted(best_conf, key=lambda k: (k[0], -(k[1] - k[0])))
        merged, last_end = [], -1
        for key in all_keys:
            s, e, c = key
            if s < last_end:
                continue
            merged.append((s, e, c, best_conf[key], "+".join(sorted(sources[key]))))
            last_end = e
        return _drop_allowed(getattr(self, "_allow_terms", None), text,
                             _propagate(text, _trim_spans(text, _complete_names(text, _trim_spans(text, merged)))))

    def _detect_on_original(self, text, return_scores=False):
        """Single entry point for detection. Runs the model and validators on
        a normalized copy of `text` (see `normalize_for_detection`) and maps
        every span back to original-text offsets. Returns (model_spans,
        validator_spans); model spans carry confidence when
        `return_scores=True`, validator spans are always 3-tuples."""
        norm_text, orig_positions = normalize_for_detection(text)
        # Call without the kwarg when not scoring, so test doubles with a
        # simpler `_model_spans(self, text)` signature keep working.
        if return_scores:
            model_spans = self._model_spans(norm_text, return_scores=True)
        else:
            model_spans = self._model_spans(norm_text)
        validator_spans = self.validators.detect(norm_text)
        if orig_positions is None:
            return model_spans, list(validator_spans) + Redactor._deny_spans(self, text)
        orig_len = len(text)

        def _remap_scored(spans):
            out = []
            for s, e, c, conf in spans:
                os_, oe_ = map_span_to_original(orig_positions, orig_len, s, e)
                out.append((os_, oe_, c, conf))
            return out

        def _remap_plain(spans):
            out = []
            for s, e, c in spans:
                os_, oe_ = map_span_to_original(orig_positions, orig_len, s, e)
                out.append((os_, oe_, c))
            return out

        model_spans = _remap_scored(model_spans) if return_scores else _remap_plain(model_spans)
        validator_spans = _remap_plain(validator_spans) + Redactor._deny_spans(self, text)
        return model_spans, validator_spans

    def _detect_scored(self, text, field=None, parent=None):
        """Detect, merge and resolve overlaps; returns (start, end, cat,
        confidence, source) tuples. Shared by every redaction path so audit
        records always carry real confidence and source. `field`/`parent`
        are the value's JSON key / attribute name, if known (see
        `agnost_pii.fields`)."""
        ruled = self._field_spans(text, field, parent)
        if ruled is not None:
            return self._ruled_with_terms(text, ruled)
        model_spans, validator_spans_plain = self._detect_on_original(text, return_scores=True)
        validator_spans = [(s, e, c, 1.0) for s, e, c in validator_spans_plain]
        merged = self._merge_scored(text, model_spans, validator_spans)
        if self._deny_terms:
            deny = set(self._deny_spans(text))
            merged = [(s, e, c, conf, "deny_term" if (s, e, c) in deny and "model" not in src else src)
                      for s, e, c, conf, src in merged]
        return merged

    def redact(self, text, placeholder_fmt="[{cat}_{n}]", return_scores=False, doc_id=None, field=None,
               parent=None):
        """Returns (masked_text, spans).

        spans: (start, end, cat) tuples in original-text offsets, or
        (start, end, cat, confidence) with return_scores=True. Confidence is
        the model's mean per-token probability, or 1.0 for validator matches;
        use it to apply your own stricter threshold.

        doc_id: optional identifier attached to audit records (ignored when
        audit logging is off).

        field: optional field name the text came from (a JSON key or span
        attribute name), and `parent` the enclosing key. System IDs and metrics
        (`tool_call_id`, `tokens.input`) are then kept, and person fields
        (`user_id`, `email`) fully redacted.

        Placeholders are numbered per category in order of first appearance,
        and the same value always gets the same number within one call."""
        spans5 = self._detect_scored(text, field=field, parent=parent)
        spans3 = [(s, e, c) for s, e, c, _conf, _src in spans5]
        masked_text = self._apply_spans(text, spans3, placeholder_fmt, {}, {})
        if self.audit.enabled:
            self.audit.log_spans(spans5, len(text), doc_id=doc_id)
        if return_scores:
            return masked_text, [(s, e, c, conf) for s, e, c, conf, _src in spans5]
        return masked_text, spans3

    def _apply_spans(self, text, spans, placeholder_fmt, counters, seen):
        """Substitute placeholders. `counters`/`seen` are shared across a
        whole `redact_value()` tree so repeated values keep one number."""
        out, last = [], 0
        for s, e, cat in spans:
            key = text[s:e]
            disp_cat = PLACEHOLDER_CAT.get(cat, cat)
            if (disp_cat, key) not in seen:
                counters[disp_cat] = counters.get(disp_cat, 0) + 1
                seen[(disp_cat, key)] = counters[disp_cat]
            n = seen[(disp_cat, key)]
            out.append(text[last:s])
            out.append(placeholder_fmt.format(cat=disp_cat, n=n))
            last = e
        out.append(text[last:])
        return "".join(out)

    def redact_value(self, value, placeholder_fmt="[{cat}_{n}]", doc_id=None):
        """JSON-structure-aware redaction for a dict, list or string, such as
        an OpenAI/Anthropic/MCP message, a `messages` list, or a
        `tool_calls[].function.arguments` value.

        Walks dicts and lists. Strings that parse as a JSON object or array
        (e.g. tool-call `arguments`) are decoded, redacted recursively and
        re-encoded, so they stay valid JSON. Other strings are redacted
        directly; numbers, booleans and None pass through.

        Returns a value of the same shape. Placeholder numbering is shared
        across the whole value. doc_id: optional identifier for audit records.
        """
        counters, seen = {}, {}
        try:
            return self._redact_value_rec(value, placeholder_fmt, counters, seen, depth=0, doc_id=doc_id)
        except RecursionError:
            # Second line of defense behind _MAX_TREE_DEPTH: never let a
            # RecursionError escape (a caller such as the OTel processor
            # must never fall back to exporting raw content).
            logger.exception(
                "redact_value: RecursionError despite the depth cap -- "
                "falling back to whole-value opaque-blob redaction (fail "
                "CLOSED, not raising)."
            )
            counters, seen = {}, {}
            return self._redact_opaque_blob(value, placeholder_fmt, counters, seen, doc_id=doc_id)

    def _redact_opaque_blob(self, value, placeholder_fmt, counters, seen, doc_id=None):
        """Fail-closed fallback: serialize the value to text and redact it as
        one flat string. Used for subtrees too deep to walk structurally."""
        try:
            text = value if isinstance(value, str) else _safe_json.dumps(value)
        except (TypeError, ValueError):
            text = str(value)
        if self.audit.enabled:
            spans5 = self._detect_scored(text)
            spans = [(s, e, c) for s, e, c, _conf, _src in spans5]
            self.audit.log_spans(spans5, len(text), doc_id=doc_id)
        else:
            model_spans, validator_spans = self._detect_on_original(text)
            spans = self._merge(text, model_spans, validator_spans)
        return self._apply_spans(text, spans, placeholder_fmt, counters, seen)

    def _redact_value_rec(self, value, placeholder_fmt, counters, seen, depth=0, doc_id=None, key=None, parent=None,
                          secret=False):
        if isinstance(value, (dict, list, tuple)) and depth > _MAX_TREE_DEPTH:
            return self._redact_opaque_blob(value, placeholder_fmt, counters, seen, doc_id=doc_id)
        if isinstance(value, str):
            decoded = None
            stripped = value.strip()
            if stripped[:1] in ("{", "["):
                try:
                    decoded = json.loads(value)
                except (ValueError, TypeError, RecursionError):
                    decoded = None
            if isinstance(decoded, (dict, list)):
                redacted_obj = self._redact_value_rec(decoded, placeholder_fmt, counters, seen, depth + 1, doc_id=doc_id, key=key, parent=parent)
                return _safe_json.dumps(redacted_obj)
            # `secret`: the value of a cookie or credential `{"name", "value"}` entry.
            ruled = _whole_value_span(value, "SECRET") if secret else self._field_spans(value, key, parent)
            if ruled is not None:
                ruled = self._ruled_with_terms(value, ruled)
            if self.audit.enabled or ruled is not None:
                spans5 = ruled if ruled is not None else self._detect_scored(value)
                spans = [(s, e, c) for s, e, c, _conf, _src in spans5]
                if self.audit.enabled:
                    self.audit.log_spans(spans5, len(value), doc_id=doc_id)
            else:
                model_spans, validator_spans = self._detect_on_original(value)
                spans = self._merge(value, model_spans, validator_spans)
            return self._apply_spans(value, spans, placeholder_fmt, counters, seen)
        if isinstance(value, dict):
            pair = secret_pair(value, key)
            return {k: self._redact_value_rec(v, placeholder_fmt, counters, seen, depth + 1, doc_id=doc_id,
                                              key=k, parent=key, secret=pair and k == "value")
                    for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self._redact_value_rec(v, placeholder_fmt, counters, seen, depth + 1, doc_id=doc_id,
                                                      key=key, parent=parent)
                                for v in value)
        if should_scan_number(key, value, parent):
            text = str(value)
            out = self._redact_value_rec(text, placeholder_fmt, counters, seen, depth, doc_id=doc_id,
                                         key=key, parent=parent)
            return value if out == text else out
        return value  # other numbers, bools, None: left alone


def redact(text, redactor=None):
    """Convenience wrapper using a cached default `Redactor()`. For repeated
    calls, construct your own `Redactor()` once."""
    global _DEFAULT
    if redactor is not None:
        return redactor.redact(text)
    if "_DEFAULT" not in globals() or _DEFAULT is None:
        _DEFAULT = Redactor()
    return _DEFAULT.redact(text)


_DEFAULT = None
