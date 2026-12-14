"""Sibling-context JSON redaction.

Redacts PII inside nested JSON (tool-call `arguments`, span attributes,
agent-trace logs) by serializing sibling key/value pairs together and running
the detector once per context block, instead of redacting each leaf string
alone. A bare `"8654"` under an `account_last4` key next to
`recipient: Jane Doe` is much easier to recognize with its siblings visible.

Each leaf's region inside a serialized block is tracked by character offset
recorded at serialization time, never by searching the block for its key, so
repeated keys (e.g. an array of objects each with `"name"`) map back
correctly.

Variants (`variant=`):
  - "per_level_flat": one detector call per JSON level, `key: value` lines;
    arrays of objects are combined into one block with `item{i}.key` labels.
  - "per_level_path": same, but labels are full paths from the root
    (e.g. `payment.recipient.account_last4: 8654`).
  - "whole_doc": the whole decoded tree in one block, one call.
  - "*_gated" / "whole_doc_windowed": see `redact_tree_sibling_context`.

`include_tool_name=True` (default) prepends `function: <name>` for
OpenAI/Anthropic/MCP-style tool-call dicts, a cheap prior on which fields
hold PII.
"""
from __future__ import annotations
from . import _safe_json

import json
import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Structural recursion cap. The walkers below recurse about two frames per
# JSON level, so unbounded nesting would hit Python's recursion limit. Past
# the cap, a subtree is serialized back to flat text and redacted as a plain
# string leaf (never left raw, never a crash).
_MAX_TREE_DEPTH = 60

# Newline-injection hardening: a free-text value containing an embedded
# newline followed by `<sibling key>: <fake value>` could render as a fake
# sibling line and suppress detection of the real field. Line-break
# characters inside values are therefore replaced 1-for-1 with Private Use
# Area characters while building a block (offsets stay valid) and restored in
# `_remap_and_redact`, so returned values are byte-identical apart from
# redacted spans. Values that already contain these PUA codepoints are not
# handled specially.
_LINE_BREAK_MAP = {
    "\n": "", "\r": "", "\v": "", "\f": "",
    " ": "", " ": "", "\u0085": "",
}
_LINE_BREAK_REV = {v: k for k, v in _LINE_BREAK_MAP.items()}
_LINE_BREAK_RX = re.compile("[" + "".join(_LINE_BREAK_MAP.keys()) + "]")
_LINE_BREAK_REV_RX = re.compile("[" + "".join(_LINE_BREAK_REV.keys()) + "]")


def _neutralize_line_breaks(s):
    """Replace every line-break-shaped character in `s` with a 1-for-1
    Private-Use-Area substitute, so `s` can never introduce what looks like
    a new line when embedded inside a larger block of `label: value` lines
    joined by real `\\n` characters."""
    if not _LINE_BREAK_RX.search(s):
        return s
    return _LINE_BREAK_RX.sub(lambda m: _LINE_BREAK_MAP[m.group(0)], s)


def _restore_line_breaks(s):
    """Inverse of `_neutralize_line_breaks`."""
    if not _LINE_BREAK_REV_RX.search(s):
        return s
    return _LINE_BREAK_REV_RX.sub(lambda m: _LINE_BREAK_REV[m.group(0)], s)


class _WasJSONString:
    """Marks a tree node that was originally a JSON-encoded string so it can
    be re-serialized back into a string (not left as a raw dict/list) once
    redaction is done. `.value` is the decoded dict/list."""
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


# --------------------------------------------------------------- decode / re-encode

def _decode_json_strings(value, depth=0):
    """Recursively decode strings that parse as a JSON object/array, wrapping
    each in `_WasJSONString` so it can be re-encoded later. Every caller goes
    through here first, so this is where `_MAX_TREE_DEPTH` is enforced: past
    it, the subtree is returned as flat JSON text (an opaque string leaf)."""
    if isinstance(value, (dict, list)) and depth > _MAX_TREE_DEPTH:
        logger.warning(
            "agnost_pii.sibling_context: JSON nesting exceeded max safe depth "
            "(%d) -- redacting the remaining subtree as one opaque flat-text "
            "blob instead of continuing to recurse (fail CLOSED, not a "
            "crash, not a silent pass-through).",
            _MAX_TREE_DEPTH,
        )
        try:
            return _safe_json.dumps(value)
        except (TypeError, ValueError):
            return str(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in ("{", "["):
            try:
                parsed = json.loads(value)
            except (ValueError, TypeError, RecursionError):
                parsed = None
            if isinstance(parsed, (dict, list)):
                return _WasJSONString(_decode_json_strings(parsed, depth + 1))
        return value
    if isinstance(value, dict):
        return {k: _decode_json_strings(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_json_strings(v, depth + 1) for v in value]
    return value


def _reencode(value):
    if isinstance(value, _WasJSONString):
        return _safe_json.dumps(_reencode(value.value))
    if isinstance(value, dict):
        return {k: _reencode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_reencode(v) for v in value]
    return value


def _is_container(v):
    return isinstance(v, (dict, list, _WasJSONString))


# --------------------------------------------------------------- "does this level have real sibling signal?" gate
#
# Sibling batching helps when a level's keys are informative
# (`account_last4`, `recipient_email`) and slightly hurts when every level is
# a generic wrapper like `{"text": "<one prose line>"}`. The two vocabularies
# below drive that decision: PII-adjacent field names, and structural/generic
# keys (IDs, timestamps, wrappers) that sit next to PII but carry none.

_INFORMATIVE_KEY_RX = re.compile(
    r"(?i)\b(?:ssn|social_security|card(?:_?no|_?number)?|cc_?number|cvv|cvc|iban|swift|bic|"
    r"routing(?:_number)?|account(?:_number|_no|_last4|_last_4)?|last_?4|last_?four|"
    r"recipient|holder|payer|payee|beneficiary|customer_?name|account_?holder|"
    r"name|first_?name|last_?name|full_?name|"
    r"email|e_?mail|phone|mobile|tel(?:ephone)?|"
    r"address|street|city|zip(?:code)?|postal(?:_code)?|"
    r"dob|date_of_birth|birth_?date|"
    r"ssn_?last4|passport|driver_?license|license_?number|tax_id|national_id|"
    r"password|passwd|secret|token|api_?key|auth(?:orization)?|credential|private_?key|"
    r"ip_?address|mac_?address"
    r")\b"
)

_GENERIC_KEY_RX = re.compile(
    r"(?i)^(?:"
    r"id|ids|type|status|currency|amount(?:_cents)?|timestamp|ts|"
    r"created_at|updated_at|last_login|modified_at|last_synced_at|registered_at|"
    r"text|entry|value|val|data|item|result|content|body|payload|record|row|"
    r"index|idx|count|code|ref|reference|key|tag|tags|plan|role|flag|"
    r"draft_id|ticket_id|job_id|batch_id|request_id|webhook_id|delivery_id|"
    r"message_id|transaction_ref|confirmation_id|txn_id|order_id|"
    r"uuid|guid|hash|sha|version|model|locale|lang"
    r")$"
)

_NUMERIC_OR_BRACKET_KEY_RX = re.compile(r"^(?:item)?\[?\d+\]?$")


def _base_key(label_component: str) -> str:
    """Strip an array-position prefix like `item3.` or `[2].` off a combined
    label's leading component, and any trailing array-index suffix, so the
    vocabulary check above sees just the semantic key name (`holder`, not
    `item2.holder`)."""
    k = label_component.rsplit(".", 1)[-1]
    return k.strip()


def should_use_sibling_context(keys) -> bool:
    """Regex-only decision (no model call): is this level's key set worth
    batching into one context block, or should leaves be redacted alone?

    `keys`: raw key names at one dict/array-of-objects level.
      1. fewer than 2 distinct keys -> False;
      2. any informative (PII-adjacent) key -> True;
      3. every key generic/structural or a bare index -> False;
      4. otherwise -> True only with 3+ distinct keys.
    """
    distinct = sorted(set(_base_key(k) for k in keys if k))
    if len(distinct) < 2:
        return False
    informative = any(_INFORMATIVE_KEY_RX.search(k) for k in distinct)
    if informative:
        return True
    all_generic = all(_GENERIC_KEY_RX.match(k) or _NUMERIC_OR_BRACKET_KEY_RX.match(k) for k in distinct)
    if all_generic:
        return False
    return len(distinct) >= 3


# --------------------------------------------------------------- block building / remapping

def _build_block(entries, tool_name=None):
    """entries: list of (label, value_str). Returns (block_text, offsets),
    where offsets[i] is the (start, end) range of entries[i]'s value inside
    block_text, recorded at construction. Line breaks inside values are
    neutralized (length-preserving) so a value cannot fake a new line."""
    lines, offsets = [], []
    pos = 0
    if tool_name:
        line = f"function: {tool_name}"
        lines.append(line)
        pos += len(line) + 1  # +1 for the '\n' joiner
    for label, value_str in entries:
        safe_value = _neutralize_line_breaks(value_str)
        prefix = f"{label}: "
        line = prefix + safe_value
        start = pos + len(prefix)
        end = start + len(safe_value)
        offsets.append((start, end))
        lines.append(line)
        pos += len(line) + 1
    return "\n".join(lines), offsets


@dataclass
class _Stats:
    """Detector calls made and characters processed (for latency analysis)."""
    calls: int = 0
    chars: int = 0


def _detect_spans(redactor, text, stats: _Stats):
    """Detect and merge spans in `text` via `Redactor._detect_on_original`
    (normalized detection, spans in `text`'s own offsets)."""
    stats.calls += 1
    stats.chars += len(text)
    if not text.strip():
        return []
    model_spans, validator_spans = redactor._detect_on_original(text)
    return redactor._merge(text, model_spans, validator_spans)


def _remap_and_redact(block_text, spans, offsets, redactor, counters, seen, placeholder_fmt):
    """offsets: one (start, end) block range per leaf. Returns
    {idx: redacted_value} for leaves overlapped by at least one span, with
    neutralized line breaks restored."""
    out = {}
    for idx, (start, end) in enumerate(offsets):
        local_spans = []
        for s, e, cat in spans:
            ls, le = max(s, start) - start, min(e, end) - start
            if ls < le:
                local_spans.append((ls, le, cat))
        if local_spans:
            leaf_text = block_text[start:end]
            redacted_leaf = redactor._apply_spans(leaf_text, local_spans, placeholder_fmt, counters, seen)
            out[idx] = _restore_line_breaks(redacted_leaf)
    return out


def _scalar_str(v):
    return "" if v is None else str(v)


def _redact_isolated(entries, redactor, counters, seen, placeholder_fmt, stats):
    """Fallback when the gate says no: redact each value alone (one detector
    call per leaf, no label), like `Redactor.redact_value`."""
    out = {}
    for idx, (_label, value_str) in enumerate(entries):
        if not value_str.strip():
            continue
        spans = _detect_spans(redactor, value_str, stats)
        if spans:
            out[idx] = redactor._apply_spans(value_str, spans, placeholder_fmt, counters, seen)
    return out


# --------------------------------------------------------------- per-level walker (variants a/b)

def _tool_name_for(node):
    """If `node` is a dict shaped like an OpenAI/Anthropic/MCP tool-call's
    `function` object (`{"name": ..., "arguments": ...}`), return the name
    string; else None. Generic (keys checked, not full-trace-schema-specific)
    so it also fires on e.g. `{"name": "update_customer", "arguments": "{...}"}`
    nested anywhere, not just a hardcoded `tool_calls[].function` path."""
    name = node.get("name")
    return name if isinstance(name, str) and "arguments" in node else None


def _redact_dict_level(d, path, redactor, counters, seen, *, key_style, array_combine,
                        placeholder_fmt, stats, tool_name=None, use_tool_name=True, gate=False):
    scalar_keys, container_keys = [], []
    for k, v in d.items():
        (container_keys if _is_container(v) else scalar_keys).append(k)

    entries, idx_of_key = [], {}
    for k in scalar_keys:
        v = d[k]
        label = k if key_style == "flat" else ".".join(path + (k,))
        idx_of_key[k] = len(entries)
        entries.append((label, _scalar_str(v)))

    redacted = {}
    if entries:
        # `tool_name` is only set for a dict that is the direct decoded
        # `arguments` of a tool call; it is not propagated deeper.
        if gate and not should_use_sibling_context(scalar_keys):
            # Gate says no sibling signal here: redact leaves in isolation.
            redacted = _redact_isolated(entries, redactor, counters, seen, placeholder_fmt, stats)
        else:
            block_text, offsets = _build_block(entries, tool_name=tool_name)
            spans = _detect_spans(redactor, block_text, stats)
            redacted = _remap_and_redact(block_text, spans, offsets, redactor, counters, seen, placeholder_fmt)

    out = {}
    for k in scalar_keys:
        idx = idx_of_key[k]
        out[k] = redacted.get(idx, d[k])

    own_tool_name = (_tool_name_for(d) if use_tool_name and any(k == "arguments" for k in container_keys) else None)
    for k in container_keys:
        child_tool_name = own_tool_name if k == "arguments" else None
        out[k] = _walk_and_redact(d[k], path + (k,), redactor, counters, seen,
                                   key_style=key_style, array_combine=array_combine,
                                   placeholder_fmt=placeholder_fmt, stats=stats, tool_name=child_tool_name,
                                   use_tool_name=use_tool_name, gate=gate)
    return {k: out[k] for k in d}  # preserve original key order


def _redact_list_level(lst, path, redactor, counters, seen, *, key_style, array_combine,
                        placeholder_fmt, stats, tool_name=None, use_tool_name=True, gate=False):
    if not lst:
        return list(lst)

    if all(not _is_container(v) for v in lst):
        # Array of primitives: one block. There are no keys to gate on, and
        # combining array items is a win regardless of `gate`.
        entries = []
        for i, v in enumerate(lst):
            label = f"[{i}]" if key_style == "flat" else ".".join(path + (f"[{i}]",))
            entries.append((label, _scalar_str(v)))
        block_text, offsets = _build_block(entries, tool_name=tool_name)
        spans = _detect_spans(redactor, block_text, stats)
        redacted = _remap_and_redact(block_text, spans, offsets, redactor, counters, seen, placeholder_fmt)
        return [redacted.get(i, v) for i, v in enumerate(lst)]

    if array_combine and all(isinstance(v, dict) for v in lst):
        # Array of objects: combine ALL items' own scalar leaves into one
        # block (item{i}.key labels), run the detector once for the whole
        # array, then recurse separately into any nested dict/list fields
        # each item may itself hold.
        entries, idx_of = [], {}
        all_keys = []
        for i, item in enumerate(lst):
            for k, v in item.items():
                if not _is_container(v):
                    label = f"item{i}.{k}" if key_style == "flat" else ".".join(path + (f"[{i}]", k))
                    idx_of[(i, k)] = len(entries)
                    entries.append((label, _scalar_str(v)))
                    all_keys.append(k)
        redacted = {}
        if entries:
            if gate and not should_use_sibling_context(all_keys):
                redacted = _redact_isolated(entries, redactor, counters, seen, placeholder_fmt, stats)
            else:
                block_text, offsets = _build_block(entries, tool_name=tool_name)
                spans = _detect_spans(redactor, block_text, stats)
                redacted = _remap_and_redact(block_text, spans, offsets, redactor, counters, seen, placeholder_fmt)

        out_list = []
        for i, item in enumerate(lst):
            out_item = {}
            for k, v in item.items():
                if _is_container(v):
                    out_item[k] = _walk_and_redact(v, path + (f"[{i}]", k), redactor, counters, seen,
                                                    key_style=key_style, array_combine=array_combine,
                                                    placeholder_fmt=placeholder_fmt, stats=stats, tool_name=None,
                                                    use_tool_name=use_tool_name, gate=gate)
                else:
                    idx = idx_of.get((i, k))
                    out_item[k] = redacted.get(idx, v) if idx is not None else v
            out_list.append(out_item)
        return out_list

    # Mixed array / array-of-arrays / array-of-objects with array_combine off:
    # recurse each item independently.
    return [_walk_and_redact(v, path + (f"[{i}]",), redactor, counters, seen,
                              key_style=key_style, array_combine=array_combine,
                              placeholder_fmt=placeholder_fmt, stats=stats, tool_name=None,
                              use_tool_name=use_tool_name, gate=gate)
            for i, v in enumerate(lst)]


def _walk_and_redact(node, path, redactor, counters, seen, *, key_style, array_combine,
                      placeholder_fmt, stats, tool_name=None, use_tool_name=True, gate=False):
    if isinstance(node, _WasJSONString):
        return _WasJSONString(_walk_and_redact(node.value, path, redactor, counters, seen,
                                                key_style=key_style, array_combine=array_combine,
                                                placeholder_fmt=placeholder_fmt, stats=stats, tool_name=tool_name,
                                                use_tool_name=use_tool_name, gate=gate))
    if isinstance(node, dict):
        return _redact_dict_level(node, path, redactor, counters, seen, key_style=key_style,
                                   array_combine=array_combine, placeholder_fmt=placeholder_fmt,
                                   stats=stats, tool_name=tool_name, use_tool_name=use_tool_name, gate=gate)
    if isinstance(node, list):
        return _redact_list_level(node, path, redactor, counters, seen, key_style=key_style,
                                   array_combine=array_combine, placeholder_fmt=placeholder_fmt,
                                   stats=stats, tool_name=tool_name, use_tool_name=use_tool_name, gate=gate)
    return node


# --------------------------------------------------------------- whole-document flatten (variant c)

def _collect_leaves(node, path, out):
    if isinstance(node, _WasJSONString):
        _collect_leaves(node.value, path, out)
    elif isinstance(node, dict):
        for k, v in node.items():
            _collect_leaves(v, path + (k,), out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _collect_leaves(v, path + (f"[{i}]",), out)
    else:
        out.append((path, node))


def _rebuild_with_leaves(node, path, leaf_lookup):
    if isinstance(node, _WasJSONString):
        return _WasJSONString(_rebuild_with_leaves(node.value, path, leaf_lookup))
    if isinstance(node, dict):
        return {k: _rebuild_with_leaves(v, path + (k,), leaf_lookup) for k, v in node.items()}
    if isinstance(node, list):
        return [_rebuild_with_leaves(v, path + (f"[{i}]",), leaf_lookup) for i, v in enumerate(node)]
    return leaf_lookup.get(path, node)


def _redact_whole_doc(decoded, redactor, counters, seen, placeholder_fmt, stats, tool_name=None):
    leaves = []
    _collect_leaves(decoded, (), leaves)
    entries = [(".".join(str(x) for x in p) or "value", _scalar_str(v)) for p, v in leaves]
    redacted = {}
    if entries:
        block_text, offsets = _build_block(entries, tool_name=tool_name)
        spans = _detect_spans(redactor, block_text, stats)
        redacted = _remap_and_redact(block_text, spans, offsets, redactor, counters, seen, placeholder_fmt)
    leaf_lookup = {p: redacted.get(idx, v) for idx, (p, v) in enumerate(leaves)}
    return _rebuild_with_leaves(decoded, (), leaf_lookup)


# ----------------------------------------------------- windowed whole-document flatten
#
# Plain `whole_doc` (one block for the whole tree) is cheapest but
# underperforms on messy real-world shapes (too much unrelated context).
# Windowing splits the flattened leaves by top-level key and by a size
# budget: one detector call per window.

DEFAULT_WINDOW_CHARS = 800


def _window_leaves(leaves, max_window_chars):
    """Group an ordered `[(path, value), ...]` leaf list into windows: a new
    window starts whenever the top-level key (`path[0]`) changes (keeps
    unrelated subtrees apart) OR the running serialized size would exceed
    `max_window_chars` (keeps any single window bounded)."""
    windows = []
    cur, cur_len, cur_top = [], 0, object()
    for p, v in leaves:
        top = p[0] if p else None
        label = ".".join(str(x) for x in p) or "value"
        vs = _scalar_str(v)
        entry_len = len(label) + 2 + len(vs) + 1
        if cur and (top != cur_top or cur_len + entry_len > max_window_chars):
            windows.append(cur)
            cur, cur_len = [], 0
        cur_top = top
        cur.append((p, v))
        cur_len += entry_len
    if cur:
        windows.append(cur)
    return windows


def _redact_whole_doc_windowed(decoded, redactor, counters, seen, placeholder_fmt, stats,
                                max_window_chars=DEFAULT_WINDOW_CHARS, tool_name=None):
    leaves = []
    _collect_leaves(decoded, (), leaves)
    windows = _window_leaves(leaves, max_window_chars)

    leaf_lookup = {}
    for win in windows:
        entries = [(".".join(str(x) for x in p) or "value", _scalar_str(v)) for p, v in win]
        if not entries:
            continue
        # The `function: <name>` line is prepended to every window.
        block_text, offsets = _build_block(entries, tool_name=tool_name)
        spans = _detect_spans(redactor, block_text, stats)
        redacted = _remap_and_redact(block_text, spans, offsets, redactor, counters, seen, placeholder_fmt)
        for idx, (p, v) in enumerate(win):
            leaf_lookup[p] = redacted.get(idx, v)
    return _rebuild_with_leaves(decoded, (), leaf_lookup)


# --------------------------------------------------------------- public API

VARIANTS = ("per_level_flat", "per_level_path", "whole_doc", "whole_doc_windowed",
            "per_level_flat_gated", "per_level_path_gated")

# Variants with the `should_use_sibling_context` gate enabled.
_GATED_VARIANTS = {"per_level_flat_gated", "per_level_path_gated"}
_PER_LEVEL_BASE = {
    "per_level_flat": "flat", "per_level_path": "path",
    "per_level_flat_gated": "flat", "per_level_path_gated": "path",
}


def redact_tree_sibling_context(redactor, value, *, variant="per_level_flat",
                                 array_combine=True, placeholder_fmt="[{cat}_{n}]", use_tool_name=True,
                                 window_chars=DEFAULT_WINDOW_CHARS):
    """Redact `value` (a `messages` list, one message, a dict, list, or a
    tool-call `arguments` string) using sibling-context serialization.
    Returns `(redacted_value, stats)`; `stats` counts detector calls and
    characters, for comparison with `Redactor.redact_value` (one call per
    leaf).

    `variant`:
      - `per_level_flat` / `per_level_path`: one block per JSON level.
      - `per_level_flat_gated` / `per_level_path_gated`: same, but levels
        whose keys carry no sibling signal fall back to per-leaf redaction.
      - `whole_doc`: one block for the whole document.
      - `whole_doc_windowed`: bounded windows by top-level key and
        `window_chars`.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
    try:
        return _redact_tree_sibling_context_structural(
            redactor, value, variant=variant, array_combine=array_combine,
            placeholder_fmt=placeholder_fmt, use_tool_name=use_tool_name, window_chars=window_chars,
        )
    except RecursionError:
        # Second line of defense behind _MAX_TREE_DEPTH: never let a
        # RecursionError escape (callers include the buffered OTel flush).
        logger.exception(
            "redact_tree_sibling_context: RecursionError despite the depth "
            "cap -- falling back to whole-value opaque-blob redaction (fail "
            "CLOSED, not raising)."
        )
        return _redact_opaque_blob(redactor, value, placeholder_fmt)


def _redact_opaque_blob(redactor, value, placeholder_fmt):
    """Fail-closed fallback: treat `value` as one flat opaque string
    (JSON-serialized if it's a dict/list) and redact it with a single direct
    detector call -- no structural/sibling-context help at all, but never
    raw and never a crash. Used both by `_decode_json_strings`'s explicit
    max-depth cap (indirectly, via the resulting opaque string leaf) and
    here, directly, as `redact_tree_sibling_context`'s own last-resort
    fallback."""
    counters, seen, stats = {}, {}, _Stats()
    try:
        text = value if isinstance(value, str) else _safe_json.dumps(value)
    except (TypeError, ValueError):
        text = str(value)
    spans = _detect_spans(redactor, text, stats)
    return redactor._apply_spans(text, spans, placeholder_fmt, counters, seen), stats


def _redact_tree_sibling_context_structural(redactor, value, *, variant, array_combine,
                                             placeholder_fmt, use_tool_name, window_chars):
    decoded = _decode_json_strings(value)
    counters, seen, stats = {}, {}, _Stats()

    if not _is_container(decoded):
        # Bare scalar with no siblings at all: context batching can't help;
        # fall back to a single direct redact call (parity with redact_value).
        if isinstance(decoded, str) and decoded.strip():
            spans = _detect_spans(redactor, decoded, stats)
            return redactor._apply_spans(decoded, spans, placeholder_fmt, counters, seen), stats
        return decoded, stats

    if variant in ("whole_doc", "whole_doc_windowed"):
        # For a tool-call dict, prepend the tool name to every block/window.
        tool_name = _tool_name_for(decoded) if use_tool_name and isinstance(decoded, dict) else None
        if variant == "whole_doc":
            new_tree = _redact_whole_doc(decoded, redactor, counters, seen, placeholder_fmt, stats,
                                          tool_name=tool_name)
        else:
            new_tree = _redact_whole_doc_windowed(decoded, redactor, counters, seen, placeholder_fmt, stats,
                                                   max_window_chars=window_chars, tool_name=tool_name)
    else:
        key_style = _PER_LEVEL_BASE[variant]
        gate = variant in _GATED_VARIANTS
        new_tree = _walk_and_redact(decoded, (), redactor, counters, seen, key_style=key_style,
                                     array_combine=array_combine, placeholder_fmt=placeholder_fmt, stats=stats,
                                     use_tool_name=use_tool_name, gate=gate)
    return _reencode(new_tree), stats
