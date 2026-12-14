"""Sliding-window inference + constrained BIOES Viterbi decoding + per-type thresholds."""
from pathlib import Path

import numpy as np
import torch

from .labels import LABELS, LABEL2ID, ID2LABEL, NUM_LABELS, CATS

NEG = -1e9


def build_transition_mask():
    """trans[i][j]: additive penalty (0 or NEG) for transitioning from label i to label j."""
    n = NUM_LABELS
    m = np.zeros((n, n), dtype=np.float32)
    for i, li in enumerate(LABELS):
        for j, lj in enumerate(LABELS):
            ok = True
            if li == "O" or li.startswith("E-") or li.startswith("S-"):
                # may start fresh: O, B-*, S-*
                ok = lj == "O" or lj.startswith("B-") or lj.startswith("S-")
            elif li.startswith("B-") or li.startswith("I-"):
                cat = li[2:]
                # must continue same category: I-cat or E-cat
                ok = lj == f"I-{cat}" or lj == f"E-{cat}"
            if not ok:
                m[i, j] = NEG
    return m


TRANS = build_transition_mask()


def viterbi(log_probs):
    """log_probs: (T, n_labels) numpy array. Returns best path (list[int], len T)."""
    T, n = log_probs.shape
    if T == 0:
        return []
    dp = np.full((T, n), -np.inf, dtype=np.float64)
    bp = np.zeros((T, n), dtype=np.int32)
    dp[0] = log_probs[0]
    for t in range(1, T):
        scores = dp[t - 1][:, None] + TRANS  # (n_prev, n_cur)
        bp[t] = np.argmax(scores, axis=0)
        dp[t] = scores[bp[t], np.arange(n)] + log_probs[t]
    path = np.zeros(T, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return path.tolist()


def windows(n_tokens, max_len, stride):
    if n_tokens <= max_len:
        yield 0, n_tokens
        return
    start = 0
    while start < n_tokens:
        end = min(n_tokens, start + max_len)
        yield start, end
        if end >= n_tokens:
            break
        start = end - stride


class Predictor:
    def __init__(self, model_dir, device=None, max_len=None, stride=None):
        import json
        from transformers import AutoTokenizer, AutoModelForTokenClassification
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        from transformers.utils import logging as hf_logging
        bar_was_on = hf_logging.is_progress_bar_enabled()
        hf_logging.disable_progress_bar()
        try:
            self.tok = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForTokenClassification.from_pretrained(model_dir)
        finally:
            if bar_was_on:
                hf_logging.enable_progress_bar()
        self.model.to(self.device).eval()
        # inference window size defaults to 1024/128, but a checkpoint trained with a
        # different window can override both via
        # an `infer_config.json` dropped next to the checkpoint; explicit args still win.
        cfg_path = Path(model_dir) / "infer_config.json"
        cfg = json.load(open(cfg_path)) if cfg_path.exists() else {}
        self.max_len = max_len if max_len is not None else cfg.get("max_len", 1024)
        self.stride = stride if stride is not None else cfg.get("stride", 128)
        # default thresholds: minimum mean softmax prob (over the entity's tokens, for its
        # assigned category after Viterbi) required to keep a span. Tuned on dev; see thresholds.json.
        self.thresholds = {c: 0.5 for c in CATS}

    def set_thresholds(self, d):
        self.thresholds.update(d)

    @torch.no_grad()
    def _logits_for_doc(self, text):
        enc = self.tok(text, return_offsets_mapping=True, add_special_tokens=True, truncation=False)
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        n = len(ids)
        n_labels = NUM_LABELS
        # Combine overlapping windows with an elementwise max in probability
        # space (every label column, including O), so a confident entity call
        # in any covering window wins.
        probs_max = np.full((n, n_labels), -1.0, dtype=np.float32)
        covered = np.zeros(n, dtype=bool)
        for wstart, wend in windows(n, self.max_len, self.stride):
            w_ids = torch.tensor([ids[wstart:wend]], dtype=torch.long, device=self.device)
            attn = torch.ones_like(w_ids)
            out = self.model(input_ids=w_ids, attention_mask=attn)
            probs = torch.softmax(out.logits[0].float(), dim=-1).cpu().numpy()
            cur = probs_max[wstart:wend]
            probs_max[wstart:wend] = np.maximum(cur, probs)
            covered[wstart:wend] = True
        # any token never covered by a window (shouldn't happen given stride < max_len, but
        # guard anyway): fall back to predicting O.
        if not covered.all():
            uncovered = ~covered
            probs_max[uncovered, :] = 0.0
            probs_max[uncovered, LABEL2ID["O"]] = 1.0
        return probs_max, offsets

    def predict_one(self, text, return_scores=False):
        """return_scores=False (default): returns (start, end, cat) 3-tuples,
        unchanged from the original API. return_scores=True: returns
        (start, end, cat, confidence) 4-tuples, where confidence is the same
        mean-over-entity-tokens softmax probability already computed below to
        compare against `self.thresholds` -- previously computed and
        discarded; now optionally surfaced instead of thrown away."""
        if not text.strip():
            return []
        probs, offsets = self._logits_for_doc(text)
        log_probs = np.log(np.clip(probs, 1e-9, 1.0))
        path = viterbi(log_probs)
        spans = []
        cur = None  # [start_char, end_char, cat, tok_probs]
        for i, lab_id in enumerate(path):
            lab = ID2LABEL[lab_id]
            cs, ce = offsets[i]
            if cs == ce:  # special token
                if cur:
                    spans.append(cur)
                    cur = None
                continue
            if lab == "O":
                if cur:
                    spans.append(cur)
                    cur = None
                continue
            cat = lab[2:]
            p = probs[i, lab_id]
            if lab.startswith("S-"):
                if cur:
                    spans.append(cur)
                spans.append([cs, ce, cat, [p]])
                cur = None
            elif lab.startswith("B-"):
                if cur:
                    spans.append(cur)
                cur = [cs, ce, cat, [p]]
            elif lab.startswith("I-"):
                if cur and cur[2] == cat:
                    cur[1] = ce
                    cur[3].append(p)
                else:
                    cur = [cs, ce, cat, [p]]
            elif lab.startswith("E-"):
                if cur and cur[2] == cat:
                    cur[1] = ce
                    cur[3].append(p)
                    spans.append(cur)
                else:
                    spans.append([cs, ce, cat, [p]])
                cur = None
        if cur:
            spans.append(cur)
        out = []
        for s, e, cat, probs_list in spans:
            mean_p = sum(probs_list) / len(probs_list)
            if mean_p >= self.thresholds.get(cat, 0.5):
                out.append((s, e, cat, float(mean_p)) if return_scores else (s, e, cat))
        return out

    def predict(self, texts, return_scores=False):
        return [self.predict_one(t, return_scores=return_scores) for t in texts]
