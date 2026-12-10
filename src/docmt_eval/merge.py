"""Merge consecutive aligned segments into longer chunks.

After alignment, consecutive segments of a document can be merged greedily
from left to right while the merged segment's longest side (system output,
any reference, or source) stays within ``max_tokens``; a single segment that
is already longer stays alone. Lengths are counted per segment and summed.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Dict, List, Optional, Sequence

from .core import AlignedSegment
from .segment import join_sentences

__all__ = ["MERGE_TOKENIZERS", "approx_tokens", "make_token_counter", "merge_segments"]

MERGE_TOKENIZERS = ("approx", "xlmr")

_CJK = "぀-ヿ㐀-䶿一-鿿豈-﫿가-힯"
_TOKEN_RE = re.compile(rf"[{_CJK}]|[^\W\d_{_CJK}]+|\d+|[^\w\s]", re.UNICODE)
_CJK_RE = re.compile(rf"[{_CJK}]")


def approx_tokens(text: str) -> float:
    """Cheap estimate of the XLM-R (COMET) token count of ``text``.

    Letter runs count one token per 5 characters (rounded up), digit runs one
    per 3, punctuation marks one each, and Han/Kana/Hangul characters 0.7
    each. On WMT data this is within about 10 % of XLM-R for European
    languages and about 15 % for Chinese, Japanese and Korean.
    """
    n = 0.0
    for m in _TOKEN_RE.findall(text):
        if _CJK_RE.match(m):
            n += 0.7
        elif m[0].isalpha():
            n += math.ceil(len(m) / 5)
        elif m[0].isdigit():
            n += math.ceil(len(m) / 3)
        else:
            n += 1
    return n


def make_token_counter(tokenizer: str = "approx") -> Callable[[str], float]:
    """``"approx"`` (default, no dependencies) or ``"xlmr"`` (the
    xlm-roberta-large tokenizer used by COMET; needs ``transformers``)."""
    if tokenizer == "approx":
        return approx_tokens
    if tokenizer == "xlmr":
        try:
            from transformers import AutoTokenizer  # type: ignore
        except ImportError as e:
            raise ImportError(
                "merge_tokenizer='xlmr' needs transformers (installed with docmt-eval[comet])"
            ) from e
        tok = AutoTokenizer.from_pretrained("xlm-roberta-large")
        cache: Dict[str, float] = {}

        def count(text: str) -> float:
            if text not in cache:
                cache[text] = len(tok(text, add_special_tokens=False)["input_ids"])
            return cache[text]

        return count
    raise ValueError(f"Unknown merge tokenizer {tokenizer!r}; choose from {MERGE_TOKENIZERS}")


def _join(group: Sequence[AlignedSegment]) -> AlignedSegment:
    first = group[0]
    if len(group) == 1:
        return first
    n_refs = len(first.refs)
    seg = AlignedSegment(
        doc=first.doc,
        hyp=join_sentences([s.hyp for s in group]),
        refs=[join_sentences([s.refs[k] for s in group]) for k in range(n_refs)],
        hyp_ids=[i for s in group for i in s.hyp_ids],
        ref_ids=[[i for s in group for i in s.ref_ids[k]] for k in range(len(first.ref_ids))],
    )
    if first.src is not None:
        seg.src = join_sentences([s.src or "" for s in group])
        seg.src_ids = [i for s in group for i in (s.src_ids or [])]
    return seg


def merge_segments(
    segments: Sequence[AlignedSegment],
    max_tokens: Optional[int],
    count: Optional[Callable[[str], float]] = None,
) -> List[AlignedSegment]:
    """Greedily merge consecutive segments of the same document while the
    longest side (hypothesis, each reference, source) stays <= ``max_tokens``.

    ``count`` returns the token count of a text (default
    :func:`approx_tokens`). ``max_tokens`` None or 0 returns the segments
    unchanged.
    """
    if not max_tokens:
        return list(segments)
    count = count or approx_tokens
    out: List[AlignedSegment] = []
    group: List[AlignedSegment] = []
    cur: List[float] = []
    for seg in segments:
        sides = [seg.hyp, *seg.refs] + ([seg.src or ""] if seg.src is not None else [])
        n = [count(t) if t else 0.0 for t in sides]
        if group and (seg.doc != group[0].doc
                      or max(a + b for a, b in zip(cur, n)) > max_tokens):
            out.append(_join(group))
            group, cur = [], [0.0] * len(n)
        if not group:
            cur = [0.0] * len(n)
        group.append(seg)
        cur = [a + b for a, b in zip(cur, n)]
    if group:
        out.append(_join(group))
    return out
