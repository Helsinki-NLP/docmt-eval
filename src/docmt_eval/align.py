"""Monotonic sentence alignment with dynamic programming.

Two texts ``a`` (e.g. system output) and ``b`` (e.g. a reference), each a list
of sentences, are aligned into a sequence of *beads*. A bead pairs a run of
``k`` consecutive sentences of ``a`` with a run of ``l`` consecutive sentences
of ``b``; allowed shapes are 1-1, 1-0, 0-1, and k-1 / 1-k merges up to
``max_merge`` (plus 2-2).

Three cost models are available:

``length``
    Gale & Church (1993): the length difference of the two sides is assumed
    to be normally distributed; the cost is the negative log probability of
    the observed difference plus a prior for the bead shape.
``lexical``
    BLEUalign-style: the cost is the negative log of a surface similarity
    (character n-gram F-score, akin to chrF, or a symmetric sentence BLEU)
    plus the shape prior. Works well here because system output and
    reference are in the same language.
``combined`` (default)
    Weighted sum of both.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["AlignConfig", "Bead", "align", "align_lengths"]


@dataclass(frozen=True)
class Bead:
    """Alignment unit: ``a[a_start:a_end]`` is aligned to ``b[b_start:b_end]``."""

    a_start: int
    a_end: int
    b_start: int
    b_end: int

    @property
    def a_range(self) -> range:
        return range(self.a_start, self.a_end)

    @property
    def b_range(self) -> range:
        return range(self.b_start, self.b_end)

    @property
    def shape(self) -> str:
        return f"{self.a_end - self.a_start}-{self.b_end - self.b_start}"


# Prior probabilities of bead shapes, roughly following Gale & Church (1993)
# but with more mass on merges, which MT systems produce when translating
# paragraphs or documents.
_DEFAULT_PRIORS: Dict[Tuple[int, int], float] = {
    (1, 1): 0.86,
    (1, 0): 0.005,
    (0, 1): 0.005,
    (2, 1): 0.05,
    (1, 2): 0.05,
    (2, 2): 0.01,
    (3, 1): 0.005,
    (1, 3): 0.005,
    (4, 1): 0.001,
    (1, 4): 0.001,
}


@dataclass
class AlignConfig:
    """Settings for :func:`align`.

    :param method: ``"combined"``, ``"length"`` or ``"lexical"``.
    :param similarity: lexical similarity, ``"chrf"`` (character n-gram
        F-score) or ``"bleu"`` (symmetric smoothed sentence BLEU, as in
        BLEUalign).
    :param length_weight: weight of the length cost in ``combined`` mode.
    :param lexical_weight: weight of the lexical cost in ``combined`` mode.
    :param max_merge: largest k in k-1 and 1-k beads (1 to 4).
    :param band: only consider alignment paths within this many sentences of
        the (length-scaled) diagonal; ``None`` searches the full matrix.
    :param skip_cost: extra cost of a 1-0 / 0-1 bead in lexical mode
        (equivalent to pairing two sentences with similarity ``exp(-skip_cost)``).
    :param min_similarity: similarity floor before taking the log.
    :param length_variance: Gale-Church variance per character.
    :param char_min_order: smallest character n-gram order for ``chrf``
        similarity (low orders are uninformative: unrelated sentences share
        most characters).
    :param char_max_order: largest character n-gram order for ``chrf``.
    """

    method: str = "combined"
    similarity: str = "chrf"
    length_weight: float = 0.3
    lexical_weight: float = 1.0
    max_merge: int = 3
    band: Optional[int] = 30
    skip_cost: float = 3.0
    min_similarity: float = 0.01
    length_variance: float = 6.8
    char_min_order: int = 3
    char_max_order: int = 5
    priors: Dict[Tuple[int, int], float] = field(
        default_factory=lambda: dict(_DEFAULT_PRIORS)
    )

    def __post_init__(self) -> None:
        if self.method not in ("combined", "length", "lexical"):
            raise ValueError(f"Unknown alignment method {self.method!r}")
        if self.similarity not in ("chrf", "bleu"):
            raise ValueError(f"Unknown similarity {self.similarity!r}")
        if not 1 <= self.max_merge <= 4:
            raise ValueError("max_merge must be between 1 and 4")

    def shapes(self) -> List[Tuple[int, int]]:
        shapes = [(1, 1), (1, 0), (0, 1)]
        for k in range(2, self.max_merge + 1):
            shapes += [(k, 1), (1, k)]
        if self.max_merge >= 2:
            shapes.append((2, 2))
        return shapes


# --------------------------------------------------------------------------
# Lexical similarity


_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _char_ngrams(text: str, min_order: int, max_order: int) -> Counter:
    s = "".join(text.lower().split())
    c: Counter = Counter()
    for n in range(min_order, max_order + 1):
        for i in range(len(s) - n + 1):
            c[s[i : i + n]] += 1
    return c


def _word_ngrams(text: str, order: int = 4) -> List[Counter]:
    toks = _TOKEN.findall(text.lower())
    return [
        Counter(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
        for n in range(1, order + 1)
    ]


def _dice(a: Counter, b: Counter) -> float:
    ta, tb = sum(a.values()), sum(b.values())
    if ta == 0 or tb == 0:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    match = sum(min(v, b[k]) for k, v in a.items() if k in b)
    return 2.0 * match / (ta + tb)


def _bleu_one_way(h: List[Counter], r: List[Counter]) -> float:
    hl = sum(h[0].values())
    rl = sum(r[0].values())
    if hl == 0 or rl == 0:
        return 0.0
    log_p = 0.0
    for n, (hc, rc) in enumerate(zip(h, r)):
        total = sum(hc.values())
        match = sum(min(v, rc[k]) for k, v in hc.items() if k in rc)
        if n == 0:
            if match == 0:
                return 0.0
            log_p += math.log(match / total)
        elif total == 0:  # shorter than n tokens: ignore this order
            continue
        else:  # epsilon smoothing; add-one would make unrelated pairs look similar
            log_p += math.log(max(match, 0.1) / total)
    bp = 1.0 if hl >= rl else math.exp(1 - rl / hl)
    return bp * math.exp(log_p / len(h))


class _SpanFeatures:
    """Caches features of runs of consecutive sentences."""

    def __init__(self, sents: Sequence[str], cfg: AlignConfig) -> None:
        self.sents = sents
        self.cfg = cfg
        self.lengths = [len(s) for s in sents]
        self._cache: Dict[Tuple[int, int], object] = {}

    def length(self, i: int, j: int) -> int:
        return sum(self.lengths[i:j])

    def features(self, i: int, j: int):
        key = (i, j)
        f = self._cache.get(key)
        if f is None:
            text = " ".join(self.sents[i:j])
            if self.cfg.similarity == "chrf":
                f = _char_ngrams(text, self.cfg.char_min_order, self.cfg.char_max_order)
            else:
                f = _word_ngrams(text)
            self._cache[key] = f
        return f


def _similarity(fa, fb, kind: str) -> float:
    if kind == "chrf":
        return _dice(fa, fb)
    return 0.5 * (_bleu_one_way(fa, fb) + _bleu_one_way(fb, fa))


# --------------------------------------------------------------------------
# Length cost


def _gc_cost(la: int, lb: int, ratio: float, var: float) -> float:
    """Gale-Church length cost (without the shape prior)."""
    if la == 0 and lb == 0:
        return 0.0
    mean = (la + lb / ratio) / 2.0
    z = (ratio * la - lb) / math.sqrt(var * max(mean, 1.0))
    p = math.erfc(abs(z) / math.sqrt(2.0))  # two-sided tail probability
    return -math.log(max(p, 1e-300))


# --------------------------------------------------------------------------
# Dynamic programming


def align(
    a: Sequence[str],
    b: Sequence[str],
    config: Optional[AlignConfig] = None,
    **kwargs,
) -> List[Bead]:
    """Align two lists of sentences and return the beads in order.

    Keyword arguments override fields of ``config`` (see :class:`AlignConfig`),
    e.g. ``align(hyp, ref, method="length")``.
    """
    cfg = config or AlignConfig()
    if kwargs:
        cfg = AlignConfig(**{**cfg.__dict__, **kwargs})
    m, n = len(a), len(b)
    if m == 0 and n == 0:
        return []
    if m == 0:
        return [Bead(0, 0, j, j + 1) for j in range(n)]
    if n == 0:
        return [Bead(i, i + 1, 0, 0) for i in range(m)]

    fa, fb = _SpanFeatures(a, cfg), _SpanFeatures(b, cfg)
    total_a, total_b = fa.length(0, m), fb.length(0, n)
    ratio = (total_b / total_a) if total_a and total_b else 1.0
    use_len = cfg.method in ("length", "combined")
    use_lex = cfg.method in ("lexical", "combined")
    w_len = cfg.length_weight if cfg.method == "combined" else 1.0
    w_lex = cfg.lexical_weight if cfg.method == "combined" else 1.0
    log_floor = -math.log(cfg.min_similarity)

    shapes = cfg.shapes()
    prior_cost = {s: -math.log(cfg.priors.get(s, 1e-4)) for s in shapes}

    # Band around the diagonal, scaled by cumulative character length so that
    # long and short sentences are handled gracefully.
    if cfg.band is None:
        def j_range(i: int) -> Tuple[int, int]:
            return 0, n
    else:
        cum_a = [0]
        for x in fa.lengths:
            cum_a.append(cum_a[-1] + x)
        cum_b = [0]
        for x in fb.lengths:
            cum_b.append(cum_b[-1] + x)
        import bisect

        width = cfg.band
        centre = []
        for i in range(m + 1):
            # position in b proportional to the characters consumed in a
            centre.append(bisect.bisect_left(cum_b, cum_a[i] * ratio))

        def j_range(i: int) -> Tuple[int, int]:
            c = centre[i]
            return max(0, c - width), min(n, c + width)

    INF = float("inf")
    cost: Dict[Tuple[int, int], float] = {(0, 0): 0.0}
    back: Dict[Tuple[int, int], Tuple[int, int]] = {}

    def bead_cost(i0: int, i1: int, j0: int, j1: int, bound: float) -> float:
        """Cost of a bead; may return early once the cost reaches ``bound``."""
        k, l = i1 - i0, j1 - j0
        c = prior_cost[(k, l)]
        if use_len:
            c += w_len * _gc_cost(
                fa.length(i0, i1), fb.length(j0, j1), ratio, cfg.length_variance
            )
        if use_lex:
            if k == 0 or l == 0:
                c += w_lex * cfg.skip_cost
            elif c < bound:  # lexical cost is >= 0: skip it when already worse
                sim = _similarity(
                    fa.features(i0, i1), fb.features(j0, j1), cfg.similarity
                )
                c += w_lex * min(log_floor, -math.log(max(sim, 1e-12)))
        return c

    for i in range(m + 1):
        lo, hi = j_range(i)
        for j in range(lo, hi + 1):
            if i == 0 and j == 0:
                continue
            best, arg = INF, None
            for k, l in shapes:
                pi, pj = i - k, j - l
                if pi < 0 or pj < 0:
                    continue
                prev = cost.get((pi, pj))
                if prev is None:
                    continue
                c = prev + bead_cost(pi, i, pj, j, best - prev)
                if c < best:
                    best, arg = c, (pi, pj)
            if arg is not None:
                cost[(i, j)] = best
                back[(i, j)] = arg

    if (m, n) not in cost:  # band too narrow: widen it
        if cfg.band is None:  # pragma: no cover - cannot happen
            raise RuntimeError("alignment failed")
        wider = cfg.band * 2 if cfg.band * 2 < max(m, n) else None
        return align(a, b, AlignConfig(**{**cfg.__dict__, "band": wider}))

    beads: List[Bead] = []
    i, j = m, n
    while (i, j) != (0, 0):
        pi, pj = back[(i, j)]
        beads.append(Bead(pi, i, pj, j))
        i, j = pi, pj
    beads.reverse()
    return beads


def align_lengths(a: Sequence[str], b: Sequence[str], **kwargs) -> List[Bead]:
    """Gale-Church length-based alignment; usable across languages
    (e.g. to align a source document to its reference translation)."""
    return align(a, b, method="length", **kwargs)
