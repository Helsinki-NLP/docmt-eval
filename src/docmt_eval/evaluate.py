"""High-level evaluation API."""

from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

from .align import AlignConfig
from .cache import CacheSpec
from .core import AlignedSegment, Aligner, Document, Splitter
from .merge import make_token_counter, merge_segments
from .metrics import (
    DEFAULT_COMET_MODEL,
    DEFAULT_COMET_WEIGHT,
    DEFAULT_DOC_COMET_CONTEXT,
    PRIMARY_METRIC,
    MetricResult,
    compute_metrics,
    resolve_metrics,
)

__all__ = ["EvalResult", "evaluate", "evaluate_document"]


@dataclass
class EvalResult:
    scores: Dict[str, MetricResult]
    segments: List[AlignedSegment]
    stats: Dict[str, object] = field(default_factory=dict)
    #: e.g. why Doc-COMET was skipped when the default metrics were requested
    notes: List[str] = field(default_factory=list)

    def __getitem__(self, metric: str) -> float:
        return self.scores[metric].score

    @property
    def primary(self) -> Optional[str]:
        """The metric reported as the system score: Doc-COMET if it was
        computed, otherwise plain COMET, otherwise ``None`` (string metrics
        are complementary and none of them is singled out)."""
        for m in (PRIMARY_METRIC, "comet"):
            if m in self.scores:
                return m
        return None

    @property
    def system_score(self) -> Optional[float]:
        m = self.primary
        return self.scores[m].score if m else None

    def to_dict(self, with_segments: bool = False) -> dict:
        d: dict = {
            "system_score": {"metric": self.primary, "score": self.system_score},
            "scores": {k: v.to_dict() for k, v in self.scores.items()},
            "alignment": self.stats,
        }
        if self.notes:
            d["notes"] = self.notes
        if with_segments:
            d["segments"] = [s.to_dict() for s in self.segments]
        return d

    def format(self, verbose: bool = False) -> str:
        """Human-readable summary: one line per metric, any notes, and the
        alignment size. ``verbose`` adds the metric signatures (sacrebleu
        settings, COMET model), marks the system score, shows the COMET cache
        line and the alignment shapes."""
        lines = []
        primary = self.primary
        mark_primary = verbose and primary is not None and len(self.scores) > 1
        for name, r in self.scores.items():
            score = f"{r.score:.4f}" if name in ("comet", "doc-comet") else f"{r.score:.2f}"
            if verbose:
                mark = "*" if mark_primary and name == primary else ""
                lines.append(f"{name + mark:10s} {score:>8s}   {r.signature}")
            else:
                lines.append(f"{name:10s} {score:>8s}")
        if mark_primary:
            lines.append(f"* system score ({primary}); the other metrics are complementary")
        if verbose:
            cached = [
                f"{name} {int(r.extra['cache_hits'])} cached"
                + (f" ({int(r.extra['cache_pack_hits'])} from packs)"
                   if "cache_pack_hits" in r.extra else "")
                + f", {int(r.extra.get('cache_scored', 0))} scored"
                for name, r in self.scores.items()
                if "cache_hits" in r.extra
            ]
            if cached:
                where = self.stats.get("comet_cache")
                lines.append("COMET cache: " + "; ".join(cached)
                             + (f"  [{where}]" if where else ""))
        for note in self.notes:
            lines.append(f"note: {note}")
        st = self.stats
        line = (f"aligned {st['segments']} segments from {st['documents']} documents "
                f"({st['hyp_sentences']} hyp / {st['ref_sentences']} ref sentences)")
        if verbose:
            line += f"; shapes: {st['shapes']}"
        lines.append(line)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format(verbose=False)


def _stats(segments: Sequence[AlignedSegment], n_docs: int) -> Dict[str, object]:
    shapes = Counter(s.shape for s in segments)
    return {
        "documents": n_docs,
        "segments": len(segments),
        "hyp_sentences": sum(len(s.hyp_ids) for s in segments),
        "ref_sentences": sum(len(s.ref_ids[0]) for s in segments),
        "unaligned_hyp_segments": sum(1 for s in segments if s.hyp_ids and not s.ref_ids[0]),
        "empty_hyp_segments": sum(1 for s in segments if not s.hyp_ids),
        "shapes": dict(shapes.most_common()),
    }


def evaluate(
    hyp_docs: Sequence[Document],
    ref_docs: Sequence[Sequence[Document]],
    src_docs: Optional[Sequence[Document]] = None,
    metrics: Optional[Sequence[str]] = None,
    *,
    align_config: Optional[AlignConfig] = None,
    splitter: Splitter = "regex",
    ref_splitter: Splitter = "line",
    src_splitter: Optional[Splitter] = None,
    lang: Optional[str] = None,
    src_lang: Optional[str] = None,
    newlines: str = "split",
    bleu_tokenize: Optional[str] = None,
    comet_model: str = DEFAULT_COMET_MODEL,
    comet_batch_size: int = 16,
    comet_gpus: int = 0,
    comet_weighting: str = DEFAULT_COMET_WEIGHT,
    doc_comet_context: int = DEFAULT_DOC_COMET_CONTEXT,
    doc_comet_mt_context: str = "ref",
    comet_cache: "CacheSpec" = None,
    segment_level: bool = False,
    merge_tokens: Optional[int] = None,
    merge_tokenizer: str = "approx",
    **align_kwargs,
) -> EvalResult:
    """Align system output to the reference(s) and score it.

    :param hyp_docs: system output, one entry per document; an entry is
        either a string or a list of paragraphs/lines.
    :param ref_docs: one list of documents per reference, e.g.
        ``[ref_a_docs]`` or ``[ref_a_docs, ref_b_docs]``.
    :param src_docs: source documents (needed for COMET).
    :param newlines: ``"split"`` (default): line breaks inside a document are
        sentence boundaries; ``"join"``: they are treated as spaces.
    :param metrics: metric names, see :data:`docmt_eval.metrics.AVAILABLE_METRICS`.
        Default (``None``): Doc-COMET as the system score plus BLEU, chrF and
        TER; Doc-COMET is skipped with a warning (and a note in the result)
        if there is no source or the comet extra is not installed.
    :param doc_comet_context: preceding aligned segments used as context by
        ``doc-comet`` (default 2).
    :param doc_comet_mt_context: context of the hypothesis in ``doc-comet``:
        ``"ref"`` (default, as in Vernikos et al. 2022), ``"hyp"`` or ``"none"``.
    :param comet_cache: SQLite cache of COMET/Doc-COMET segment scores:
        ``None`` (default file, see :mod:`docmt_eval.cache`), a path, or
        ``False`` to switch caching off.
    :param comet_weighting: averaging of COMET segment scores: ``"none"``
        (default, plain mean), ``"ref"`` (weighted by reference length),
        ``"mean"`` or ``"hyp"``.
    :param merge_tokens: if set, merge consecutive aligned segments of a
        document while the longest side stays within this many tokens (see
        :func:`docmt_eval.merge.merge_segments`); default: no merging.
    :param merge_tokenizer: token counting for ``merge_tokens``: ``"approx"``
        (default, no dependencies) or ``"xlmr"`` (COMET's tokenizer).
    :param align_kwargs: overrides for :class:`~docmt_eval.align.AlignConfig`,
        e.g. ``method="length"``.

    Example::

        >>> from docmt_eval import evaluate
        >>> res = evaluate(["The cat sat. It was happy."],
        ...                [[["The cat sat down.", "It was very happy."]]])
        >>> round(res["chrf"], 1) > 50
        True
    """
    metrics, note = resolve_metrics(metrics, src_docs is not None)
    notes = []
    if note:
        warnings.warn(note, stacklevel=2)
        notes.append(note)
    cfg = align_config or AlignConfig()
    if align_kwargs:
        cfg = AlignConfig(**{**cfg.__dict__, **align_kwargs})
    aligner = Aligner(cfg, splitter, ref_splitter, src_splitter, lang, src_lang, newlines)
    segments = aligner.align_corpus(hyp_docs, ref_docs, src_docs)
    if merge_tokens:
        segments = merge_segments(segments, merge_tokens, make_token_counter(merge_tokenizer))
    scores = compute_metrics(
        segments,
        metrics,
        bleu_tokenize=bleu_tokenize,
        lang=lang,
        comet_model=comet_model,
        comet_batch_size=comet_batch_size,
        comet_gpus=comet_gpus,
        comet_weighting=comet_weighting,
        doc_comet_context=doc_comet_context,
        doc_comet_mt_context=doc_comet_mt_context,
        comet_cache=comet_cache,
        segment_level=segment_level,
    )
    stats = _stats(segments, len(hyp_docs))
    if any(m in scores for m in ("comet", "doc-comet")):
        stats["comet_cache"] = _cache_location(comet_cache)
    return EvalResult(scores, segments, stats, notes)


def _cache_location(spec) -> str:
    from .cache import ScoreCache, default_cache_path

    if spec is False:
        return "off"
    if isinstance(spec, ScoreCache):
        return spec.path
    if spec is None or spec is True:
        return default_cache_path()
    return str(spec)


def evaluate_document(
    hyp: Document,
    refs: Union[Document, Sequence[Document]],
    src: Optional[Document] = None,
    metrics: Optional[Sequence[str]] = None,
    **kwargs,
) -> EvalResult:
    """Evaluate a single document.

    ``refs`` is one reference (a string or a list of sentences) or, for
    multiple references, a list of such documents. Since a list of strings is
    ambiguous, pass multiple references as a tuple or list of lists, e.g.
    ``refs=[ref_a_sentences, ref_b_sentences]``. A reference given as one
    string is sentence-split like the hypothesis; a list is taken as one
    sentence per entry.
    """
    if isinstance(refs, str) or (refs and all(isinstance(r, str) for r in refs)):
        refs_list = [refs]
    else:
        refs_list = list(refs)  # type: ignore[arg-type]
    if "ref_splitter" not in kwargs and any(isinstance(r, str) for r in refs_list):
        kwargs["ref_splitter"] = kwargs.get("splitter", "regex")  # raw text: split it
    return evaluate(
        [hyp],
        [[r] for r in refs_list],
        [src] if src is not None else None,
        metrics,
        **kwargs,
    )
