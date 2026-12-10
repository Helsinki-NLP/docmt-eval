"""High-level evaluation API."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

from .align import AlignConfig
from .core import AlignedSegment, Aligner, Document, Splitter
from .merge import make_token_counter, merge_segments
from .metrics import (
    DEFAULT_COMET_MODEL,
    DEFAULT_COMET_WEIGHT,
    DEFAULT_METRICS,
    MetricResult,
    compute_metrics,
)

__all__ = ["EvalResult", "evaluate", "evaluate_document"]


@dataclass
class EvalResult:
    scores: Dict[str, MetricResult]
    segments: List[AlignedSegment]
    stats: Dict[str, object] = field(default_factory=dict)

    def __getitem__(self, metric: str) -> float:
        return self.scores[metric].score

    def to_dict(self, with_segments: bool = False) -> dict:
        d: dict = {
            "scores": {k: v.to_dict() for k, v in self.scores.items()},
            "alignment": self.stats,
        }
        if with_segments:
            d["segments"] = [s.to_dict() for s in self.segments]
        return d

    def __str__(self) -> str:
        lines = []
        for name, r in self.scores.items():
            score = f"{r.score:.4f}" if name == "comet" else f"{r.score:.2f}"
            lines.append(f"{name:7s} {score:>8s}   {r.signature}")
        st = self.stats
        lines.append(
            f"aligned {st['segments']} segments from {st['documents']} documents "
            f"({st['hyp_sentences']} hyp / {st['ref_sentences']} ref sentences); "
            f"shapes: {st['shapes']}"
        )
        return "\n".join(lines)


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
    metrics: Sequence[str] = DEFAULT_METRICS,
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
    :param comet_weighting: averaging of COMET segment scores: ``"ref"`` (default,
        weighted by reference length), ``"mean"``, ``"hyp"`` or ``"none"``.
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
        segment_level=segment_level,
    )
    return EvalResult(scores, segments, _stats(segments, len(hyp_docs)))


def evaluate_document(
    hyp: Document,
    refs: Union[Document, Sequence[Document]],
    src: Optional[Document] = None,
    metrics: Sequence[str] = DEFAULT_METRICS,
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
