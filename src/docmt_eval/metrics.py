"""Corpus-level metrics computed on aligned segments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .core import AlignedSegment

__all__ = ["MetricResult", "compute_metrics", "AVAILABLE_METRICS", "DEFAULT_METRICS"]

AVAILABLE_METRICS = ("bleu", "chrf", "chrf++", "ter", "comet")
DEFAULT_METRICS = ("bleu", "chrf", "ter")
DEFAULT_COMET_MODEL = "Unbabel/wmt22-comet-da"


@dataclass
class MetricResult:
    name: str
    score: float
    signature: str = ""
    #: optional per-segment scores, aligned with the segments
    segment_scores: Optional[List[float]] = None
    extra: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {"name": self.name, "score": self.score, "signature": self.signature}
        if self.extra:
            d.update(self.extra)
        return d


def _ref_streams(segments: Sequence[AlignedSegment]) -> List[List[str]]:
    n_refs = len(segments[0].refs) if segments else 1
    return [[s.refs[k] for s in segments] for k in range(n_refs)]


def _sacrebleu(name: str, segments, hyps, refs, bleu_tokenize, lang, segment_level):
    from sacrebleu.metrics import BLEU, CHRF, TER

    if name == "bleu":
        kw = {"tokenize": bleu_tokenize} if bleu_tokenize else {}
        if lang and not bleu_tokenize:
            kw["trg_lang"] = lang
        metric = BLEU(**kw)
        seg_metric = BLEU(effective_order=True, **kw) if segment_level else None
    elif name in ("chrf", "chrf++"):
        metric = CHRF(word_order=2 if name == "chrf++" else 0)
        seg_metric = metric if segment_level else None
    elif name == "ter":
        metric = TER()
        seg_metric = metric if segment_level else None
    else:  # pragma: no cover
        raise ValueError(name)
    res = metric.corpus_score(hyps, refs)
    seg_scores = None
    if seg_metric is not None:
        seg_scores = [
            seg_metric.sentence_score(h, [r[i] for r in refs]).score
            for i, h in enumerate(hyps)
        ]
    extra = {}
    if name == "bleu":
        extra = {"bp": res.bp, "sys_len": res.sys_len, "ref_len": res.ref_len}
    return MetricResult(
        name=name,
        score=res.score,
        signature=str(metric.get_signature()),
        segment_scores=seg_scores,
        extra=extra,
    )


def _comet(segments, hyps, refs, model_name, batch_size, gpus, segment_level):
    try:
        from comet import download_model, load_from_checkpoint  # type: ignore
    except ImportError as e:
        if getattr(e, "name", None) == "comet":
            raise ImportError(
                "COMET needs the optional dependency: pip install 'docmt-eval[comet]'"
            ) from e
        hint = ""
        if getattr(e, "name", None) == "pkg_resources":
            hint = (
                " (setuptools>=81 removed pkg_resources, which the torchmetrics "
                "version used by COMET still imports: pip install 'setuptools<81')"
            )
        raise ImportError(f"COMET is installed but failed to import: {e}{hint}") from e
    if any(s.src is None for s in segments):
        raise ValueError("COMET needs the source documents (--source / src_docs=...)")
    model = load_from_checkpoint(download_model(model_name))
    predict_kw = {}
    try:  # COMET forces a "fork" context on Apple MPS, which needs workers > 0
        import torch  # type: ignore

        if torch.backends.mps.is_available():
            predict_kw["num_workers"] = 1
    except Exception:  # pragma: no cover
        pass
    per_ref_scores = []
    per_ref_system = []
    for ref_stream in refs:
        data = [
            {"src": s.src or "", "mt": h, "ref": r}
            for s, h, r in zip(segments, hyps, ref_stream)
        ]
        out = model.predict(
            data, batch_size=batch_size, gpus=gpus, progress_bar=False, **predict_kw
        )
        per_ref_scores.append(list(out.scores))
        per_ref_system.append(float(out.system_score))
    seg_scores = None
    if segment_level:
        seg_scores = [sum(x) / len(x) for x in zip(*per_ref_scores)]
    extra = {}
    if len(refs) > 1:
        extra = {f"ref{k + 1}": v for k, v in enumerate(per_ref_system)}
    return MetricResult(
        name="comet",
        score=sum(per_ref_system) / len(per_ref_system),
        signature=f"model:{model_name}|nrefs:{len(refs)}|avg-over-refs",
        segment_scores=seg_scores,
        extra=extra,
    )


def compute_metrics(
    segments: Sequence[AlignedSegment],
    metrics: Sequence[str] = DEFAULT_METRICS,
    bleu_tokenize: Optional[str] = None,
    lang: Optional[str] = None,
    comet_model: str = DEFAULT_COMET_MODEL,
    comet_batch_size: int = 16,
    comet_gpus: int = 0,
    segment_level: bool = False,
) -> Dict[str, MetricResult]:
    """Score aligned segments with corpus-level metrics.

    :param metrics: any of ``bleu``, ``chrf``, ``chrf++``, ``ter``, ``comet``.
    :param bleu_tokenize: sacrebleu tokenizer for BLEU (e.g. ``"13a"``,
        ``"zh"``, ``"ja-mecab"``, ``"flores200"``); default chosen by sacrebleu
        from ``lang``.
    :param lang: target language code (used to choose BLEU's tokenizer).
    :param segment_level: also return per-segment scores.
    """
    unknown = [m for m in metrics if m.lower() not in AVAILABLE_METRICS]
    if unknown:
        raise ValueError(f"Unknown metric(s) {unknown}; choose from {AVAILABLE_METRICS}")
    hyps = [s.hyp for s in segments]
    refs = _ref_streams(segments)
    results: Dict[str, MetricResult] = {}
    for m in metrics:
        m = m.lower()
        if m == "comet":
            results[m] = _comet(
                segments, hyps, refs, comet_model, comet_batch_size, comet_gpus, segment_level
            )
        else:
            results[m] = _sacrebleu(m, segments, hyps, refs, bleu_tokenize, lang, segment_level)
    return results
