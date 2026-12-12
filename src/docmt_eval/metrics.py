"""Corpus-level metrics computed on aligned segments."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .cache import CacheSpec, ScoreCache, open_cache
from .core import AlignedSegment

__all__ = [
    "MetricResult",
    "compute_metrics",
    "AVAILABLE_METRICS",
    "DEFAULT_METRICS",
    "COMET_WEIGHTS",
    "DEFAULT_COMET_WEIGHT",
    "PRIMARY_METRIC",
    "STRING_METRICS",
    "MT_CONTEXTS",
    "comet_available",
    "quiet_comet_logging",
    "doc_comet_inputs",
    "resolve_metrics",
]

AVAILABLE_METRICS = ("doc-comet", "comet", "bleu", "chrf", "chrf++", "ter")
#: The system-level score: COMET with document context on the aligned segments.
PRIMARY_METRIC = "doc-comet"
#: Complementary metrics that need no model.
STRING_METRICS = ("bleu", "chrf", "ter")
#: Default: Doc-COMET (needs the comet extra and the source) plus string metrics.
DEFAULT_METRICS = (PRIMARY_METRIC,) + STRING_METRICS
DEFAULT_COMET_MODEL = "Unbabel/wmt22-comet-da"
#: Number of preceding aligned segments used as Doc-COMET context.
DEFAULT_DOC_COMET_CONTEXT = 2
#: Where the hypothesis' context comes from: the reference (as in Vernikos et
#: al. 2022), the system output itself, or nothing.
MT_CONTEXTS = ("ref", "hyp", "none")
#: Maximum XLM-R tokens per side (context + segment); context is dropped from
#: the left beyond this, leaving room below COMET's 512-token limit.
DOC_COMET_MAX_TOKENS = 500
#: How segment-level COMET scores are averaged into the system score:
#: weighted by the character length of the reference ("ref", default), of the
#: hypothesis ("hyp"), of both ("mean"), or not at all ("none", COMET's own
#: system score). See the README, "COMET aggregation".
COMET_WEIGHTS = ("ref", "mean", "hyp", "none")
DEFAULT_COMET_WEIGHT = "none"


def _segment_weights(hyps: Sequence[str], refs: Sequence[str], weight: str) -> List[float]:
    """Character-length weights (at least 1, so empty-side segments count)."""
    if weight == "none":
        return [1.0] * len(hyps)
    if weight == "ref":
        w = [len(r) for r in refs]
    elif weight == "hyp":
        w = [len(h) for h in hyps]
    elif weight == "mean":
        w = [(len(h) + len(r)) / 2 for h, r in zip(hyps, refs)]
    else:
        raise ValueError(f"Unknown COMET weighting {weight!r}; choose from {COMET_WEIGHTS}")
    return [max(float(x), 1.0) for x in w]


def _weighted_mean(scores: Sequence[float], weights: Sequence[float]) -> float:
    total = sum(weights)
    return sum(s * w for s, w in zip(scores, weights)) / total if total else 0.0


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


def comet_available() -> bool:
    """True if unbabel-comet can be imported."""
    try:
        import comet  # type: ignore  # noqa: F401
    except Exception:
        return False
    return True


def resolve_metrics(
    metrics: Optional[Sequence[str]], has_source: bool
) -> Tuple[List[str], Optional[str]]:
    """Turn ``metrics=None`` into the default list.

    The default is Doc-COMET plus BLEU, chrF and TER. Doc-COMET is dropped,
    with a reason, if there is no source or the comet extra is not installed.
    Returns the metric list and the reason (or ``None``).
    """
    if metrics is not None:
        return [m.lower() for m in metrics], None
    if not has_source:
        return list(STRING_METRICS), "no source given (--src), so Doc-COMET is skipped"
    if not comet_available():
        return list(STRING_METRICS), (
            "COMET is not installed, so Doc-COMET is skipped: pip install 'docmt-eval[comet]'"
        )
    return list(DEFAULT_METRICS), None


_QUIET = False


def quiet_comet_logging() -> None:
    """Silence the progress bars and log messages of huggingface_hub,
    transformers and PyTorch Lightning while COMET loads and predicts
    ("Fetching 5 files", "Encoder model frozen.", "GPU available ...",
    checkpoint upgrade notices). Changes process-wide settings, so the CLI
    calls it only without ``--verbose``; library users can call it
    themselves."""
    global _QUIET
    _QUIET = True
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _apply_quiet()


def _apply_quiet() -> None:
    # re-applied after COMET is imported: Lightning sets its logger levels on import
    import logging
    import warnings

    for name in ("pytorch_lightning", "lightning", "lightning.pytorch",
                 "lightning_fabric", "lightning.fabric", "comet", "transformers",
                 "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.ERROR)
    for module in ("pytorch_lightning", "lightning", "lightning_fabric", "torch",
                   "transformers", "comet"):
        warnings.filterwarnings("ignore", module=module + r"(\..*)?")
    try:
        from huggingface_hub.utils import disable_progress_bars  # type: ignore

        disable_progress_bars()
    except Exception:
        pass
    try:
        import transformers  # type: ignore

        transformers.logging.set_verbosity_error()
    except Exception:
        pass


def _load_comet(model_name: str):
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
    if _QUIET:
        _apply_quiet()
    model = load_from_checkpoint(download_model(model_name))
    if _QUIET:
        _apply_quiet()
    return model


def _predict_kwargs() -> dict:
    kw = {}
    try:  # COMET forces a "fork" context on Apple MPS, which needs workers > 0
        import torch  # type: ignore

        if torch.backends.mps.is_available():
            kw["num_workers"] = 1
    except Exception:  # pragma: no cover
        pass
    return kw


def _check_comet_inputs(segments, weight: str, name: str) -> None:
    if weight not in COMET_WEIGHTS:
        raise ValueError(f"Unknown COMET weighting {weight!r}; choose from {COMET_WEIGHTS}")
    if any(s.src is None for s in segments):
        raise ValueError(f"{name} needs the source documents (--src / src_docs=...)")


class _LazyModel:
    """Loads the COMET model on first use, so a fully cached run never loads it.

    Doc-COMET needs the model's tokenizer (separator token, token counts for
    trimming the context) and pooling type before it can build its inputs.
    :meth:`context_tools` gets them from the checkpoint's ``hparams.yaml``
    and the encoder's tokenizer alone, without loading the model weights;
    if that fails it falls back to loading the model.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._model = None
        self._tools = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def get(self):
        if self._model is None:
            self._model = _load_comet(self.name)
        return self._model

    def context_tools(self):
        """``(supports_context, tokenizer_or_None)``."""
        if self._tools is not None:
            return self._tools
        if self._model is None:
            try:
                self._tools = self._light_tools()
                return self._tools
            except Exception:
                pass  # e.g. no transformers/yaml, unusual checkpoint layout
        model = self.get()
        ok = getattr(getattr(model, "hparams", None), "pool", None) == "avg" and hasattr(
            model, "enable_context"
        )
        self._tools = (ok, getattr(getattr(model, "encoder", None), "tokenizer", None))
        return self._tools

    def _light_tools(self):
        import yaml  # type: ignore  # installed with unbabel-comet
        from comet import download_model  # type: ignore
        from transformers import AutoTokenizer  # type: ignore

        if _QUIET:
            _apply_quiet()
        ckpt = download_model(self.name)  # cached after the first download
        hparams_file = os.path.join(os.path.dirname(os.path.dirname(ckpt)), "hparams.yaml")
        with open(hparams_file, encoding="utf-8") as f:
            hp = yaml.safe_load(f)
        ok = hp.get("pool") == "avg" and "regression" in str(hp.get("class_identifier", ""))
        tok = AutoTokenizer.from_pretrained(hp["pretrained_model"])
        return ok, tok


def _score_streams(lazy, data_per_ref, hyps, refs, batch_size, gpus, segment_level,
                   weight, name, signature, cache: Optional[ScoreCache], context_mode: bool):
    """Run COMET (or read the cache) on one input list per reference and aggregate."""
    weights = _segment_weights(hyps, refs[0], weight)
    per_ref_scores, per_ref_system, per_ref_unweighted = [], [], []

    def predict(data):
        model = lazy.get()
        if context_mode:
            model.enable_context()  # pool only over the last part (the segment itself)
        try:
            out = model.predict(
                list(data), batch_size=batch_size, gpus=gpus, progress_bar=False,
                **_predict_kwargs()
            )
        finally:
            if context_mode and hasattr(model, "use_context"):
                model.use_context = False
        return [float(x) for x in out.scores]

    # no COMET version in the key, so that shared packs survive COMET releases
    namespace = f"{lazy.name}|context={int(context_mode)}"
    for data in data_per_ref:
        seg = cache.score(namespace, data, predict) if cache is not None else predict(data)
        per_ref_scores.append(seg)
        per_ref_unweighted.append(_weighted_mean(seg, [1.0] * len(seg)))
        per_ref_system.append(_weighted_mean(seg, weights))
    seg_scores = None
    if segment_level:
        seg_scores = [sum(x) / len(x) for x in zip(*per_ref_scores)]
    extra: Dict[str, float] = {}
    if len(refs) > 1:
        extra = {f"ref{k + 1}": v for k, v in enumerate(per_ref_system)}
    if weight != "none":
        extra["unweighted"] = sum(per_ref_unweighted) / len(per_ref_unweighted)
    return MetricResult(
        name=name,
        score=sum(per_ref_system) / len(per_ref_system),
        signature=signature,
        segment_scores=seg_scores,
        extra=extra,
    )


def _comet(lazy, model_name, segments, hyps, refs, batch_size, gpus, segment_level, weight,
           cache=None):
    _check_comet_inputs(segments, weight, "COMET")
    data_per_ref = [
        [{"src": s.src or "", "mt": h, "ref": r} for s, h, r in zip(segments, hyps, ref_stream)]
        for ref_stream in refs
    ]
    sig = f"model:{model_name}|nrefs:{len(refs)}|avg-over-refs|weighting:{weight}"
    return _score_streams(lazy, data_per_ref, hyps, refs, batch_size, gpus, segment_level,
                          weight, "comet", sig, cache, False)


def _token_counter(tok) -> Callable[[str], int]:
    if tok is None:
        return lambda t: max(1, len(t) // 4)
    cache: Dict[str, int] = {}

    def count(text: str) -> int:
        n = cache.get(text)
        if n is None:
            n = len(tok(text, add_special_tokens=False)["input_ids"])
            cache[text] = n
        return n

    return count


def doc_comet_inputs(
    segments: Sequence[AlignedSegment],
    hyps: Sequence[str],
    ref_stream: Sequence[str],
    context: int = DEFAULT_DOC_COMET_CONTEXT,
    mt_context: str = "ref",
    sep: str = "</s>",
    count_tokens: Optional[Callable[[str], int]] = None,
    max_tokens: int = DOC_COMET_MAX_TOKENS,
) -> List[Dict[str, str]]:
    """Build Doc-COMET inputs (Vernikos et al. 2022) for one reference.

    Every aligned segment keeps its own text and gets up to ``context``
    preceding aligned segments *of the same document* as context, joined
    with the tokenizer's separator: the source gets source context, the
    reference gets reference context and the hypothesis gets reference
    context (``mt_context="ref"``, as in the authors' code), its own
    preceding output (``"hyp"``) or none (``"none"``). Empty context parts
    are skipped, and context is dropped from the left so that context plus
    segment stays within ``max_tokens`` per side.
    """
    if mt_context not in MT_CONTEXTS:
        raise ValueError(f"mt_context must be one of {MT_CONTEXTS}")
    count = count_tokens or (lambda t: max(1, len(t) // 4))
    joiner = f" {sep} "

    def build(cur: str, ctx: List[str]) -> str:
        ctx = [c for c in ctx if c]
        while ctx and sum(count(c) + 2 for c in ctx) + count(cur) > max_tokens:
            ctx = ctx[1:]
        return joiner.join(ctx + [cur])

    out = []
    for i, seg in enumerate(segments):
        lo = i
        while lo > 0 and i - lo < context and segments[lo - 1].doc == seg.doc:
            lo -= 1
        prev = range(lo, i)
        src_ctx = [segments[j].src or "" for j in prev]
        ref_ctx = [ref_stream[j] for j in prev]
        if mt_context == "ref":
            mt_ctx = ref_ctx
        elif mt_context == "hyp":
            mt_ctx = [hyps[j] for j in prev]
        else:
            mt_ctx = []
        out.append({
            "src": build(seg.src or "", src_ctx),
            "mt": build(hyps[i], mt_ctx),
            "ref": build(ref_stream[i], ref_ctx),
        })
    return out


def _doc_comet(lazy, model_name, segments, hyps, refs, batch_size, gpus, segment_level,
               weight, context, mt_context, cache=None):
    _check_comet_inputs(segments, weight, "Doc-COMET")
    supports_context, tok = lazy.context_tools()  # no model weights needed for this
    if not supports_context:
        raise ValueError(
            f"Doc-COMET needs a COMET regression model with average pooling "
            f"(e.g. {DEFAULT_COMET_MODEL}); {model_name} is not one"
        )
    sep = getattr(tok, "sep_token", None) or "</s>"
    count = _token_counter(tok)
    data_per_ref = [
        doc_comet_inputs(segments, hyps, ref_stream, context, mt_context, sep, count)
        for ref_stream in refs
    ]
    sig = (f"model:{model_name}|context:{context}|mt-context:{mt_context}|nrefs:{len(refs)}"
           f"|avg-over-refs|weighting:{weight}")
    return _score_streams(lazy, data_per_ref, hyps, refs, batch_size, gpus, segment_level,
                          weight, "doc-comet", sig, cache, True)


def compute_metrics(
    segments: Sequence[AlignedSegment],
    metrics: Optional[Sequence[str]] = None,
    bleu_tokenize: Optional[str] = None,
    lang: Optional[str] = None,
    comet_model: str = DEFAULT_COMET_MODEL,
    comet_batch_size: int = 16,
    comet_gpus: int = 0,
    segment_level: bool = False,
    comet_weighting: str = DEFAULT_COMET_WEIGHT,
    doc_comet_context: int = DEFAULT_DOC_COMET_CONTEXT,
    doc_comet_mt_context: str = "ref",
    comet_cache: CacheSpec = None,
) -> Dict[str, MetricResult]:
    """Score aligned segments with corpus-level metrics.

    :param metrics: any of ``doc-comet``, ``comet``, ``bleu``, ``chrf``,
        ``chrf++``, ``ter``. ``doc-comet`` is COMET-22 with the preceding
        aligned segments as context (Vernikos et al. 2022) and is the
        recommended system-level score.
    :param bleu_tokenize: sacrebleu tokenizer for BLEU (e.g. ``"13a"``,
        ``"zh"``, ``"ja-mecab"``, ``"flores200"``); default chosen by sacrebleu
        from ``lang``.
    :param lang: target language code (used to choose BLEU's tokenizer).
    :param segment_level: also return per-segment scores.
    :param comet_weighting: how COMET segment scores are averaged: ``"none"``
        (default; plain mean, COMET's own system score), ``"ref"`` (weighted by
        reference length in characters), ``"mean"`` or ``"hyp"``.
        Applies to ``comet`` and ``doc-comet``.
    :param doc_comet_context: number of preceding aligned segments (within
        the same document) used as context by ``doc-comet``.
    :param doc_comet_mt_context: context of the hypothesis in ``doc-comet``:
        ``"ref"`` (default, as in the original Doc-COMET), ``"hyp"`` or
        ``"none"``.
    :param comet_cache: SQLite cache for COMET and Doc-COMET segment scores
        (see :mod:`docmt_eval.cache`): ``None`` (default location), a file
        path, a :class:`~docmt_eval.cache.ScoreCache`, or ``False`` (off).
    """
    if metrics is None:
        metrics, _ = resolve_metrics(None, bool(segments) and all(s.src is not None for s in segments))
    unknown = [m for m in metrics if m.lower() not in AVAILABLE_METRICS]
    if unknown:
        raise ValueError(f"Unknown metric(s) {unknown}; choose from {AVAILABLE_METRICS}")
    hyps = [s.hyp for s in segments]
    refs = _ref_streams(segments)
    results: Dict[str, MetricResult] = {}
    lazy = _LazyModel(comet_model)
    cache: Optional[ScoreCache] = None
    metrics = [m.lower() for m in metrics]
    # plain COMET before Doc-COMET: they share one model, and Doc-COMET
    # switches the model to context pooling while it runs
    order = sorted(metrics, key=lambda m: m == "doc-comet")
    for m in order:
        if m in ("comet", "doc-comet"):
            _check_comet_inputs(segments, comet_weighting, "COMET")
            if cache is None and comet_cache is not False:
                cache = open_cache(comet_cache)
        if m == "comet":
            results[m] = _comet(
                lazy, comet_model, segments, hyps, refs, comet_batch_size, comet_gpus,
                segment_level, comet_weighting, cache,
            )
        elif m == "doc-comet":
            results[m] = _doc_comet(
                lazy, comet_model, segments, hyps, refs, comet_batch_size, comet_gpus,
                segment_level, comet_weighting, doc_comet_context, doc_comet_mt_context, cache,
            )
        else:
            results[m] = _sacrebleu(m, segments, hyps, refs, bleu_tokenize, lang, segment_level)
        if m in ("comet", "doc-comet") and cache is not None:
            results[m].extra["cache_hits"] = cache.hits
            if cache.packs:
                results[m].extra["cache_pack_hits"] = cache.pack_hits
            results[m].extra["cache_scored"] = cache.scored
            cache.reset_counts()
    if cache is not None and not isinstance(comet_cache, ScoreCache):
        cache.close()
    return {m: results[m] for m in metrics}  # in the requested order
