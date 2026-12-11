"""docmt-eval: evaluate document- and paragraph-level machine translation with
sentence-level metrics after automatic post-hoc sentence alignment."""

from .align import AlignConfig, Bead, align, align_lengths
from .cache import ScoreCache
from .core import AlignedSegment, Aligner
from .evaluate import EvalResult, evaluate, evaluate_document
from .merge import merge_segments
from .metrics import compute_metrics
from .segment import join_sentences, split_sentences

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("docmt-eval")
except Exception:  # pragma: no cover - not installed
    __version__ = "0.0.0"

__all__ = [
    "AlignConfig",
    "AlignedSegment",
    "Aligner",
    "Bead",
    "EvalResult",
    "ScoreCache",
    "align",
    "align_lengths",
    "compute_metrics",
    "evaluate",
    "evaluate_document",
    "join_sentences",
    "merge_segments",
    "split_sentences",
    "__version__",
]
