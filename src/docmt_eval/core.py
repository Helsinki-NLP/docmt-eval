"""Align system output, references and (optionally) source of whole documents
into a common segmentation that sentence-level metrics can score."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple, Union

from .align import AlignConfig, Bead, align
from .segment import join_sentences, split_sentences

__all__ = ["AlignedSegment", "Aligner", "Document"]

#: A document is either raw text (split into sentences by the aligner) or a
#: list of lines/paragraphs (each one is split as well unless splitting is off).
Document = Union[str, Sequence[str]]
Splitter = Union[str, Callable[[str], List[str]]]


@dataclass
class AlignedSegment:
    """One evaluation segment after alignment."""

    doc: int
    hyp: str
    refs: List[str]
    src: Optional[str] = None
    #: sentence indices (within the document) on each side
    hyp_ids: List[int] = field(default_factory=list)
    ref_ids: List[List[int]] = field(default_factory=list)
    src_ids: Optional[List[int]] = None

    @property
    def shape(self) -> str:
        """``"<#hyp sentences>-<#sentences of the first reference>"``."""
        return f"{len(self.hyp_ids)}-{len(self.ref_ids[0]) if self.ref_ids else 0}"

    def to_dict(self) -> dict:
        d = {
            "doc": self.doc,
            "shape": self.shape,
            "hyp": self.hyp,
            "refs": self.refs,
            "hyp_ids": self.hyp_ids,
            "ref_ids": self.ref_ids,
        }
        if self.src is not None:
            d["src"] = self.src
            d["src_ids"] = self.src_ids
        return d


def _sentences(
    doc: Document, splitter: Splitter, lang: Optional[str], newlines: str = "split"
) -> List[str]:
    if isinstance(doc, str):
        return split_sentences(doc, splitter, lang, newlines)
    out: List[str] = []
    for unit in doc:
        out.extend(split_sentences(unit, splitter, lang, newlines))
    return out


def _merge_on_pivot(
    n_pivot: int, bead_sets: Sequence[List[Bead]]
) -> Tuple[List[Tuple[int, int]], List[List[List[int]]]]:
    """Build the coarsest common segmentation of a pivot text.

    Each bead set aligns some text T_k (``a`` side) to the pivot (``b`` side).
    A cut between pivot sentences is kept only if every alignment has a bead
    boundary there. Returns the pivot units as (start, end) and, for every
    text, the list of its sentence indices that fall into each unit.
    """
    if n_pivot == 0:
        units = [(0, 0)]
        assigned = [[[i for b in beads for i in b.a_range]] for beads in bead_sets]
        return units, assigned

    cuts = set(range(1, n_pivot))
    for beads in bead_sets:
        starts = {b.b_start for b in beads if b.b_end > b.b_start}
        cuts &= starts
    bounds = [0] + sorted(cuts) + [n_pivot]
    units = list(zip(bounds[:-1], bounds[1:]))

    import bisect

    unit_starts = [u[0] for u in units]

    def unit_of(pivot_idx: int) -> int:
        return bisect.bisect_right(unit_starts, pivot_idx) - 1

    assigned: List[List[List[int]]] = []
    for beads in bead_sets:
        per_unit: List[List[int]] = [[] for _ in units]
        for b in beads:
            if b.b_end > b.b_start:
                u = unit_of(b.b_start)
            else:  # 1-0 bead: attach to the unit of the preceding pivot sentence
                u = unit_of(max(b.b_start - 1, 0))
            per_unit[u].extend(b.a_range)
        assigned.append(per_unit)
    return units, assigned


class Aligner:
    """Aligns documents of system output to one or more references.

    The first reference is the *pivot*: the hypothesis and every further
    reference are aligned to it, and the resulting segmentations are merged
    so that each segment has the same extent in all texts. The source (if
    given) is mapped onto the pivot as well: if it has as many sentences as
    the pivot reference they are assumed to be parallel, otherwise they are
    aligned with the length-based (language-independent) method.

    :param config: alignment settings for hypothesis-reference alignment.
    :param splitter: sentence splitter for the hypothesis (see
        :func:`docmt_eval.segment.split_sentences`).
    :param ref_splitter: sentence splitter for references and source. The
        default ``"line"`` keeps one sentence per line, the usual format of
        MT test sets.
    :param lang: target language code, passed to the splitter.
    :param src_lang: source language code, passed to the splitter.
    :param newlines: line breaks inside a document or paragraph are sentence
        boundaries (``"split"``, default) or plain spaces (``"join"``).
    """

    def __init__(
        self,
        config: Optional[AlignConfig] = None,
        splitter: Splitter = "regex",
        ref_splitter: Splitter = "line",
        src_splitter: Optional[Splitter] = None,
        lang: Optional[str] = None,
        src_lang: Optional[str] = None,
        newlines: str = "split",
    ) -> None:
        self.config = config or AlignConfig()
        self.splitter = splitter
        self.ref_splitter = ref_splitter
        self.src_splitter = src_splitter if src_splitter is not None else ref_splitter
        self.lang = lang
        self.src_lang = src_lang
        self.newlines = newlines

    def align_document(
        self,
        hyp: Document,
        refs: Sequence[Document],
        src: Optional[Document] = None,
        doc_id: int = 0,
    ) -> List[AlignedSegment]:
        """Align one document; ``refs`` holds one entry per reference."""
        if not refs:
            raise ValueError("At least one reference is required")
        hyp_s = _sentences(hyp, self.splitter, self.lang, self.newlines)
        ref_s = [_sentences(r, self.ref_splitter, self.lang, self.newlines) for r in refs]
        pivot = ref_s[0]

        bead_sets = [align(hyp_s, pivot, self.config)]
        for other in ref_s[1:]:
            bead_sets.append(align(other, pivot, self.config))
        src_s: Optional[List[str]] = None
        if src is not None:
            src_s = _sentences(src, self.src_splitter, self.src_lang, self.newlines)
            if len(src_s) == len(pivot):
                bead_sets.append([Bead(i, i + 1, i, i + 1) for i in range(len(pivot))])
            else:
                bead_sets.append(
                    align(src_s, pivot, self.config, method="length", band=self.config.band)
                )

        units, assigned = _merge_on_pivot(len(pivot), bead_sets)
        n_refs = len(ref_s)
        segments: List[AlignedSegment] = []
        for u, (p0, p1) in enumerate(units):
            hyp_ids = assigned[0][u]
            ref_ids = [list(range(p0, p1))] + [assigned[k][u] for k in range(1, n_refs)]
            seg = AlignedSegment(
                doc=doc_id,
                hyp=join_sentences([hyp_s[i] for i in hyp_ids]),
                refs=[join_sentences([ref_s[k][i] for i in ids]) for k, ids in enumerate(ref_ids)],
                hyp_ids=hyp_ids,
                ref_ids=ref_ids,
            )
            if src_s is not None:
                seg.src_ids = assigned[n_refs][u]
                seg.src = join_sentences([src_s[i] for i in seg.src_ids])
            segments.append(seg)
        return segments

    def align_corpus(
        self,
        hyp_docs: Sequence[Document],
        ref_docs: Sequence[Sequence[Document]],
        src_docs: Optional[Sequence[Document]] = None,
    ) -> List[AlignedSegment]:
        """Align a corpus.

        :param hyp_docs: one entry per document.
        :param ref_docs: one list of documents per reference (sacrebleu
            convention), each as long as ``hyp_docs``.
        :param src_docs: optional source documents.
        """
        for k, refs in enumerate(ref_docs):
            if len(refs) != len(hyp_docs):
                raise ValueError(
                    f"Reference {k + 1} has {len(refs)} documents, "
                    f"the system output has {len(hyp_docs)}"
                )
        if src_docs is not None and len(src_docs) != len(hyp_docs):
            raise ValueError(
                f"Source has {len(src_docs)} documents, the system output has {len(hyp_docs)}"
            )
        segments: List[AlignedSegment] = []
        for d, hyp in enumerate(hyp_docs):
            refs = [r[d] for r in ref_docs]
            src = src_docs[d] if src_docs is not None else None
            segments.extend(self.align_document(hyp, refs, src, doc_id=d))
        return segments
