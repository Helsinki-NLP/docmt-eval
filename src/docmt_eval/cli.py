"""Command-line interface: ``docmt-eval``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .align import AlignConfig
from .evaluate import EvalResult, evaluate
from .io import DOC_SEPARATORS, read_documents, read_jsonl, read_jsonl_documents
from .merge import MERGE_TOKENIZERS
from .metrics import (
    AVAILABLE_METRICS,
    COMET_WEIGHTS,
    DEFAULT_COMET_MODEL,
    DEFAULT_COMET_WEIGHT,
    DEFAULT_METRICS,
)
from .segment import NEWLINE_MODES, SPLITTERS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="docmt-eval",
        description=(
            "Evaluate document- or paragraph-level machine translation: the system "
            "output is split into sentences, aligned to the reference sentences, and "
            "scored with standard sentence-level metrics on the aligned segments."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    io = p.add_argument_group("input")
    io.add_argument("-s", "--system", "--hyp", dest="hyp", default="-",
                    help="system output file ('-' for stdin)")
    io.add_argument("-r", "--ref", dest="refs", action="append", default=[],
                    help="reference file; repeat for multiple references")
    io.add_argument("--src", "--source", dest="src", help="source file (needed for COMET)")
    io.add_argument("--jsonl", help="read hyp/ref(s)/src from one JSON lines file instead "
                    "(one document per line with keys hyp, ref or refs, src)")
    io.add_argument("--input-format", choices=("auto", "text", "jsonl"), default="auto",
                    help="format of -s/-r/--src files; jsonl: one document per line as a JSON "
                    "string, list of strings, or object with a text/hyp/ref/src field; auto: "
                    "jsonl for *.jsonl and *.json files, text otherwise")
    io.add_argument("--unescape", action=argparse.BooleanOptionalAction, default=True,
                    help="in text files, read the escape sequence \\n as a line break "
                    "(and \\t as tab, \\\\ as backslash); --no-unescape keeps them as "
                    "literal characters")
    io.add_argument("--doc-sep", choices=DOC_SEPARATORS, default="blank",
                    help="how documents are delimited in text files: blank lines, every "
                    "line (paragraph-level, line-parallel files) or none (whole file)")

    seg = p.add_argument_group("sentence splitting")
    splitters = sorted(SPLITTERS)
    seg.add_argument("--hyp-split", choices=splitters, default="regex",
                     help="sentence splitter for the system output")
    seg.add_argument("--ref-split", choices=splitters, default="line",
                     help="sentence splitter for references (default: one sentence per line)")
    seg.add_argument("--src-split", choices=splitters, default=None,
                     help="sentence splitter for the source (default: same as --ref-split)")
    seg.add_argument("--newlines", choices=NEWLINE_MODES, default="split",
                     help="line breaks inside a document/paragraph (from JSON or \\n in text files): "
                     "split = sentence boundary, the splitter runs on each line; "
                     "join = treat as a space before sentence splitting")
    seg.add_argument("-l", "--lang", help="target language code (splitter, BLEU tokenizer)")
    seg.add_argument("--src-lang", help="source language code (splitter)")

    al = p.add_argument_group("alignment")
    al.add_argument("-a", "--align", dest="method", default="combined",
                    choices=("combined", "length", "lexical"), help="alignment cost model")
    al.add_argument("--similarity", choices=("chrf", "bleu"), default="chrf",
                    help="lexical similarity (character n-gram F-score or sentence BLEU)")
    al.add_argument("--length-weight", type=float, default=AlignConfig.length_weight,
                    help="weight of the length cost in combined mode")
    al.add_argument("--max-merge", type=int, default=AlignConfig.max_merge,
                    help="allow k-1 and 1-k beads up to this k")
    al.add_argument("--merge-tokens", type=int, default=0, metavar="N",
                    help="merge consecutive aligned segments of a document while the longest "
                    "side stays within N tokens (default 0: no merging; ~64 helps document-level "
                    "COMET a little on long documents, see README)")
    al.add_argument("--merge-tokenizer", choices=MERGE_TOKENIZERS, default="approx",
                    help="token counting for --merge-tokens: approx (no dependencies) or xlmr "
                    "(COMET's XLM-R tokenizer, needs transformers)")
    al.add_argument("--band", type=int, default=AlignConfig.band,
                    help="search band around the diagonal in sentences (0: full search)")

    me = p.add_argument_group("metrics")
    me.add_argument("-m", "--metrics", nargs="+", default=list(DEFAULT_METRICS),
                    choices=AVAILABLE_METRICS, metavar="METRIC",
                    help=f"metrics to compute: {', '.join(AVAILABLE_METRICS)}")
    me.add_argument("--tokenize", help="sacrebleu tokenizer for BLEU (e.g. 13a, zh, ja-mecab)")
    me.add_argument("--comet-model", default=DEFAULT_COMET_MODEL, help="COMET model")
    me.add_argument("--batch-size", type=int, default=16, help="COMET batch size")
    me.add_argument("--gpus", type=int, default=0, help="GPUs for COMET")
    me.add_argument("--comet-weighting", choices=COMET_WEIGHTS, default=DEFAULT_COMET_WEIGHT,
                    help="average COMET segment scores weighted by the character length "
                    "of the reference (default), the mean of hypothesis and reference, "
                    "the hypothesis, or unweighted (none)")

    out = p.add_argument_group("output")
    out.add_argument("--json", action="store_true", help="print results as JSON")
    out.add_argument("-o", "--output-aligned",
                     help="write aligned segments to this file (.jsonl for JSON lines with "
                     "segment scores, anything else for TSV: doc, shape, hyp, refs..., src)")
    out.add_argument("--align-only", action="store_true",
                     help="only align (write segments to --output-aligned or stdout as TSV)")
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _load(args):
    if args.jsonl:
        return read_jsonl(args.jsonl)
    if not args.refs:
        raise SystemExit("docmt-eval: error: at least one reference (-r) or --jsonl is required")
    def read(path, keys):
        fmt = args.input_format
        if fmt == "auto":
            fmt = "jsonl" if path.endswith((".jsonl", ".json")) else "text"
        source = sys.stdin if path == "-" else path
        if fmt == "jsonl":
            return read_jsonl_documents(source, keys)
        return read_documents(source, args.doc_sep, unescape_newlines=args.unescape)

    hyp = read(args.hyp, ("hyp", "mt", "translation", "text"))
    refs = [read(r, ("ref", "reference", "text")) for r in args.refs]
    src = read(args.src, ("src", "source", "text")) if args.src else None
    return hyp, refs, src


def _tsv(text: Optional[str]) -> str:
    return (
        (text or "").replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")
    )


def write_segments(result: EvalResult, path: Optional[str]) -> None:
    f = sys.stdout if path in (None, "-") else open(path, "w", encoding="utf-8")
    try:
        if path and path.endswith(".jsonl"):
            for i, seg in enumerate(result.segments):
                d = seg.to_dict()
                seg_scores = {
                    k: v.segment_scores[i]
                    for k, v in result.scores.items()
                    if v.segment_scores is not None
                }
                if seg_scores:
                    d["scores"] = seg_scores
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        else:
            for seg in result.segments:
                cols = [str(seg.doc), seg.shape, _tsv(seg.hyp)] + [_tsv(r) for r in seg.refs]
                if seg.src is not None:
                    cols.append(_tsv(seg.src))
                f.write("\t".join(cols) + "\n")
    finally:
        if f is not sys.stdout:
            f.close()


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    hyp, refs, src = _load(args)
    metrics = [] if args.align_only else args.metrics
    if "comet" in metrics and src is None:
        raise SystemExit("docmt-eval: error: COMET needs the source (--src)")
    result = evaluate(
        hyp, refs, src, metrics,
        splitter=args.hyp_split,
        ref_splitter=args.ref_split,
        src_splitter=args.src_split,
        lang=args.lang,
        src_lang=args.src_lang,
        newlines=args.newlines,
        bleu_tokenize=args.tokenize,
        comet_model=args.comet_model,
        comet_batch_size=args.batch_size,
        comet_gpus=args.gpus,
        comet_weighting=args.comet_weighting,
        merge_tokens=args.merge_tokens or None,
        merge_tokenizer=args.merge_tokenizer,
        segment_level=bool(args.output_aligned and args.output_aligned.endswith(".jsonl")),
        method=args.method,
        similarity=args.similarity,
        length_weight=args.length_weight,
        max_merge=args.max_merge,
        band=args.band or None,
    )
    if args.align_only:
        write_segments(result, args.output_aligned)
        if args.output_aligned and args.output_aligned != "-":
            print(json.dumps(result.stats), file=sys.stderr)
        return 0
    if args.output_aligned:
        write_segments(result, args.output_aligned)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(result)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
