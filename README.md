# docmt-eval

Evaluate **document-level** and **paragraph-level** machine translation with
standard **sentence-level metrics** (BLEU, chrF, chrF++, TER, COMET).

MT systems that translate whole paragraphs or documents do not preserve the
sentence segmentation of the reference: they merge, split, drop or add
sentences. `docmt-eval` therefore

1. splits the system output into sentences,
2. aligns those sentences monotonically to the reference sentences
   (allowing 1-1, 1-0, 0-1, 2-1, 1-2, 2-2, 3-1, 1-3 links), and
3. scores the aligned segments with the usual metrics
   ([sacrebleu](https://github.com/mjpost/sacrebleu) for BLEU/chrF/TER,
   [COMET](https://github.com/Unbabel/COMET) optionally).

The alignment will not be perfect, but it is accurate enough for this
intermediate step: system output and reference are in the same language, so
surface overlap is a strong signal, and an occasional misalignment only moves
words between neighbouring segments.

## Installation

```bash
pip install docmt-eval            # BLEU, chrF, chrF++, TER
pip install "docmt-eval[comet]"   # + COMET (pulls in PyTorch)
pip install "docmt-eval[pysbd]"   # + pySBD sentence splitter
```

## Command line

```bash
# Reference: one sentence per line, documents separated by blank lines.
# System output: one paragraph (or whole document) per line, same documents.
docmt-eval -s system.txt -r ref.txt

# Two references, COMET (needs the source), language-aware BLEU tokenisation
docmt-eval -s system.txt -r ref_a.txt -r ref_b.txt --src source.txt \
           -l de -m bleu chrf ter comet

# Paragraph-level: line i of the output is the translation of paragraph i;
# the reference has the same paragraphs, one per line, and is split too.
docmt-eval -s system.txt -r ref.txt --doc-sep line --ref-split regex

# Inspect the alignment (TSV: doc, shape, hyp, ref(s), src)
docmt-eval -s system.txt -r ref.txt --align-only > aligned.tsv
# ... or write it with per-segment scores while evaluating
docmt-eval -s system.txt -r ref.txt -o aligned.jsonl --json
```

Output:

```
bleu       34.12   nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
chrf       61.03   nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0
ter        52.70   nrefs:1|case:lc|tok:tercom|norm:no|punct:yes|asian:no|version:2.6.0
aligned 812 segments from 12 documents (861 hyp / 830 ref sentences); shapes: {'1-1': 771, '2-1': 22, ...}
```

### Input formats

Text files (default for every file not ending in `.jsonl`/`.json`):

| option | meaning |
| --- | --- |
| `--doc-sep blank` (default) | documents are separated by empty lines; a file without empty lines is one document |
| `--doc-sep line` | every line is a document (paragraph-level evaluation with line-parallel files) |
| `--doc-sep none` | the whole file is one document |
| `--no-unescape` | keep `\n`, `\t` and `\\` as literal characters (see below) |

**Escape sequences are on by default.** In text files the two characters
`\n` inside a line are read as a line break, `\t` as a tab and `\\` as a
single backslash. This makes it possible to put multi-line paragraphs on one
line. If your data contains literal backslashes that must stay as they are
(e.g. code or LaTeX), pass `--no-unescape` (Python:
`read_documents(path, unescape_newlines=False)`). JSONL input is never
unescaped beyond normal JSON decoding.

JSON lines, which can carry line breaks and any other character:

| option | meaning |
| --- | --- |
| `-s hyp.jsonl -r ref.jsonl --src src.jsonl` | one document per line, per side: a JSON string (`"Line one.\nLine two."`), a list of strings (paragraphs or sentences), or an object with a `text` / `hyp` / `ref` / `src` field. `--input-format jsonl` forces this for other file names |
| `--jsonl FILE` | all sides in one file: `{"hyp": ..., "ref": ... or "refs": [...], "src": ...}` |

Text and JSONL files can be mixed (e.g. JSONL system output against a
sentence-per-line reference); all inputs must contain the same number of
documents.

### Sentence splitting and line breaks

Within a document, each line or list entry is split into sentences with
`--hyp-split` (default `regex`) for the system output and with `--ref-split`
(default `line`, i.e. one sentence per line or list entry) for references and
source. Splitters: `regex` (built in, no dependencies, handles
Latin/Cyrillic/Greek scripts and CJK), `pysbd`, `line`, `none`.

Line breaks *inside* a document or paragraph (from JSON strings or `\n`
in text files) are handled with `--newlines`:

* `split` (default): a line break is a sentence boundary, and the splitter
  runs on each line separately;
* `join`: a line break is treated as a space before splitting, for text
  that is hard-wrapped in the middle of sentences.

**Recommendation:** keep the paragraph line breaks of the system output
(one paragraph per line in text files, or a list of paragraphs / strings with
`\n` in JSON) and leave `--newlines split` on. Paragraph breaks are reliable
sentence boundaries and anchor the alignment; in the meta-evaluation below,
`combined` alignment on output with its line breaks kept was the best or
nearly best aligned setup throughout. Joining a document into one line before
evaluation throws this information away.

### Alignment options

| option | default | |
| --- | --- | --- |
| `-a/--align` | `combined` | `length` (Gale-Church), `lexical` (BLEUalign-style) or `combined` |
| `--similarity` | `chrf` | lexical similarity: character 3-5-gram F-score (`chrf`) or symmetric smoothed sentence BLEU (`bleu`) |
| `--length-weight` | `0.3` | weight of the length cost in `combined` mode |
| `--max-merge` | `3` | largest k for k-1 / 1-k links |
| `--band` | `30` | search band (in sentences) around the diagonal; `0` = full search |
| `--merge-tokens` | `0` (off) | merge consecutive aligned segments into chunks of at most N tokens (see below) |
| `--merge-tokenizer` | `approx` | token counting for `--merge-tokens`: `approx` or `xlmr` |

### Merging aligned segments

`--merge-tokens N` (Python: `merge_tokens=N`, or
`docmt_eval.merge_segments()` on aligned segments) merges consecutive
aligned segments of a document, from left to right, as long as the merged
segment's longest side (system output, each reference, source) stays within
N tokens. A single segment that is already longer stays alone; documents are
never merged with each other. The sentence ids of all sides are kept, so
`-o` output shows the merged shapes (e.g. `3-2`).

Tokens are counted with a dependency-free approximation of COMET's XLM-R
tokenizer (`approx`: one token per 5 letters of a word, punctuation one
each, 0.7 per Chinese/Japanese/Korean character; within about 10-15 % of
XLM-R on WMT data) or exactly with `--merge-tokenizer xlmr` (needs
`transformers`, installed with the `comet` extra).

Merging is **off by default**. In the meta-evaluation below, chunks of about
64 tokens (2-3 sentences) gave a small gain in document-level COMET
correlation on long documents, while system rankings were best without
merging (sentence-level alignment). For BLEU, chrF and chrF++ the effect is
small (mean correlations change by about .01): these metrics pool n-gram
statistics, and larger chunks only move them towards the whole-document
score, which is as good or better for them.

### COMET aggregation

COMET scores each aligned segment; the corpus score is a weighted mean of
the segment scores, selected with `--comet-weighting` (Python:
`comet_weighting=`):

| value | weight of a segment |
| --- | --- |
| `ref` (default) | character length of the (pivot) reference |
| `mean` | mean of the character lengths of reference and hypothesis |
| `hyp` | character length of the hypothesis |
| `none` | 1 (plain mean, COMET's own system score) |

Every weight is at least 1, so segments with an empty side (omitted or
inserted sentences) still count. Length weighting stops a long reference
sentence that the system merged or dropped from counting as much as a short
one, and makes the score less dependent on how finely a document happens to
be segmented. In the meta-evaluation below it improved document-level
correlation and omission detection over the plain mean. Segment-level scores
(`-o out.jsonl`) are not affected. The signature records the weighting
(`...|weighting:ref`), and for weighted runs the plain mean is reported as
`unweighted`.

## Python API

```python
from docmt_eval import evaluate, evaluate_document

# one document: raw output text vs. reference sentences
res = evaluate_document(
    "The cat sat on the mat and it was happy. Then it slept.",
    ["The cat sat on the mat.", "It was happy.", "Afterwards it slept."],
)
print(res)            # summary
res["chrf"]           # corpus-level score
for seg in res.segments:
    print(seg.shape, seg.hyp, "|||", seg.refs[0])

# a corpus with two references and COMET
res = evaluate(
    hyp_docs,                      # [doc1, doc2, ...]; str or list of paragraphs
    [ref_a_docs, ref_b_docs],      # one list of documents per reference
    src_docs,                      # optional; required for COMET
    metrics=["bleu", "chrf", "comet"],
    lang="de",
    method="combined",             # any AlignConfig field can be passed
)
print(res.to_dict())

# alignment only
from docmt_eval import align, Aligner
beads = align(hyp_sentences, ref_sentences, method="lexical", similarity="bleu")
segments = Aligner().align_document(hyp_text, [ref_sentences])
```

## How the alignment works

Alignment is a dynamic program over beads (runs of k system sentences
aligned to l reference sentences), restricted to a band around the diagonal.
The cost of a bead is

* **length** (Gale & Church, 1993): `-log P(length difference)` under a
  normal model whose ratio is estimated from the document;
* **lexical** (in the spirit of BLEUalign, Sennrich & Volk 2010):
  `-log similarity` of the two sides, using character n-gram F-score or
  sentence BLEU;
* **combined**: `length_weight * length + lexical_weight * lexical`;

plus `-log prior(shape)`, which favours 1-1 links. Inserted or omitted
sentences either get their own segment (with an empty side) or are merged
into a neighbour; both are penalised by the metrics as they should be.

**Multiple references.** The first reference is the pivot. The system output
and every other reference are aligned to it, and the segmentations are merged
so that a segment boundary is kept only where all alignments agree. All texts
therefore share one segmentation and multi-reference BLEU/chrF/TER work as
usual. COMET is computed against each reference and averaged; all
references use the same segment weights, taken from the pivot reference.

**Source.** For COMET the source must be mapped onto the segments too. If a
source document has as many sentences as the pivot reference they are
assumed to be parallel; otherwise the source is aligned to the reference with
the language-independent length-based method.

On synthetic data (licence texts with 20-50 % word noise, 10 % merged, 5 %
split, 3 % omitted and 2 % inserted sentences), link-level F1 is about 0.90
for `length`, 0.94 for `lexical` and 0.95 for `combined`.

### A note on what changes

Corpus-level BLEU and chrF aggregate n-gram statistics over the whole test
set, so they are fairly insensitive to how a document is segmented (BLEU's
brevity penalty and n-grams across segment boundaries are the main
differences). The alignment matters most for **segment-level metrics such as
COMET**, which have length limits and are trained on sentence pairs, for
TER, and for any analysis per segment.

## Validation against human judgements

We meta-evaluated docmt-eval on WMT data with human scores from
[mt-metrics-eval](https://github.com/google-research/mt-metrics-eval):
WMT24 MQM (en-de, en-es, ja-zh; 14-17 systems, 130-183 documents per pair)
and WMT25 ESA/MQM (cs-de, cs-uk, en-cs, en-ja, en-ko, en-ru, en-uk, ja-zh;
18-20 systems, 51-131 documents, about 30 sentences per document). Each
metric was computed under three kinds of conditions:

* **gold**: the WMT paragraph segmentation (system output and reference are
  paragraph-parallel by construction);
* **unsplit**: each whole document as a single segment;
* **aligned**: docmt-eval's `length`, `lexical` and `combined` aligners on
  the output, with paragraph line breaks either joined or kept
  (`combined@nl` below).

We report Pearson correlation with the human scores at system level and at
document level (all system/document pairs pooled). For robustness, 10 % of
the sentences of each output were deleted, and we measured how often the
document score drops ("omission detection").

**String metrics (BLEU, chrF, TER).** Alignment brings no consistent gain.
These metrics pool n-gram statistics over the document, so segmentation
hardly matters: chrF document-level Pearson for gold / unsplit / best
aligned is .337 / .369 / .356 (WMT24 en-de) and .354 / .373 / .406 (WMT25
en-cs). System-level differences are mostly within ±.02.

**COMET-22** (`Unbabel/wmt22-comet-da`, with `--comet-weighting ref`):

| pair | system: gold / unsplit / aligned | document: gold / unsplit / aligned |
| --- | --- | --- |
| WMT24 en-de | .993 / .993 / .993 | .517 / .494 / .461 |
| WMT24 en-es | .977 / .974 / .973 | .449 / .410 / .368 |
| WMT24 ja-zh | .921 / .920 / .907 | .477 / .476 / .444 |
| WMT25 cs-de | .723 / .689 / .747 | .313 / .321 / .306 |
| WMT25 cs-uk | .643 / .662 / .635 | .407 / .405 / .390 |
| WMT25 en-cs | .510 / .520 / .635 | .386 / .414 / .402 |
| WMT25 en-ja | -.013 / .083 / .624 | .165 / .140 / .202 |
| WMT25 en-ko | .832 / .837 / .867 | .363 / .352 / .340 |
| WMT25 en-ru | .167 / .235 / .167 | .278 / .317 / .302 |
| WMT25 en-uk | .483 / .446 / .645 | .333 / .400 / .365 |
| WMT25 ja-zh | .728 / .714 / .830 | .226 / .262 / .325 |

"aligned" is the best of the aligned conditions for that pair (mostly
`combined` with line breaks kept, or `length`).

* **System level:** on the long WMT25 documents, aligned COMET ranks systems
  better than both gold paragraphs and whole documents in 6 of 8 pairs
  (cs-de, en-cs, en-ja, en-ko, en-uk, ja-zh; e.g. en-cs .64 vs .51 / .52,
  en-uk .65 vs .48 / .45, ja-zh .83 vs .73 / .71). On the short WMT24
  documents all conditions are about equal.
* **Document level:** aligned COMET is on par with or better than gold in
  about half of the pairs, but scoring the whole document as one segment is
  often still slightly better. COMET correlates much better than chrF at
  document level in most pairs (e.g. WMT24 en-es .45 vs .26).
* **Omissions:** with length weighting, aligned COMET detects deleted
  sentences best in 9 of 11 pairs (share of documents whose score drops,
  e.g. WMT24 en-es .978 vs .939 gold / .903 unsplit); in the two ja-zh
  pairs the margin is negligible. Exceptions: en-ja and en-ru, where gold
  paragraphs are better.
* **Weighting:** compared to the plain mean, reference-length weighting
  raises the best aligned document-level correlation in 9 of 11 pairs (by
  .01-.06) and omission detection in all 11. It lowers the system-level
  gains somewhat (e.g. en-ja .71 → .62), because part of the unweighted gain
  came from documents with many sentences counting more.
* **Segment length:** merging aligned segments into chunks of at most T
  XLM-R tokens (`--merge-tokens`) shows a trade-off on WMT25 (means over 8
  pairs, reference-weighted COMET). System-level Pearson falls with chunk
  size: .607 for sentence alignment, .611 / .584 / .551 / .514 / .505 for
  T = 32 / 64 / 128 / 256 / 448, against .509 gold and .523 unsplit.
  Document-level Pearson has a flat optimum at T = 32-128 (.335 / .335 /
  .333 against .324 for sentence alignment, .309 gold, .326 unsplit), with
  large differences between pairs (cs-uk .464 at T = 64 vs .407 / .405;
  unsplit stays best for en-cs, en-ru and en-uk). Omission detection
  declines with chunk size (.924 for sentences to .894 at T = 448). Not
  merging across the output's own line breaks did not help on WMT25. On the
  short WMT24 documents gold paragraphs remain best at document level.
* **Truncation:** COMET truncates inputs at 512 tokens, yet on documents
  longer than that, scoring the whole document was not systematically worse
  than scoring paragraphs; truncation does not explain the differences.

**Caveats.** Each pair has only 14-20 systems, so system-level
correlations are noisy, and en-ru correlates poorly in every condition. The gold
condition profits from the paragraph-parallel structure of the WMT data,
which real document-level output usually does not have; the aligned
conditions do not use it (they only see the output's own line breaks). Scripts, result tables and COMET scores are in
[`metaeval/`](metaeval/README.md).

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
