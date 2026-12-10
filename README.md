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

### Alignment options

| option | default | |
| --- | --- | --- |
| `-a/--align` | `combined` | `length` (Gale-Church), `lexical` (BLEUalign-style) or `combined` |
| `--similarity` | `chrf` | lexical similarity: character 3-5-gram F-score (`chrf`) or symmetric smoothed sentence BLEU (`bleu`) |
| `--length-weight` | `0.3` | weight of the length cost in `combined` mode |
| `--max-merge` | `3` | largest k for k-1 / 1-k links |
| `--band` | `30` | search band (in sentences) around the diagonal; `0` = full search |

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
usual. COMET is computed against each reference and averaged.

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

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
