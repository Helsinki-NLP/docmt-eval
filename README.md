# docmt-eval

Evaluate **document-level** and **paragraph-level** machine translation with
standard **sentence-level metrics**. The default system score is
**Doc-COMET** (COMET-22 with document context) on automatically aligned
segments; BLEU, chrF, TER and plain COMET are reported as complementary
metrics.

MT systems that translate whole paragraphs or documents do not preserve the
sentence segmentation of the reference: they merge, split, drop or add
sentences. `docmt-eval` therefore

1. splits the system output into sentences,
2. aligns those sentences monotonically to the reference sentences
   (allowing 1-1, 1-0, 0-1, 2-1, 1-2, 2-2, 3-1, 1-3 links), and
3. scores the aligned segments: Doc-COMET as the system score
   ([COMET](https://github.com/Unbabel/COMET) with the preceding aligned
   segments as context, Vernikos et al. 2022), plus BLEU/chrF/TER from
   [sacrebleu](https://github.com/mjpost/sacrebleu).

The alignment will not be perfect, but it is accurate enough for this
intermediate step: system output and reference are in the same language, so
surface overlap is a strong signal, and an occasional misalignment only moves
words between neighbouring segments.

## Installation

```bash
pip install "docmt-eval[comet]"   # recommended: Doc-COMET and COMET (pulls in PyTorch)
pip install docmt-eval            # BLEU, chrF, chrF++, TER only
pip install "docmt-eval[pysbd]"   # + pySBD sentence splitter
```

## Command line

```bash
# Reference and source: one sentence per line, documents separated by blank
# lines. System output: one paragraph (or whole document) per line.
# Default metrics: doc-comet (system score), bleu, chrf, ter. -l sets the
# target language (BLEU tokenizer, see "BLEU tokenization" below).
docmt-eval -s system.txt -r ref.txt --src source.txt -l de

# Without a source (or without the comet extra) Doc-COMET is skipped with a
# note, and only the string metrics are computed
docmt-eval -s system.txt -r ref.txt

# Choose metrics explicitly, e.g. Doc-COMET and plain COMET, two references
docmt-eval -s system.txt -r ref_a.txt -r ref_b.txt --src source.txt \
           -l de -m doc-comet comet chrf

# Paragraph-level: line i of the output is the translation of paragraph i;
# the reference has the same paragraphs, one per line, and is split too.
docmt-eval -s system.txt -r ref.txt --doc-sep line --ref-split regex

# Inspect the alignment (TSV: doc, shape, hyp, ref(s), src)
docmt-eval -s system.txt -r ref.txt --align-only > aligned.tsv
# ... or write it with per-segment scores while evaluating
docmt-eval -s system.txt -r ref.txt -o aligned.jsonl --json
```

Output (the first line is the system score, Doc-COMET; the other metrics
are complementary):

```
doc-comet    0.8412
bleu          34.12
chrf          61.03
ter           52.70
aligned 812 segments from 12 documents (861 hyp / 830 ref sentences)
```

With `-v/--verbose` the output also shows each metric's signature
(sacrebleu settings, COMET model and Doc-COMET options), marks the system
score, reports the use of the COMET score cache and the alignment shapes:

```
doc-comet*   0.8412   model:Unbabel/wmt22-comet-da|context:2|mt-context:ref|nrefs:1|avg-over-refs|weighting:none
bleu          34.12   nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
chrf          61.03   nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0
ter           52.70   nrefs:1|case:lc|tok:tercom|norm:no|punct:yes|asian:no|version:2.6.0
* system score (doc-comet); the other metrics are complementary
COMET cache: doc-comet 812 cached, 0 scored  [~/.cache/docmt-eval/comet-scores.sqlite]
aligned 812 segments from 12 documents (861 hyp / 830 ref sentences); shapes: {'1-1': 771, '2-1': 22, ...}
```

Without `--verbose`, the progress bars and log messages of the model
download (huggingface_hub), transformers and PyTorch Lightning ("Fetching 5
files", "Encoder model frozen.", "GPU available ...") are suppressed; notes,
such as why Doc-COMET was skipped, and errors are always shown. Report
signatures (`-v` or `--json`) when publishing scores.

With `--json`, the result starts with `"system_score": {"metric":
"doc-comet", "score": ...}`.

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

### System score: Doc-COMET

`doc-comet` scores every aligned segment with COMET-22, but gives the model
the preceding aligned segments of the same document as context (Doc-COMET,
Vernikos et al. 2022, "Embarrassingly Easy Document-Level MT Metrics"). As
in the authors' implementation:

* the source segment gets the preceding *source* segments as context, and
  both the hypothesis and the reference get the preceding *reference*
  segments;
* context and segment are joined with the tokenizer's separator (`</s>`),
  and COMET's context mode (`model.enable_context()`, part of
  unbabel-comet) restricts the pooled embedding to the segment itself, so
  the context only informs the encoding;
* context is dropped from the left when context plus segment would exceed
  500 XLM-R tokens on a side, and never crosses a document boundary.

| option (Python argument) | default | |
| --- | --- | --- |
| `--doc-comet-context` (`doc_comet_context`) | `2` | number of preceding aligned segments used as context |
| `--doc-comet-mt-context` (`doc_comet_mt_context`) | `ref` | context of the hypothesis: preceding reference segments (`ref`), its own preceding output (`hyp`) or none (`none`) |

Doc-COMET needs the source (`--src`), the `comet` extra and a COMET model
with average pooling (COMET-22 `Unbabel/wmt22-comet-da`, the default,
qualifies). It uses the same model, weighting (`--comet-weighting`, by
default the plain mean of segment scores) and multi-reference averaging as
`comet`; if both are requested the model is loaded once. It is the default
because it ranked systems best in the meta-evaluation (see
[Validation](#validation-against-human-judgements)); plain aligned `comet`,
ideally with `--comet-weighting ref`, remains better for document-level
scores and for detecting omitted sentences, and is worth adding with
`-m doc-comet comet` when those matter.

### BLEU tokenization

BLEU is computed by sacrebleu, and docmt-eval uses sacrebleu's tokenizers
unchanged. Unless `--tokenize` is given, the tokenizer follows the target
language passed with `-l/--lang`:

| `--lang` | tokenizer | |
| --- | --- | --- |
| `zh` | `zh` | Chinese characters are split into single characters |
| `ja` | `ja-mecab` | MeCab word segmentation (needs `pip install "sacrebleu[ja]"`) |
| `ko` | `ko-mecab` | MeCab word segmentation (needs `pip install "sacrebleu[ko]"`) |
| any other language, or no `--lang` | `13a` | the tokenization of mteval-v13a.pl, the original BLEU script: punctuation is split off, no language-specific rules |

So there is no tokenization per language beyond this: apart from Chinese,
Japanese and Korean, every language gets the same language-independent
`13a` tokenization, as in the WMT standard setup and the original
`mteval` scorer.

Any other sacrebleu tokenizer can be chosen with `--tokenize` (Python:
`bleu_tokenize=`), which overrides the language default:

* **spBLEU**: `--tokenize flores200` (or `flores101`) applies the
  SentencePiece model of FLORES-200 (FLORES-101), which works for any
  language without a language-specific tokenizer. sacrebleu downloads the
  SentencePiece model on first use. `spBLEU-1K` is also available.
* `intl` (Unicode-aware punctuation splitting), `char` (characters) and
  `none` (input taken as already tokenized).

The tokenizer is recorded in the BLEU signature (`tok:13a`,
`tok:flores200`, ...). chrF and TER do not use these tokenizers.

### COMET aggregation

COMET and Doc-COMET score each aligned segment; the corpus score is a
weighted mean of the segment scores, selected with `--comet-weighting`
(Python: `comet_weighting=`):

| value | weight of a segment |
| --- | --- |
| `none` (default) | 1 (plain mean, COMET's own system score) |
| `ref` | character length of the (pivot) reference |
| `mean` | mean of the character lengths of reference and hypothesis |
| `hyp` | character length of the hypothesis |

The plain mean is the default because it gave the best system-level
correlation with human judgements in the meta-evaluation below (WMT25 mean
Pearson .726 for `doc-comet`, against .657 with `ref` weighting). Length
weighting (`ref`) is the better choice for document-level scores and for
detecting omissions: it stops a long reference sentence that the system
merged or dropped from counting as much as a short one, and makes the score
less dependent on how finely a document happens to be segmented. In the
meta-evaluation it improved document-level correlation and omission
detection over the plain mean. With weighting, every weight is at least 1,
so segments with an empty side (omitted or inserted sentences) still count.
Segment-level scores (`-o out.jsonl`) are not affected. The signature
records the weighting (`...|weighting:none`), and for weighted runs the
plain mean is reported as `unweighted`.

### COMET score cache and shared packs

COMET is expensive but deterministic, so COMET and Doc-COMET segment scores
are cached in a local SQLite file and only inputs that are not cached are
sent to the model. Re-running an evaluation, adding a system or a document,
or switching between `comet` and `doc-comet` only scores what is new; a
fully cached run does not load the model at all (Doc-COMET builds its
context with the model's tokenizer only, read from the checkpoint's `hparams.yaml`).

* **Key:** SHA-256 of the model name, whether Doc-COMET's context pooling
  is on, and the exact `src`, `mt` and `ref` strings given to the model (for
  Doc-COMET including the context). Any change to a segment, its context or
  the model is a cache miss. Batch size, GPU and weighting do not affect the
  key (weighting is applied after scoring). The unbabel-comet version is
  deliberately not part of the key, so that packs stay valid across COMET
  releases; scores computed on different hardware can differ in the last
  decimals.
* **Location:** `--comet-cache FILE` (Python: `comet_cache="FILE"`), else
  the environment variable `DOCMT_EVAL_CACHE`, else
  `$XDG_CACHE_HOME/docmt-eval/comet-scores.sqlite` (by default
  `~/.cache/docmt-eval/comet-scores.sqlite`). The directory is created if
  needed.
* **Off:** `--no-comet-cache` (Python: `comet_cache=False`) switches off the
  local cache and the packs.
* **Reporting:** with `-v`, the text output includes a line such as
  `COMET cache: doc-comet 8 cached (8 from packs), 0 scored; comet 8 cached,
  0 scored  [~/.cache/docmt-eval/comet-scores.sqlite]`. With `--json`, the
  COMET results include `cache_hits` (segments answered from the cache or
  a pack), `cache_pack_hits` (from a pack) and `cache_scored` (distinct
  inputs sent to the model), and `alignment.comet_cache` names the file.
* **Clearing:** delete the file (and its `-wal`/`-shm` companions).
  Concurrent runs on one machine can share the file; SQLite locking is not
  reliable on network file systems (e.g. cluster scratch), so there give
  each job its own `--comet-cache` file on local disk.

**Shared packs.** Scores for standard benchmarks can be shared as
read-only *packs*: SQLite files with the same hashed keys and scores (no
text, so no test data is redistributed). Installed packs are consulted after
the local cache; scores found in a pack are not copied into the local cache.
A pack only helps for exactly the same inputs, i.e. the same system outputs,
references and sources, scored with the same alignment and Doc-COMET
settings (e.g. published WMT submissions with the default options).

```bash
# use a published pack (GitHub release asset, Allas object, any URL)
docmt-eval cache download https://github.com/Helsinki-NLP/docmt-eval/releases/download/<tag>/<pack>.sqlite
docmt-eval cache install wmt25-comet22.sqlite --sha256 <checksum>   # a file you already have
docmt-eval cache list                                               # local cache and installed packs
docmt-eval cache remove wmt25-comet22

# make a pack: run the evaluations, then pack the cache they filled
docmt-eval -s sys1.txt -r ref.txt --src src.txt --comet-cache wmt25.sqlite
docmt-eval cache pack wmt25-comet22.sqlite wmt25.sqlite --description "WMT25 general, COMET-22"
# -> wmt25-comet22.sqlite and wmt25-comet22.sqlite.sha256; upload both
```

`download` checks the file against `--sha256`, or against `<url>.sha256`
if that exists, and refuses files that are not docmt-eval packs of the
supported format. Packs live in `$DOCMT_EVAL_PACKS`, or in `packs/` next to
the default local cache (`--packs-dir` overrides it for the `cache`
commands). `cache pack` without source files packs the default local
cache; several source files are merged. In Python, see
`docmt_eval.cache` (`build_pack`, `download_pack`, `install_pack`,
`ScoreCache(path, packs=[...])`).

## Python API

```python
from docmt_eval import evaluate, evaluate_document

# one document: raw output text vs. reference sentences
res = evaluate_document(
    "Die Katze saß auf der Matte und war glücklich. Dann schlief sie.",
    ["Die Katze saß auf der Matte.", "Sie war glücklich.", "Danach schlief sie."],
    src=["The cat sat on the mat.", "It was happy.", "Then it slept."],
)
print(res)            # summary; res.format(verbose=True) adds signatures and cache use
res.system_score      # Doc-COMET (default metrics: doc-comet, bleu, chrf, ter)
res.primary           # "doc-comet"
res["chrf"]           # any computed metric
for seg in res.segments:
    print(seg.shape, seg.hyp, "|||", seg.refs[0])

# a corpus with two references; metrics=None (default) gives Doc-COMET +
# BLEU/chrF/TER, or only BLEU/chrF/TER with a warning if src_docs is missing
res = evaluate(
    hyp_docs,                      # [doc1, doc2, ...]; str or list of paragraphs
    [ref_a_docs, ref_b_docs],      # one list of documents per reference
    src_docs,                      # required for doc-comet and comet
    metrics=["doc-comet", "comet", "chrf"],
    doc_comet_context=2,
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
  gains (e.g. en-ja .71 → .62; WMT25 mean for `combined@nl` .677 → .607),
  because part of the unweighted gain came from documents with many
  sentences counting more. The plain mean is therefore the default, and
  `--comet-weighting ref` is recommended for document-level scores and
  omission detection.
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
* **Document context (Doc-COMET):** giving every aligned segment the two
  preceding aligned segments as context (`doc-comet`, reference context for
  the hypothesis) gives the best system-level correlation on WMT25: mean
  Pearson .657 over 8 pairs against .607 for plain aligned COMET, .509 gold
  and .523 unsplit (best of all tested conditions in 6 of 8 pairs, e.g. en-cs .707 vs .604, en-uk
  .718 vs .643); on WMT24 all conditions stay at about .96. Giving the
  hypothesis its own preceding output as context instead gives .625, no
  hypothesis context .554. Plain aligned COMET stays better at document
  level (.324 vs .299 on WMT25) and for omission detection (.924 vs .871),
  hence `doc-comet` is the default system score and `comet` a complementary
  metric. With the plain mean (the default) all aligned conditions score
  higher at system level, and `doc-comet` reaches .726 on WMT25 (`comet`
  on aligned segments .677, gold .524, unsplit .566), beating gold and
  unsplit in 7 of 8 pairs.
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
