# Meta-evaluation of docmt-eval against human judgements

This directory holds the scripts, result tables and COMET scores behind the
section "Validation against human judgements" in the main
[README](../README.md). The scripts check whether metrics computed on
docmt-eval's aligned segments correlate with WMT human scores, compared to
scoring the gold paragraphs or whole documents. They also test robustness to
omitted sentences, length-weighted COMET aggregation, and merging aligned
segments into longer chunks.

The scripts are not part of the Python package; they are excluded from the
sdist and the wheel.

## What is in git and what is not

| path | in git | how to get it |
| --- | --- | --- |
| `*.py`, `*.sh`, `roihu/` | yes | |
| `results/**/*.txt`, `results/**/*.csv` | yes | the final tables |
| `comet_scores/`, `comet_scores_chunks/`, `comet_scores_ctx/` | yes | COMET-22 segment scores (GPU hours to recompute) |
| `data/mt-metrics-eval-v2/` | no (3.3 GB) | download, see Setup |
| `mt-metrics-eval/` | no | clone, see Setup |
| `comet_inputs/`, `comet_inputs_chunks/`, `comet_inputs_ctx/` | no (400 MB) | `prepare_comet_all.sh`, `prepare_chunks_all.sh`, `prepare_context_all.sh` (deterministic, about 15 min) |
| `results/**/*.json` | no (73 MB) | per-document scores, written by the scoring and postprocess scripts |
| `hf-cache/` | no | XLM-R tokenizer / COMET model, downloaded on first use |

## Requirements

- docmt-eval installed in `../.venv` (`pip install -e ".[comet]"` from the repository root). Any other interpreter can be used with `PY=/path/to/python ./script.sh`.
- `numpy`, `scipy`, `sacrebleu` (pulled in by docmt-eval), and `transformers` for the XLM-R tokenizer (pulled in by the `comet` extra).
- A GPU for COMET scoring. The `roihu/` folder has SLURM templates for CSC Roihu (GH200); `run_comet.py` runs anywhere.

## Setup

```bash
cd metaeval
# mt-metrics-eval: only its stats module is used (via PYTHONPATH)
git clone https://github.com/google-research/mt-metrics-eval
git -C mt-metrics-eval checkout 68a481aea1a787392d55af8f76ac8ef40c5f4664   # commit used for the results
# WMT human scores, system outputs, references
mkdir -p data && curl -L https://data.statmt.org/wmt26/mt-metrics-eval-v2.tgz | tar xz -C data
```

## Segmentation used for the results

All segmentations were produced with docmt-eval commit `3a110cf`
(version 0.1.1). The working-tree changes on top of it (COMET weighting,
`--merge-tokens`) add options only. The default alignment code (`align.py`,
`core.py`, `segment.py`) is unchanged, and re-running `prepare_comet.py`
gives byte-identical triples and indexes. The stored COMET scores
match the inputs only as long as this holds: if the alignment code changes,
re-score. `prepare_chunks.py` checks this and stops if the re-aligned
segments differ from the base files.

Conditions: `gold` (WMT paragraphs), `unsplit` (whole document), `length`,
`lexical`, `combined` (docmt-eval aligners on the joined output),
`combined@nl` (`combined` with the output's line breaks kept), and for the
chunk experiment `chunkT`, `chunkTpara` and `goldchunkT`. Perturbation
`under` drops 10 % of the output sentences and `over` drops 10 % of the
reference sentences (seed 0).

## Pipeline

Run from `metaeval/`. Runtimes are for a MacBook (4 workers) and one GH200.

### 1. String metrics (BLEU, chrF, chrF++, TER)

```bash
./run_wmt24.sh            # WMT24 en-de, en-es, ja-zh, unperturbed, with TER
./run_wmt24_perturb.sh    # WMT24 under/over        (about 1.5 h; ja-zh without TER)
./run_wmt25.sh            # WMT25 8 pairs, none/under, no TER   (about 20 min)
./strings_postprocess.sh  # -> results/wmt2?.{csv,correlate.txt,robustness.txt}, results/*.robustness.csv
```

TER on whole documents is very slow (about 1.5 h for WMT24 ja-zh), which is
why it is left out of the WMT25 and perturbed CJK runs.

### 2. COMET-22

```bash
./prepare_comet_all.sh                     # -> comet_inputs/ (25 files), roihu/inputs.txt
# GPU: one task per line of roihu/inputs.txt (43 min on a GH200 in total), see roihu/README.md
python run_comet.py --inputs comet_inputs/*.triples.jsonl.gz --gpus 1 --out-dir comet_scores   # any GPU machine
./comet_postprocess.sh                                     # unweighted (comet22)
./comet_postprocess.sh wmt22-comet-da comet22w-ref ref     # reference-length weighted
./comet_postprocess.sh wmt22-comet-da comet22w-mean mean   # mean of ref/hyp length
python -I comet_analysis.py           # -> results/comet22.analysis.txt (checks, vs chrF, truncation)
python -I comet_weight_compare.py     # -> stdout, saved as results/comet22.weighting.txt
python -I comet_token_stats.py comet_inputs/*.index.json.gz   # XLM-R token counts (truncation)
```

### 3. Segment-length experiment (chunks)

```bash
./prepare_chunks_all.sh     # -> comet_inputs_chunks/ (only new triples), roihu/inputs_chunks.txt
# GPU: roihu/inputs_chunks.txt -> comet_scores_chunks/ (42 min on a GH200), see roihu/README.md
./chunks_postprocess.sh     # -> results/chunks/wmt2?.{comet22,comet22w-ref}.*
python -I chunks_summary.py > results/chunks/summary.txt
python -I string_chunks.py comet_inputs_chunks/*.index.json.gz   # BLEU/chrF on the same chunks
```

The chunk indexes refer to triples in both `comet_inputs/` (ids below
`n_base`) and `comet_inputs_chunks/` (ids from `n_base`). `aggregate_comet.py
--base-scores` joins the two score files. The correlation and robustness
tables for the string metrics on chunks (`results/chunks/*.strings.*`) and
`strings_summary.txt` are made with `correlate.py` / `robustness.py` as in
`chunks_postprocess.sh`.

### 4. Context: SLIDE windows and Doc-COMET

```bash
./prepare_context_all.sh    # -> comet_inputs_ctx/ (only new triples), roihu/inputs_ctx.txt
# GPU: roihu/inputs_ctx.txt -> comet_scores_ctx/ (about 1.5-2 h on a GH200), see roihu/README.md
./ctx_postprocess.sh        # -> results/ctx/wmt2?.{comet22,comet22w-ref}.*, results/ctx/summary.txt
```

Built on the combined@nl segments of `comet_inputs/` (no re-alignment):

- `slideW` (W = 2, 3, 4): every aligned segment i is scored as the window
  of segments i-W+1 .. i joined (SLIDE, Raunak et al. 2024; stride 1, shorter
  windows at the document start); document score = mean over windows.
  `slideWseg`: every segment gets the mean of the windows containing it.
- `doccomet2`: every aligned segment is scored on its own with the 2
  preceding aligned segments as context, and the pooling is restricted to the
  segment (Doc-COMET, Vernikos et al. 2022). As in the authors' code, the
  source gets source context and the hypothesis and the reference get
  reference context, joined with `</s>`. `run_comet.py` detects the
  `*_ctx` fields and calls `model.enable_context()`; the masking code ships
  with unbabel-comet 2.2. Checked on CPU: without context the scores are
  identical to plain COMET; with context they change (mean |diff| 0.06).

The index lists three parts (`comet_inputs`, `comet_inputs_chunks`,
`comet_inputs_ctx`); `aggregate_comet.py --part-scores` joins their scores.

Round 2 asks where the hypothesis context should come from: `doccomet2hyp`
gives the hypothesis its own preceding segments (system output),
`doccomet2mt0` gives it no context; source and reference context and the
masking are unchanged.

```bash
./prepare_context2_all.sh   # -> comet_inputs_ctx2/, roihu/inputs_ctx2.txt
# GPU: roihu/inputs_ctx2.txt -> comet_scores_ctx2/ (about 1 h on a GH200)
ROUND=2 ./ctx_postprocess.sh   # -> results/ctx2/
```

### 5. Omission oracle: alignment noise vs metric

The "under" runs re-align the shortened hypothesis; around an omission,
segment boundaries (and Doc-COMET context) change. `prepare_oracle.py`
recomputes the dropped sentences with the same RNG and removes them inside
the segments of the unperturbed combined@nl alignment instead, so only the
segments that lost a sentence change (plus, for `doccomet2hyp`, the context
of the next two). Checks per document: the aligner's sentences are exactly
the perturbation's sentences, and the kept text equals the real "under"
hypothesis.

```bash
./prepare_oracle_all.sh     # -> comet_inputs_oracle/, roihu/inputs_oracle.txt (about 5 min)
# GPU: roihu/inputs_oracle.txt -> comet_scores_oracle/ (about 10 min)
./oracle_postprocess.sh     # -> results/oracle/summary.txt (real vs oracle alignment)
```

## Which file backs which claim in the main README

| claim | file |
| --- | --- |
| string metrics: no consistent gain from alignment | `results/wmt24.csv`, `results/wmt25.csv` (`*.correlate.txt`) |
| COMET table (reference-weighted, gold / unsplit / best aligned) | `results/comet22.weighting.txt`, `results/wmt2?.comet22w-ref.correlate.txt` |
| weighting vs plain mean | `results/comet22.weighting.txt` |
| omission detection | `results/wmt2?.comet22w-ref.robustness.txt`, `results/wmt2?.robustness.txt` |
| truncation at 512 tokens | `results/comet22.analysis.txt` |
| segment length (chunks) | `results/chunks/summary.txt`, `results/chunks/interpretation.txt` |
| merging and BLEU/chrF | `results/chunks/strings_summary.txt` |

## Scripts

| script | purpose |
| --- | --- |
| `score_conditions.py` | BLEU/chrF/chrF++/TER per condition, document and system scores from summed statistics; perturbations |
| `correlate.py` | system and document-level correlations with the human scores (uses mt-metrics-eval `stats`) |
| `robustness.py` | omission/addition detection and correlation before/after perturbation |
| `prepare_comet.py` | (src, mt, ref) triples per condition, deduplicated, with index |
| `run_comet.py` | COMET scoring of triples files (GPU) |
| `aggregate_comet.py` | segment scores to document and system scores (`--weight none/ref/hyp/mean`) |
| `prepare_chunks.py` | chunk conditions on top of the combined@nl alignment |
| `prepare_context.py` | SLIDE windows and Doc-COMET context conditions |
| `prepare_oracle.py` | omission oracle: "under" without re-alignment |
| `prepare_context2.py` | Doc-COMET variants: hypothesis with its own context / without context |
| `string_chunks.py` | BLEU/chrF/chrF++ on the chunk conditions |
| `comet_analysis.py`, `comet_weight_compare.py`, `comet_token_stats.py`, `chunks_summary.py` | summaries |
