#!/bin/bash
# Segment-length experiment, after syncing comet_scores_chunks/ back from Roihu:
# results JSONs (base + chunk scores combined) for unweighted and ref-weighted
# COMET, then correlation and robustness tables.   ./chunks_postprocess.sh
# Directories can be overridden for testing: IN, BASE_SCORES, NEW_SCORES, RES.
cd "$(dirname "$0")"
SHORT=${SHORT:-wmt22-comet-da}
IN=${IN:-comet_inputs_chunks}
BASE_SCORES=${BASE_SCORES:-comet_scores}
NEW_SCORES=${NEW_SCORES:-comet_scores_chunks}
RES=${RES:-results/chunks}
PY=${PY:-../.venv/bin/python}
mkdir -p "$RES"
for ix in $IN/*.index.json.gz; do
  name=$(basename "$ix" .index.json.gz)              # e.g. wmt24.en-de.under
  sc=$NEW_SCORES/$name.$SHORT.scores.npy
  bsc=$BASE_SCORES/$name.$SHORT.scores.npy
  [ -f "$sc" ] && [ -f "$bsc" ] || { echo "missing $sc or $bsc"; continue; }
  base=${name%.none}
  for w in none ref; do
    metric=comet22; [ $w = none ] || metric=comet22w-$w
    $PY -I aggregate_comet.py --index "$ix" --scores "$sc" --base-scores "$bsc" \
        --metric $metric --weight $w --out $RES/$base.$metric.json > /dev/null || exit 1
  done
done
for metric in comet22 comet22w-ref; do
  for ts in wmt24 wmt25; do
    files=$(ls $RES/$ts.*.$metric.json 2>/dev/null | grep -v -E '\.(under|over)\.')
    [ -n "$files" ] || continue
    PYTHONPATH=mt-metrics-eval $PY correlate.py $files --csv $RES/$ts.$metric.csv > $RES/$ts.$metric.correlate.txt
    for f in $files; do
      stem=${f%.$metric.json}
      [ -f $stem.under.$metric.json ] && PYTHONPATH=mt-metrics-eval $PY robustness.py $f $stem.under.$metric.json \
          --csv $stem.$metric.robustness.csv
    done > $RES/$ts.$metric.robustness.txt
  done
done
echo "tables: $RES/wmt2?.{comet22,comet22w-ref}.{correlate,robustness}.txt"
