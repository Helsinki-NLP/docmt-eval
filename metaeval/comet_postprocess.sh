#!/bin/bash
# After syncing comet_scores/ back from Roihu: build results JSONs, then
# correlation and robustness tables.
#   usage: ./comet_postprocess.sh [modelshort] [metricname] [weight: none|ref|hyp|mean]
cd "$(dirname "$0")"
SHORT=${1:-wmt22-comet-da}
METRIC=${2:-comet22}
WEIGHT=${3:-none}
PY=${PY:-../.venv/bin/python}
for ix in comet_inputs/*.index.json.gz; do
  name=$(basename "$ix" .index.json.gz)            # e.g. wmt24.en-de.under
  sc=comet_scores/$name.$SHORT.scores.npy
  [ -f "$sc" ] || { echo "missing $sc"; continue; }
  base=${name%.none}                                # none -> wmt24.en-de
  $PY -I aggregate_comet.py --index "$ix" --scores "$sc" --metric $METRIC --weight $WEIGHT --out results/$base.$METRIC.json
done
for ts in wmt24 wmt25; do
  files=$(ls results/$ts.*.$METRIC.json 2>/dev/null | grep -v -E '\.(under|over)\.')
  [ -n "$files" ] || continue
  PYTHONPATH=mt-metrics-eval $PY correlate.py $files --csv results/$ts.$METRIC.csv > results/$ts.$METRIC.correlate.txt
  for f in $files; do
    stem=${f%.$METRIC.json}
    pert=$(ls $stem.under.$METRIC.json $stem.over.$METRIC.json 2>/dev/null)
    [ -n "$pert" ] && PYTHONPATH=mt-metrics-eval $PY robustness.py $f $pert --csv $stem.$METRIC.robustness.csv
  done > results/$ts.$METRIC.robustness.txt
done
echo "tables: results/wmt2?.$METRIC.correlate.txt, results/wmt2?.$METRIC.robustness.txt"
