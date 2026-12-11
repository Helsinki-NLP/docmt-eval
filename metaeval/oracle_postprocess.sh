#!/bin/bash
# Omission oracle, after syncing comet_scores_oracle/ back: results JSONs,
# robustness none vs real "under" vs oracle "under", decomposition summary.
#   ./oracle_postprocess.sh            (needs results/ctx2/ from ROUND=2 ./ctx_postprocess.sh)
# Overridable for testing: IN, SCORE_DIRS (none parts in order, oracle scores last), CTX2 (results of round 2), RES.
cd "$(dirname "$0")"
SHORT=${SHORT:-wmt22-comet-da}
PY=${PY:-../.venv/bin/python}
IN=${IN:-comet_inputs_oracle}
SCORE_DIRS=${SCORE_DIRS:-"comet_scores comet_scores_chunks comet_scores_ctx comet_scores_ctx2 comet_scores_oracle"}
CTX2=${CTX2:-results/ctx2}
RES=${RES:-results/oracle}
mkdir -p "$RES"
for ix in $IN/*.oracle.index.json.gz; do
  name=$(basename "$ix" .index.json.gz)              # e.g. wmt24.en-de.oracle
  pair=${name%.oracle}
  parts=""
  set -- $SCORE_DIRS                                  # the last directory holds the oracle part
  while [ $# -gt 1 ]; do parts="$parts $1/$pair.none.$SHORT.scores.npy"; shift; done
  parts="$parts $1/$name.$SHORT.scores.npy"
  for p in $parts; do [ -f $p ] || { echo "missing $p"; continue 2; }; done
  for w in none ref; do
    metric=comet22; [ $w = none ] || metric=comet22w-$w
    $PY -I aggregate_comet.py --index "$ix" --part-scores $parts \
        --metric $metric --weight $w --out $RES/$name.$metric.json > /dev/null || exit 1
    PYTHONPATH=mt-metrics-eval $PY robustness.py $CTX2/$pair.$metric.json $CTX2/$pair.under.$metric.json \
        $RES/$name.$metric.json --csv $RES/$pair.$metric.robustness.csv >> $RES/robustness.$metric.txt
  done
done
$PY -I oracle_summary.py --ctx2 $CTX2 --dir $RES > $RES/summary.txt
echo "tables: $RES/summary.txt, $RES/robustness.{comet22,comet22w-ref}.txt"
