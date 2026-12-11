#!/bin/bash
# Context experiments, after syncing the scores back: results JSONs (all score
# parts combined) for unweighted and ref-weighted COMET, correlation and
# robustness tables, summary.
#   ./ctx_postprocess.sh                                    # round 1: SLIDE windows, doccomet2
#   ROUND=2 ./ctx_postprocess.sh                            # round 2: + doccomet2hyp, doccomet2mt0
# Overridable for testing: IN, SCORE_DIRS (one per index part, in order), RES, CONDS.
cd "$(dirname "$0")"
SHORT=${SHORT:-wmt22-comet-da}
PY=${PY:-../.venv/bin/python}
CONDS1=gold,unsplit,combined@nl,chunk32,chunk64,slide2,slide3,slide4,slide2seg,slide3seg,slide4seg,doccomet2
if [ "${ROUND:-1}" = 2 ]; then
  IN=${IN:-comet_inputs_ctx2}
  SCORE_DIRS=${SCORE_DIRS:-"comet_scores comet_scores_chunks comet_scores_ctx comet_scores_ctx2"}
  RES=${RES:-results/ctx2}
  CONDS=${CONDS:-gold,unsplit,combined@nl,chunk32,slide2seg,doccomet2,doccomet2hyp,doccomet2mt0}
else
  IN=${IN:-comet_inputs_ctx}
  SCORE_DIRS=${SCORE_DIRS:-"comet_scores comet_scores_chunks comet_scores_ctx"}
  RES=${RES:-results/ctx}
  CONDS=${CONDS:-$CONDS1}
fi
mkdir -p "$RES"
for ix in $IN/*.index.json.gz; do
  name=$(basename "$ix" .index.json.gz)              # e.g. wmt24.en-de.under
  parts=""
  for d in $SCORE_DIRS; do parts="$parts $d/$name.$SHORT.scores.npy"; done
  for p in $parts; do [ -f $p ] || { echo "missing $p"; continue 2; }; done
  base=${name%.none}
  for w in none ref; do
    metric=comet22; [ $w = none ] || metric=comet22w-$w
    $PY -I aggregate_comet.py --index "$ix" --part-scores $parts \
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
$PY -I chunks_summary.py --dir $RES --conds $CONDS > $RES/summary.txt
echo "tables: $RES/wmt2?.{comet22,comet22w-ref}.{correlate,robustness}.txt, $RES/summary.txt"
