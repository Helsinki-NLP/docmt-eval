#!/bin/bash
# Correlation and robustness tables for the string-metric runs (run_wmt24*.sh, run_wmt25.sh)
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
for ts in wmt24 wmt25; do
  files=$(ls results/$ts.*.json | grep -v -E '\.(under|over)\.|\.comet')
  PYTHONPATH=mt-metrics-eval $PY correlate.py $files --csv results/$ts.csv > results/$ts.correlate.txt
  for f in $files; do
    stem=${f%.json}
    pert=$(ls $stem.under.json $stem.over.json 2>/dev/null)
    [ -n "$pert" ] && PYTHONPATH=mt-metrics-eval $PY robustness.py $f $pert --csv $stem.robustness.csv
  done > results/$ts.robustness.txt
done
echo "tables: results/wmt2?.{csv,correlate.txt,robustness.txt}"
