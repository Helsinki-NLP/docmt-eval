#!/bin/bash
# WMT24 SEGALE-style perturbation runs (rate 0.1, seed 0)
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
for lp in en-de en-es ja-zh; do
  m=bleu,chrf,chrf++,ter; [ $lp = ja-zh ] && m=bleu,chrf,chrf++
  for p in under over; do
    s=$(date +%s)
    $PY -I score_conditions.py --root data/mt-metrics-eval-v2 --testset wmt24 --lp $lp --human mqm \
      --workers 4 --metrics $m --perturb $p --rate 0.1 --seed 0 --out results/wmt24.$lp.$p.json
    echo "RUNTIME wmt24 $lp $p $(( $(date +%s) - s ))s"
  done
done
echo ALLDONE
