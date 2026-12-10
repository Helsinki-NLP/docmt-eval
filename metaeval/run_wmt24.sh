#!/bin/bash
# WMT24 phase 1: BLEU/chrF/chrF++/TER under all segmentation conditions (unperturbed)
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
for lp in en-de en-es ja-zh; do
  $PY -I score_conditions.py --root data/mt-metrics-eval-v2 --testset wmt24 --lp $lp --human mqm \
    --workers 4 --metrics bleu,chrf,chrf++,ter --out results/wmt24.$lp.json
done
echo ALLDONE
