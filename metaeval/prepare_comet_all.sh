#!/bin/bash
# Export COMET triples for all meta-eval runs (CPU, run locally) -> comet_inputs/
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
R=data/mt-metrics-eval-v2
for lp in en-de en-es ja-zh; do
  for p in none under over; do
    $PY -I prepare_comet.py --root $R --testset wmt24 --lp $lp --human mqm --perturb $p --workers 4 --out-dir comet_inputs
  done
done
for x in cs-uk_UA:esa-merged cs-de_DE:esa-merged ja-zh_CN:mqm en-ko_KR:mqm en-ru_RU:esa-merged en-uk_UA:esa-merged en-cs_CZ:esa-merged en-ja_JP:esa-merged; do
  for p in none under; do
    $PY -I prepare_comet.py --root $R --testset wmt25 --lp ${x%%:*} --human ${x##*:} --perturb $p --workers 4 --out-dir comet_inputs
  done
done
ls comet_inputs/*.triples.jsonl.gz > roihu/inputs.txt
echo ALLDONE
