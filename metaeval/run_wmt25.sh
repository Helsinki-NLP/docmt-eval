#!/bin/bash
# WMT25 runs: unperturbed + under (rate 0.1, seed 0); TER dropped (unsplit TER ~1-13 h per pair)
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
for x in cs-uk_UA:esa-merged cs-de_DE:esa-merged ja-zh_CN:mqm en-ko_KR:mqm en-ru_RU:esa-merged en-uk_UA:esa-merged en-cs_CZ:esa-merged en-ja_JP:esa-merged; do
  lp=${x%%:*}; h=${x##*:}
  for p in none under; do
    s=$(date +%s); echo "START $(date +%T) wmt25 $lp $p"
    out=results/wmt25.$lp.json; [ $p != none ] && out=results/wmt25.$lp.$p.json
    $PY -I score_conditions.py --root data/mt-metrics-eval-v2 --testset wmt25 --lp $lp --human $h \
      --workers 4 --metrics bleu,chrf,chrf++ --perturb $p --rate 0.1 --seed 0 --out $out
    echo "RUNTIME wmt25 $lp $p $(( $(date +%s) - s ))s"
  done
done
echo ALLDONE
