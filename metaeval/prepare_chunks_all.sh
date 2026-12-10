#!/bin/bash
# Segment-length experiment: chunk triples for all pairs (CPU, local) -> comet_inputs_chunks/
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
export HF_HUB_OFFLINE=1 HF_HOME=$PWD/hf-cache TOKENIZERS_PARALLELISM=false
R=data/mt-metrics-eval-v2
run() { $PY -I prepare_chunks.py --root $R "$@" --workers 4 2>&1 | grep -v -E "Token indices|OMP"; }
for lp in en-de en-es ja-zh; do
  for p in none under; do run --testset wmt24 --lp $lp --human mqm --perturb $p; done
done
for x in cs-uk_UA:esa-merged cs-de_DE:esa-merged ja-zh_CN:mqm en-ko_KR:mqm en-ru_RU:esa-merged en-uk_UA:esa-merged en-cs_CZ:esa-merged en-ja_JP:esa-merged; do
  for p in none under; do run --testset wmt25 --lp ${x%%:*} --human ${x##*:} --perturb $p; done
done
ls comet_inputs_chunks/*.triples.jsonl.gz > roihu/inputs_chunks.txt
echo ALLDONE
