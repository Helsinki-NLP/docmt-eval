#!/bin/bash
# Omission oracle ("under" without re-alignment) for all pairs -> comet_inputs_oracle/
# needs data/ and comet_inputs_ctx2/ (prepare_context2_all.sh)
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
R=data/mt-metrics-eval-v2
export HF_HUB_OFFLINE=1 HF_HOME=$PWD/hf-cache TOKENIZERS_PARALLELISM=false
for x in wmt24:en-de:mqm wmt24:en-es:mqm wmt24:ja-zh:mqm \
         wmt25:cs-uk_UA:esa-merged wmt25:cs-de_DE:esa-merged wmt25:ja-zh_CN:mqm wmt25:en-ko_KR:mqm \
         wmt25:en-ru_RU:esa-merged wmt25:en-uk_UA:esa-merged wmt25:en-cs_CZ:esa-merged wmt25:en-ja_JP:esa-merged; do
  IFS=: read ts lp hu <<< "$x"
  $PY -I prepare_oracle.py --root $R --testset $ts --lp $lp --human $hu --workers 4 2>&1 | grep -v -E "Token indices|OMP"
done
ls comet_inputs_oracle/*.triples.jsonl.gz > roihu/inputs_oracle.txt
echo ALLDONE
