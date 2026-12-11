#!/bin/bash
# Context experiment: SLIDE windows + Doc-COMET triples for all pairs (CPU) -> comet_inputs_ctx/
# needs comet_inputs/ and comet_inputs_chunks/ (prepare_comet_all.sh, prepare_chunks_all.sh)
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
export HF_HUB_OFFLINE=1 HF_HOME=$PWD/hf-cache TOKENIZERS_PARALLELISM=false
for ix in comet_inputs_chunks/*.index.json.gz; do
  $PY -I prepare_context.py --name $(basename $ix .index.json.gz) 2>&1 | grep -v -E "Token indices|OMP"
done
ls comet_inputs_ctx/*.triples.jsonl.gz > roihu/inputs_ctx.txt
echo ALLDONE
