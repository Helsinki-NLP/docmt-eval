#!/bin/bash
# Context experiment round 2 (doccomet2hyp, doccomet2mt0) for all pairs -> comet_inputs_ctx2/
# needs comet_inputs/, comet_inputs_chunks/, comet_inputs_ctx/ (prepare_context_all.sh)
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
export HF_HUB_OFFLINE=1 HF_HOME=$PWD/hf-cache TOKENIZERS_PARALLELISM=false
for ix in comet_inputs_ctx/*.index.json.gz; do
  $PY -I prepare_context2.py --name $(basename $ix .index.json.gz) 2>&1 | grep -v -E "Token indices|OMP"
done
ls comet_inputs_ctx2/*.triples.jsonl.gz > roihu/inputs_ctx2.txt
echo ALLDONE
