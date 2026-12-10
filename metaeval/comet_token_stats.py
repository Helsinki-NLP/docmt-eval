"""Count XLM-R tokens of COMET inputs: how many segments per condition exceed
the 512-token encoder limit (any of src/mt/ref), plus totals for GPU time
estimates.   python -I comet_token_stats.py comet_inputs/*.index.json.gz
"""

from __future__ import annotations

import gzip
import json
import os
import sys

import numpy as np
from transformers import AutoTokenizer

LIMIT = 510  # 512 minus <s> and </s>


def main():
    tok = AutoTokenizer.from_pretrained("xlm-roberta-large")
    grand = 0
    print("file triples tokens(max-field sum) | segments >512 tokens per cond (of total)")
    for ix_path in sys.argv[1:]:
        name = os.path.basename(ix_path).replace(".index.json.gz", "")
        ix = json.load(gzip.open(ix_path, "rt", encoding="utf-8"))
        tr = [json.loads(ln) for ln in gzip.open(ix_path.replace(".index.json.gz", ".triples.jsonl.gz"),
                                                  "rt", encoding="utf-8")]
        fields = {k: [t[k] for t in tr] for k in ("src", "mt", "ref")}
        lens = {k: np.array([len(x) for x in tok(v, add_special_tokens=False)["input_ids"]])
                for k, v in fields.items()}
        mx = np.maximum(np.maximum(lens["src"], lens["mt"]), lens["ref"])
        tot = int(lens["src"].sum() + lens["mt"].sum() + lens["ref"].sum())
        grand += tot
        over = {}
        for c, per_sys in ix["segs"].items():
            ids = np.array([i for docs in per_sys.values() for d in docs for i in d], dtype=np.int64)
            over[c] = f"{int((mx[ids] > LIMIT).sum())}/{len(ids)}"
        print(f"{name} {len(tr)} {tot} | " + " ".join(f"{c}={v}" for c, v in over.items()), flush=True)
    print(f"TOTAL tokens (src+mt+ref) {grand}")


if __name__ == "__main__":
    main()
