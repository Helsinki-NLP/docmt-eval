"""Context experiment, round 2: where does the hypothesis' context come from?

doccomet2 (prepare_context.py) follows Vernikos et al. 2022: the hypothesis
gets the preceding *reference* segments as context. Two variants on the same
combined@nl segments (src and ref context unchanged, pooling restricted to
the current segment as before):
  doccomet2hyp   hypothesis gets its own preceding segments (system output)
  doccomet2mt0   hypothesis gets no context (src and ref still do)
All conditions of comet_inputs_ctx/ are copied, so one table holds everything.
Triples already in comet_inputs, comet_inputs_chunks or comet_inputs_ctx are
reused; the index lists those three parts plus the new file.

  HF_HUB_OFFLINE=1 HF_HOME=hf-cache python -I prepare_context2.py --name wmt24.en-de.none
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prepare_context import K, MAX_TOK, key, read_triples  # noqa: E402

VARIANTS = {"doccomet2hyp": "mt", "doccomet2mt0": None}  # where the hypothesis context comes from


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ctx-dir", default="comet_inputs_ctx")
    ap.add_argument("--out-dir", default="comet_inputs_ctx2")
    a = ap.parse_args(argv)
    t0 = time.time()

    ix = json.load(gzip.open(os.path.join(a.ctx_dir, a.name + ".index.json.gz"), "rt"))
    parts = ix["parts"]
    old = [t for p in parts for t in read_triples(p["triples"])]
    if len(old) != sum(p["n"] for p in parts):
        raise SystemExit("part sizes do not match the index")
    n_old = len(old)
    n_base = parts[0]["n"]
    tid = {}
    for i, t in enumerate(old):
        tid.setdefault(key(t), i)
    new = []

    def triple_id(t):
        k = key(t)
        if k not in tid:
            tid[k] = n_old + len(new)
            new.append(t)
        return tid[k]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("xlm-roberta-large")
    texts = sorted({t[f] for t in old[:n_base] for f in ("src", "mt", "ref")})
    ntok = dict(zip(texts, (len(x) for x in tok(texts, add_special_tokens=False)["input_ids"])))

    def with_context(cur, ctx):
        ctx = [c for c in ctx if c]
        while ctx and sum(ntok.get(c, len(c)) + 2 for c in ctx) + ntok.get(cur, len(cur)) > MAX_TOK:
            ctx = ctx[1:]
        return ctx

    segs = dict(ix["segs"])
    for v in VARIANTS:
        segs[v] = {s: [] for s in ix["systems"]}
    for s in ix["systems"]:
        for ids in segs["combined@nl"][s]:
            al = [old[i] for i in ids]
            for v, mt_from in VARIANTS.items():
                dc = []
                for i, cur in enumerate(al):
                    prev = al[max(0, i - K): i]
                    src_ctx = with_context(cur["src"], [p["src"] for p in prev])
                    ref_ctx = with_context(cur["ref"], [p["ref"] for p in prev])
                    mt_ctx = with_context(cur["mt"], [p[mt_from] for p in prev]) if mt_from else []
                    if not (src_ctx or ref_ctx or mt_ctx):
                        dc.append(ids[i])
                    else:
                        dc.append(triple_id({"src": cur["src"], "mt": cur["mt"], "ref": cur["ref"],
                                             "src_ctx": src_ctx, "mt_ctx": mt_ctx, "ref_ctx": ref_ctx}))
                segs[v][s].append(dc)

    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, a.name + ".triples.jsonl.gz")
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for t in new:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    index = dict(ix, parts=parts + [{"triples": out, "n": len(new)}], n_triples=n_old + len(new),
                 n_new=len(new), segs=segs)
    index.pop("n_new_doccomet", None)
    index.pop("n_context_trimmed", None)
    with gzip.open(os.path.join(a.out_dir, a.name + ".index.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(index, f)
    reused = {v: sum(i < n_old for d in segs[v].values() for ids in d for i in ids) for v in VARIANTS}
    print(f"{a.name}: {len(new)} new triples; reused ids {reused}, {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
