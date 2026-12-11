"""Context experiment: SLIDE-style windows and Doc-COMET-style context on top
of the combined@nl alignment (no re-alignment: the aligned segments are read
from the base index comet_inputs/<name>.index.json.gz).

Conditions (per system and document; n aligned segments s_0 .. s_{n-1}):
  slide<W>      for every i a window s_{max(0,i-W+1)} .. s_i joined into one
                segment (SLIDE, Raunak et al. 2024, stride 1); doc score =
                mean over the n windows
  slide<W>seg   the same windows, but every segment j gets the mean of the
                windows that contain it, and the doc score is the mean over
                segments (each window score enters with weight 1/c_j per
                segment j it covers; length weights use segment j's length)
  doccomet2     every s_i scored on its own with the (up to) 2 preceding
                aligned segments as context, pooling restricted to s_i
                (Doc-COMET, Vernikos et al. 2022, "Embarrassingly Easy
                Document-Level MT Metrics"; github.com/amazon-science/
                doc-mt-metrics). As in their add_context.py the source gets
                source context and both the hypothesis and the reference get
                *reference* context; parts are joined with the tokenizer's
                separator " </s> " by run_comet.py, which then calls
                model.enable_context() (the same masking code ships in
                unbabel-comet >= 2.1). Empty context segments are skipped;
                context is trimmed from the left so that context + segment
                stays within 500 XLM-R tokens per side.
plus gold, unsplit, combined@nl (base) and chunk32, chunk64 (chunk run).

Triple ids: [0, n_base) -> comet_inputs/<name>.triples.jsonl.gz,
[n_base, n_base + n_chunks) -> comet_inputs_chunks/<name>.triples.jsonl.gz,
from n_base + n_chunks -> comet_inputs_ctx/<name>.triples.jsonl.gz (new only).
The index lists these files under "parts"; aggregate_comet.py --part-scores
takes the three score files in that order.
Doc-COMET triples carry src_ctx / mt_ctx / ref_ctx lists next to src/mt/ref
(the current segment). A doc entry of a *seg condition is a dict
{"ids": window ids, "w": extra weights, "len": ids whose length is used for
--weight}.

  HF_HUB_OFFLINE=1 HF_HOME=hf-cache python -I prepare_context.py --name wmt24.en-de.none
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from docmt_eval.segment import join_sentences  # noqa: E402

WINDOWS = (2, 3, 4)
K = 2
MAX_TOK = 500
COPY_BASE = ("gold", "unsplit", "combined@nl")
COPY_CHUNKS = ("chunk32", "chunk64")


def read_triples(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f]


def key(t):
    return (t["src"], t["mt"], t["ref"], tuple(t.get("src_ctx", ())), tuple(t.get("mt_ctx", ())),
            tuple(t.get("ref_ctx", ())))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="e.g. wmt24.en-de.none")
    ap.add_argument("--base-dir", default="comet_inputs")
    ap.add_argument("--chunks-dir", default="comet_inputs_chunks")
    ap.add_argument("--out-dir", default="comet_inputs_ctx")
    ap.add_argument("--max-docs", type=int, default=0, help="testing only")
    a = ap.parse_args(argv)
    t0 = time.time()

    base_ix = json.load(gzip.open(os.path.join(a.base_dir, a.name + ".index.json.gz"), "rt"))
    chunk_ix = json.load(gzip.open(os.path.join(a.chunks_dir, a.name + ".index.json.gz"), "rt"))
    base_path = os.path.join(a.base_dir, a.name + ".triples.jsonl.gz")
    chunk_path = os.path.join(a.chunks_dir, a.name + ".triples.jsonl.gz")
    base_tr, chunk_tr = read_triples(base_path), read_triples(chunk_path)
    n_base, n_chunks = len(base_tr), len(chunk_tr)
    if chunk_ix["n_base"] != n_base:
        raise SystemExit("chunk index does not extend this base file")
    tid = {key(t): i for i, t in enumerate(base_tr + chunk_tr)}
    new = []

    def triple_id(t):
        k = key(t)
        if k not in tid:
            tid[k] = n_base + n_chunks + len(new)
            new.append(t)
        return tid[k]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("xlm-roberta-large")
    texts = sorted({t[f] for t in base_tr for f in ("src", "mt", "ref")})
    ntok = dict(zip(texts, (len(x) for x in tok(texts, add_special_tokens=False)["input_ids"])))

    trimmed = [0]

    def with_context(cur, ctx):
        """drop context from the left until context + current <= MAX_TOK (+2 per separator)"""
        ctx = [c for c in ctx if c]
        n0 = len(ctx)
        while ctx and sum(ntok.get(c, len(c)) + 2 for c in ctx) + ntok.get(cur, len(cur)) > MAX_TOK:
            ctx = ctx[1:]
        trimmed[0] += len(ctx) < n0
        return ctx

    systems = base_ix["systems"]
    n_docs = a.max_docs or len(base_ix["docs"])
    conds = list(COPY_BASE) + list(COPY_CHUNKS) + [f"slide{w}" for w in WINDOWS] \
        + [f"slide{w}seg" for w in WINDOWS] + [f"doccomet{K}"]
    segs = {c: {s: [] for s in systems} for c in conds}
    for s in systems:
        for d in range(n_docs):
            for c in COPY_BASE:
                segs[c][s].append(base_ix["segs"][c][s][d])
            for c in COPY_CHUNKS:
                segs[c][s].append(chunk_ix["segs"][c][s][d])
            ids = base_ix["segs"]["combined@nl"][s][d]
            al = [base_tr[i] for i in ids]
            n = len(al)
            for w in WINDOWS:
                win = []
                for i in range(n):
                    part = al[max(0, i - w + 1): i + 1]
                    win.append(ids[i] if len(part) == 1 else triple_id(
                        {f: join_sentences([p[f] for p in part]) for f in ("src", "mt", "ref")}))
                segs[f"slide{w}"][s].append(win)
                e_ids, e_w, e_len = [], [], []
                for j in range(n):
                    ends = range(j, min(j + w, n))  # windows ending at e contain j
                    for e in ends:
                        e_ids.append(win[e])
                        e_w.append(1.0 / len(ends))
                        e_len.append(ids[j])
                segs[f"slide{w}seg"][s].append({"ids": e_ids, "w": e_w, "len": e_len})
            dc = []
            for i in range(n):
                prev = al[max(0, i - K): i]
                cur = al[i]
                src_ctx = with_context(cur["src"], [p["src"] for p in prev])
                ref_ctx = with_context(cur["ref"], [p["ref"] for p in prev])
                mt_ctx = with_context(cur["mt"], [p["ref"] for p in prev])  # authors: hyp gets ref context
                if not (src_ctx or ref_ctx or mt_ctx):
                    dc.append(ids[i])
                else:
                    dc.append(triple_id({"src": cur["src"], "mt": cur["mt"], "ref": cur["ref"],
                                         "src_ctx": src_ctx, "mt_ctx": mt_ctx, "ref_ctx": ref_ctx}))
            segs[f"doccomet{K}"][s].append(dc)

    os.makedirs(a.out_dir, exist_ok=True)
    with gzip.open(os.path.join(a.out_dir, a.name + ".triples.jsonl.gz"), "wt", encoding="utf-8") as f:
        for t in new:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    keep = {k: v for k, v in base_ix.items() if k not in ("segs", "n_triples", "n_segments", "empty_src")}
    if a.max_docs:
        for k in ("docs", "domains", "doc_nseg"):
            keep[k] = keep[k][:n_docs]
        keep["human_doc"] = {s: v[:n_docs] for s, v in keep["human_doc"].items()}
    n_ctx = sum(1 for t in new if "src_ctx" in t)
    index = dict(keep, parts=[{"triples": base_path, "n": n_base}, {"triples": chunk_path, "n": n_chunks},
                              {"triples": os.path.join(a.out_dir, a.name + ".triples.jsonl.gz"), "n": len(new)}],
                 n_triples=n_base + n_chunks + len(new), n_new=len(new), n_new_doccomet=n_ctx,
                 n_context_trimmed=trimmed[0], empty_src={}, segs=segs)
    with gzip.open(os.path.join(a.out_dir, a.name + ".index.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(index, f)
    print(f"{a.name}: {len(new)} new triples ({len(new) - n_ctx} slide windows, {n_ctx} doccomet), "
          f"context trimmed on {trimmed[0]} sides, {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
