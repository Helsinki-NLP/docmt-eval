"""Omission oracle: "under" (10 % of hypothesis sentences dropped) WITHOUT
re-alignment.

The real "under" run re-aligns the shortened hypothesis, so segment
boundaries (and with them the Doc-COMET context of the following segments)
can change around an omission. Here the alignment of the unperturbed
hypothesis (combined@nl) is kept and the dropped sentences, recomputed with
exactly the same RNG as score_conditions.perturb, are removed inside their
aligned segment. Source and reference segments are untouched.

Conditions (named like the unperturbed ones, so robustness.py compares them
with results/ctx2/<pair>.<metric>.json directly):
  combined@nl   plain COMET on the oracle segments
  doccomet2     reference context for the hypothesis: identical to "none"
                except for the segments that lost a sentence
  doccomet2hyp  hypothesis' own (oracle) context: the next 2 segments change too
Triples already in the "none" parts (comet_inputs, comet_inputs_chunks,
comet_inputs_ctx, comet_inputs_ctx2) are reused.

  HF_HUB_OFFLINE=1 HF_HOME=hf-cache python -I prepare_oracle.py \
      --root data/mt-metrics-eval-v2 --testset wmt24 --lp en-de --human mqm
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_context import K, MAX_TOK, key, read_triples  # noqa: E402
from score_conditions import join, load, perturb, select, split_sentences, unescape  # noqa: E402

from docmt_eval import AlignConfig, Aligner, join_sentences  # noqa: E402

_G = {}


def dropped_ids(hyp_paras, rate, rng, lang):
    """(paragraph, sentence) ids dropped by score_conditions.perturb(mode="under")"""
    sents = [split_sentences(p, "regex", lang) for p in hyp_paras]
    ids = [(i, j) for i, ss in enumerate(sents) for j in range(len(ss))]
    n = len(ids)
    if n < 2:
        return sents, set()
    k = min(max(1, round(rate * n)), n - 1)
    return sents, set(rng.sample(ids, k))


def _init(slang, tgt):
    _G.update(slang=slang, tgt=tgt, al=Aligner(AlignConfig(method="combined"), splitter="regex",
                                                ref_splitter="regex", src_splitter="regex",
                                                lang=tgt, src_lang=slang))


def _work(job):
    s, di, src, hyp, ref, drop_key, rate = job
    tgt = _G["tgt"]
    sents, drop = dropped_ids(hyp, rate, random.Random(drop_key), tgt)
    hyp_ne = [p for p in hyp if p]
    segs = _G["al"].align_document(join(hyp_ne, tgt, "\n"), [[p for p in ref if p]], src=src)
    # global sentence index of (paragraph, sentence) in the aligner's hypothesis sentences
    glob, g = {}, 0
    for i, p in enumerate(hyp):
        if p:
            for j in range(len(sents[i])):
                glob[(i, j)] = g
                g += 1
    gdrop = {glob[x] for x in drop if x in glob}
    flat = {glob[(i, j)]: x for i in range(len(hyp)) for j, x in enumerate(sents[i]) if (i, j) in glob}
    # the aligner must have split the hypothesis into exactly these sentences
    ok = sorted(i for seg in segs for i in seg.hyp_ids) == list(range(g)) and all(
        seg.hyp == join_sentences([flat[i] for i in seg.hyp_ids]) for seg in segs)
    # and the kept text must be that of the real "under" hypothesis (compared without
    # whitespace: perturb re-joins a paragraph, which can re-split differently)
    real, _, _ = perturb(hyp, ref, "under", rate, random.Random(drop_key), tgt)
    ok = ok and "".join("".join(real).split()) == "".join("".join(flat[i] for i in range(g) if i not in gdrop).split())
    out = []
    for seg in segs:
        keep = [flat[i] for i in seg.hyp_ids if i not in gdrop and i in flat]
        out.append(((seg.src or "", seg.hyp, seg.refs[0]), join_sentences(keep),
                    any(i in gdrop for i in seg.hyp_ids)))
    return s, di, out, ok, len(gdrop), len(drop)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--testset", required=True)
    ap.add_argument("--lp", required=True)
    ap.add_argument("--human", default="mqm")
    ap.add_argument("--min-cov", type=float, default=0.8)
    ap.add_argument("--rate", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--none-dir", default="comet_inputs_ctx2")
    ap.add_argument("--out-dir", default="comet_inputs_oracle")
    a = ap.parse_args(argv)
    t0 = time.time()
    name = f"{a.testset}.{a.lp}"

    ix = json.load(gzip.open(os.path.join(a.none_dir, name + ".none.index.json.gz"), "rt"))
    data = load(a.root, a.testset, a.lp, a.human, None)
    systems, docs = select(data, a.min_cov)
    if systems != ix["systems"] or [d[0] for d in docs] != ix["docs"][: len(docs)]:
        raise SystemExit("data selection differs from the none index")
    if a.max_docs:
        docs = docs[: a.max_docs]
    slang, tgt = a.lp.split("-")[0][:2], a.lp.split("-")[1][:2]

    parts = ix["parts"]
    old = [t for p in parts for t in read_triples(p["triples"])]
    n_old = len(old)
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

    jobs = []
    for s in systems:
        for di, (doc, _, lo, hi) in enumerate(docs):
            jobs.append((s, di, [unescape(data["src"][i]) for i in range(lo, hi)],
                         [unescape(data["outs"][s][i]) for i in range(lo, hi)],
                         [unescape(data["ref"][i]) for i in range(lo, hi)], f"{a.seed}|{s}|{doc}", a.rate))
    res = {}
    with Pool(a.workers, initializer=_init, initargs=(slang, tgt)) as pool:
        for s, di, out, ok, nd, nd_all in pool.imap_unordered(_work, jobs, chunksize=4):
            res[(s, di)] = (out, ok, nd, nd_all)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("xlm-roberta-large")
    ntok = {}

    def n_tok(x):
        if x not in ntok:
            ntok[x] = len(tok(x, add_special_tokens=False)["input_ids"])
        return ntok[x]

    def with_context(cur, ctx):
        ctx = [c for c in ctx if c]
        while ctx and sum(n_tok(c) + 2 for c in ctx) + n_tok(cur) > MAX_TOK:
            ctx = ctx[1:]
        return ctx

    conds = ("combined@nl", "doccomet2", "doccomet2hyp")
    segs = {c: {s: [] for s in systems} for c in conds}
    n_bad = n_mismatch = n_drop = n_drop_all = n_hit = n_seg = 0
    for s in systems:
        for di in range(len(docs)):
            out, ok, nd, nd_all = res[(s, di)]
            n_bad += not ok
            n_drop += nd
            n_drop_all += nd_all
            base = [old[i] for i in ix["segs"]["combined@nl"][s][di]]
            if [(t["src"], t["mt"], t["ref"]) for t in base] != [o[0] for o in out]:
                n_mismatch += 1
            src = [o[0][0] for o in out]
            ref = [o[0][2] for o in out]
            hyp = [o[1] for o in out]
            n_hit += sum(o[2] for o in out)
            n_seg += len(out)
            segs["combined@nl"][s].append([triple_id({"src": a_, "mt": b, "ref": c})
                                           for a_, b, c in zip(src, hyp, ref)])
            for c, mt_side in (("doccomet2", ref), ("doccomet2hyp", hyp)):
                ids = []
                for i in range(len(out)):
                    lo = max(0, i - K)
                    sc = with_context(src[i], src[lo:i])
                    rc = with_context(ref[i], ref[lo:i])
                    mc = with_context(hyp[i], mt_side[lo:i])
                    t = {"src": src[i], "mt": hyp[i], "ref": ref[i]}
                    if sc or rc or mc:
                        t.update(src_ctx=sc, mt_ctx=mc, ref_ctx=rc)
                    ids.append(triple_id(t))
                segs[c][s].append(ids)

    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, name + ".oracle.triples.jsonl.gz")
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for t in new:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    keep = {k: v for k, v in ix.items() if k not in ("segs", "parts", "n_triples", "n_new")}
    if a.max_docs:
        for k in ("docs", "domains", "doc_nseg"):
            keep[k] = keep[k][: len(docs)]
        keep["human_doc"] = {s: v[: len(docs)] for s, v in keep["human_doc"].items()}
    index = dict(keep, perturb="oracle", rate=a.rate, seed=a.seed, n_dropped=n_drop_all,
                 parts=parts + [{"triples": out_path, "n": len(new)}], n_triples=n_old + len(new),
                 n_new=len(new), n_docs_unmapped=n_bad, n_docs_alignment_mismatch=n_mismatch,
                 n_dropped_mapped=n_drop, n_segments_with_drop=n_hit, n_segments=n_seg, segs=segs)
    with gzip.open(os.path.join(a.out_dir, name + ".oracle.index.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(index, f)
    print(f"{name}.oracle: {len(new)} new triples; dropped {n_drop}/{n_drop_all} sentences mapped, "
          f"{n_hit}/{n_seg} segments changed; docs unmapped {n_bad}, alignment != none index {n_mismatch}; "
          f"{time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
