"""Build deduplicated (src, mt, ref) triples for COMET, per condition.

Uses exactly the same data selection, perturbation (same RNG seeding) and
segmentation as score_conditions.py, but keeps the source side:
  gold      - source / hyp / ref paragraphs
  unsplit   - whole documents
  <aligner> - Aligner.align_document(hyp, [ref_paras], src=src_paras); the
              source is mapped onto the reference sentences (1:1 if the
              sentence counts match, else length-based alignment)

Writes to --out-dir:
  <testset>.<lp>.<perturb>.triples.jsonl.gz   one {"src","mt","ref"} per line
  <testset>.<lp>.<perturb>.index.json.gz      metadata, human scores and
                                               segs[cond][system][doc] = [triple ids]

  python -I prepare_comet.py --root data/mt-metrics-eval-v2 --testset wmt24 \
      --lp en-de --human mqm --perturb under --out-dir comet_inputs
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_conditions import join, load, perturb, select, unescape  # noqa: E402

from docmt_eval import AlignConfig, Aligner  # noqa: E402

CONDS = "gold,unsplit,length,lexical,combined,combined@nl"


def segments_with_src(cond, src_paras, hyp_paras, ref_paras, slang, tgt, aligners):
    """-> list of (src, mt, ref); mirrors score_conditions.segments_for."""
    if cond == "gold":
        return list(zip(src_paras, hyp_paras, ref_paras))
    hyp_paras = [p for p in hyp_paras if p]
    ref_paras = [p for p in ref_paras if p]
    if cond == "unsplit":
        return [(join(src_paras, slang, " "), join(hyp_paras, tgt, " "), join(ref_paras, tgt, " "))]
    name, sep = cond.split("@") if "@" in cond else (cond, "space")
    hyp = join(hyp_paras, tgt, "\n" if sep == "nl" else " ")
    segs = aligners[name].align_document(hyp, [ref_paras], src=src_paras)
    return [(s.src or "", s.hyp, s.refs[0]) for s in segs]


_G = {}


def _init(slang, tgt, conds):
    _G.update(slang=slang, tgt=tgt, conds=conds)
    _G["aligners"] = {
        m: Aligner(AlignConfig(method=m), splitter="regex", ref_splitter="regex",
                   src_splitter="regex", lang=tgt, src_lang=slang)
        for m in ("length", "lexical", "combined")
    }


def _work(job):
    s, di, src, hyp, ref = job
    return s, di, {c: segments_with_src(c, src, hyp, ref, _G["slang"], _G["tgt"], _G["aligners"])
                   for c in _G["conds"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--testset", required=True)
    ap.add_argument("--lp", required=True)
    ap.add_argument("--human", default="mqm")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--min-cov", type=float, default=0.8)
    ap.add_argument("--conds", default=CONDS)
    ap.add_argument("--perturb", choices=("none", "under", "over"), default="none")
    ap.add_argument("--rate", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)

    t0 = time.time()
    data = load(a.root, a.testset, a.lp, a.human, a.ref)
    systems, docs = select(data, a.min_cov)
    if a.max_docs:
        docs = docs[: a.max_docs]
    slang, tgt = a.lp.split("-")[0][:2], a.lp.split("-")[1][:2]
    conds = a.conds.split(",")

    jobs, n_dropped = [], 0
    for s in systems:
        for di, (doc, _, lo, hi) in enumerate(docs):
            src = [unescape(data["src"][i]) for i in range(lo, hi)]
            hyp = [unescape(data["outs"][s][i]) for i in range(lo, hi)]
            ref = [unescape(data["ref"][i]) for i in range(lo, hi)]
            rng = random.Random(f"{a.seed}|{s}|{doc}")  # identical to score_conditions.py
            hyp, ref, k = perturb(hyp, ref, a.perturb, a.rate, rng, tgt)
            n_dropped += k
            jobs.append((s, di, src, hyp, ref))

    res = {}
    with Pool(a.workers, initializer=_init, initargs=(slang, tgt, conds)) as pool:
        for s, di, out in pool.imap_unordered(_work, jobs, chunksize=4):
            res[(s, di)] = out

    triples, tid = [], {}
    segs = {c: {s: [] for s in systems} for c in conds}
    empty_src = Counter()
    for c in conds:
        for s in systems:
            for di in range(len(docs)):
                ids = []
                for t in res[(s, di)][c]:
                    if not t[0]:
                        empty_src[c] += 1
                    if t not in tid:
                        tid[t] = len(triples)
                        triples.append(t)
                    ids.append(tid[t])
                segs[c][s].append(ids)

    human_doc = {s: [] for s in systems}
    human_seg_all = {s: [] for s in systems}
    for s in systems:
        for _, _, lo, hi in docs:
            ann = [data["human"][s][i] for i in range(lo, hi) if data["human"][s][i] is not None]
            human_doc[s].append(sum(ann) / len(ann))
            human_seg_all[s].extend(ann)

    os.makedirs(a.out_dir, exist_ok=True)
    name = f"{a.testset}.{a.lp}.{a.perturb}"
    with gzip.open(os.path.join(a.out_dir, name + ".triples.jsonl.gz"), "wt", encoding="utf-8") as f:
        for src, mt, ref in triples:
            f.write(json.dumps({"src": src, "mt": mt, "ref": ref}, ensure_ascii=False) + "\n")
    index = {
        "testset": a.testset, "lp": a.lp, "human": a.human, "ref": data["ref_name"],
        "perturb": a.perturb, "rate": a.rate, "seed": a.seed, "n_dropped": n_dropped,
        "systems": systems, "docs": [d[0] for d in docs], "domains": [d[1] for d in docs],
        "doc_nseg": [d[3] - d[2] for d in docs],
        "human_doc": human_doc,
        "human_sys": {s: sum(v) / len(v) for s, v in human_seg_all.items()},
        "n_triples": len(triples),
        "n_segments": {c: sum(len(x) for s in systems for x in segs[c][s]) for c in conds},
        "empty_src": dict(empty_src),
        "segs": segs,
    }
    with gzip.open(os.path.join(a.out_dir, name + ".index.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(index, f)
    print(f"{name}: {len(systems)} systems, {len(docs)} docs, {len(triples)} unique triples "
          f"({sum(index['n_segments'].values())} segments), empty src {dict(empty_src)}, "
          f"{time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
