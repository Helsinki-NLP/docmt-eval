"""Segment-length experiment: merge aligned segments into chunks of at most T
XLM-R tokens and build COMET triples for them.

Conditions (per system and document):
  chunk<T>       consecutive combined@nl segments merged greedily while the
                 chunk's longest side max(src, mt, ref) stays <= T tokens; a
                 single segment longer than T stays alone
  chunk<T>para   the same, but never across a paragraph break of the
                 hypothesis (its line breaks)
  goldchunk<T>   whole gold paragraphs merged the same way
plus gold, unsplit and combined@nl copied from the existing index.

Chunk length is the sum of the segments' token counts per side (the token
count of the joined text differs by a token or so at most).

Only triples that are not already in comet_inputs/<name>.triples.jsonl.gz are
written, so nothing is scored twice. Triple ids in the new index:
  id <  n_base  -> line id of the base file   (comet_inputs/<name>.triples.jsonl.gz)
  id >= n_base  -> line id - n_base of the new (comet_inputs_chunks/<name>.triples.jsonl.gz)
The scores therefore resolve as np.concatenate([base_scores, new_scores]);
aggregate_comet.py does that when the index has "n_base".

  HF_HUB_OFFLINE=1 HF_HOME=hf-cache python -I prepare_chunks.py --root data/mt-metrics-eval-v2 \\
      --testset wmt24 --lp en-de --human mqm --perturb under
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

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_conditions import join, load, perturb, select, unescape  # noqa: E402

from docmt_eval import AlignConfig, Aligner  # noqa: E402
from docmt_eval.core import _sentences  # noqa: E402
from docmt_eval.segment import join_sentences  # noqa: E402

CHUNKS = (32, 64, 128, 256, 448)
PARA_CHUNKS = (128, 256)
GOLD_CHUNKS = (256, 448)
COPY = ("gold", "unsplit", "combined@nl")

_G = {}


def _init(slang, tgt):
    _G.update(slang=slang, tgt=tgt, aligner=Aligner(
        AlignConfig(method="combined"), splitter="regex", ref_splitter="regex",
        src_splitter="regex", lang=tgt, src_lang=slang))


def _work(job):
    """-> combined@nl segments as (src, mt, ref, hyp_paragraph or None)."""
    s, di, src, hyp, ref = job
    tgt = _G["tgt"]
    hyp_p = [p for p in hyp if p]
    ref_p = [p for p in ref if p]
    hyp_text = join(hyp_p, tgt, "\n")
    segs = _G["aligner"].align_document(hyp_text, [ref_p], src=src)
    # hypothesis sentence -> paragraph, splitting exactly as the aligner does
    para_of = []
    for k, line in enumerate(hyp_text.split("\n")):
        para_of += [k] * len(_sentences(line, "regex", tgt, "split"))
    n_hyp = len(_sentences(hyp_text, "regex", tgt, "split"))
    if len(para_of) != n_hyp:
        raise RuntimeError(f"paragraph map mismatch {s} doc {di}: {len(para_of)} vs {n_hyp}")
    out = [(sg.src or "", sg.hyp, sg.refs[0], para_of[sg.hyp_ids[0]] if sg.hyp_ids else None,
            para_of[sg.hyp_ids[-1]] if sg.hyp_ids else None) for sg in segs]
    return s, di, out


def chunk(units, ntok, T, breaks=None):
    """Greedy merge. units: list of items, ntok(item) -> (src, mt, ref) token counts;
    breaks[i] True = never merge unit i into the chunk before it. -> list of index lists."""
    chunks, cur, cur_len = [], [], np.zeros(3)
    for i, u in enumerate(units):
        n = np.array(ntok(u), dtype=float)
        if cur and (max(cur_len + n) > T or (breaks is not None and breaks[i])):
            chunks.append(cur)
            cur, cur_len = [], np.zeros(3)
        cur.append(i)
        cur_len += n
    if cur:
        chunks.append(cur)
    return chunks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--testset", required=True)
    ap.add_argument("--lp", required=True)
    ap.add_argument("--human", default="mqm")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--min-cov", type=float, default=0.8)
    ap.add_argument("--perturb", choices=("none", "under", "over"), default="none")
    ap.add_argument("--rate", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-docs", type=int, default=0, help="testing only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--base-dir", default="comet_inputs")
    ap.add_argument("--out-dir", default="comet_inputs_chunks")
    a = ap.parse_args(argv)

    t0 = time.time()
    name = f"{a.testset}.{a.lp}.{a.perturb}"
    with gzip.open(os.path.join(a.base_dir, name + ".index.json.gz"), "rt", encoding="utf-8") as f:
        base_ix = json.load(f)
    with gzip.open(os.path.join(a.base_dir, name + ".triples.jsonl.gz"), "rt", encoding="utf-8") as f:
        base_tr = [tuple(json.loads(ln)[k] for k in ("src", "mt", "ref")) for ln in f]
    n_base = len(base_tr)
    tid = {t: i for i, t in enumerate(base_tr)}

    data = load(a.root, a.testset, a.lp, a.human, a.ref)
    systems, docs = select(data, a.min_cov)
    if systems != base_ix["systems"] or [d[0] for d in docs] != base_ix["docs"]:
        raise SystemExit("system/document selection differs from the base index")
    n_docs = a.max_docs or len(docs)
    slang, tgt = a.lp.split("-")[0][:2], a.lp.split("-")[1][:2]

    jobs, gold = [], {}
    for s in systems:
        for di, (doc, _, lo, hi) in enumerate(docs):
            src = [unescape(data["src"][i]) for i in range(lo, hi)]
            hyp = [unescape(data["outs"][s][i]) for i in range(lo, hi)]
            ref = [unescape(data["ref"][i]) for i in range(lo, hi)]
            rng = random.Random(f"{a.seed}|{s}|{doc}")  # identical to score_conditions.py
            hyp, ref, _ = perturb(hyp, ref, a.perturb, a.rate, rng, tgt)
            if di < n_docs:
                jobs.append((s, di, src, hyp, ref))
                gold[(s, di)] = list(zip(src, hyp, ref))

    aligned = {}
    with Pool(a.workers, initializer=_init, initargs=(slang, tgt)) as pool:
        for s, di, out in pool.imap_unordered(_work, jobs, chunksize=4):
            aligned[(s, di)] = out

    # sanity: re-aligned segments are exactly the base combined@nl triples
    for (s, di), segs in aligned.items():
        want = base_ix["segs"]["combined@nl"][s][di]
        got = [tid.get(x[:3]) for x in segs]
        if got != want:
            raise SystemExit(f"re-alignment differs from base for {s} doc {di}")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("xlm-roberta-large")
    texts = sorted({t for segs in aligned.values() for x in segs for t in x[:3]}
                   | {t for g in gold.values() for x in g for t in x})
    ntok = dict(zip(texts, (len(x) for x in tok(texts, add_special_tokens=False)["input_ids"])))

    new_tr = []

    def triple_id(t):
        if t not in tid:
            tid[t] = n_base + len(new_tr)
            new_tr.append(t)
        return tid[t]

    def merged(units, groups, sep_join):
        return [triple_id(tuple(sep_join([units[i][k] for i in g], k) for k in range(3))) for g in groups]

    def seg_join(parts, k):  # aligned segments: same joining as the aligner
        return join_sentences(parts)

    def para_join(parts, k):  # gold paragraphs: as in prepare_comet "unsplit"
        return join([p for p in parts if p], slang if k == 0 else tgt, " ")

    def tok3(u):
        return tuple(ntok[x] for x in u[:3])

    conds = list(COPY) + [f"chunk{T}" for T in CHUNKS] + [f"chunk{T}para" for T in PARA_CHUNKS] \
        + [f"goldchunk{T}" for T in GOLD_CHUNKS]
    segs = {c: {s: [] for s in systems} for c in conds}
    seg_tokens = {c: [] for c in conds}
    for s in systems:
        for di in range(n_docs):
            al, gp = aligned[(s, di)], gold[(s, di)]
            for c in COPY:
                ids = base_ix["segs"][c][s][di]
                segs[c][s].append(ids)
                units = al if c == "combined@nl" else None
                if units is not None:
                    seg_tokens[c] += [max(tok3(u)) for u in units]
                elif c == "gold":
                    seg_tokens[c] += [max(tok3(u)) for u in gp]
                else:
                    seg_tokens[c].append(max(np.sum([tok3(u) for u in gp], axis=0)))
            breaks = []
            last = None
            for u in al:
                breaks.append(u[3] is not None and last is not None and u[3] != last)
                if u[4] is not None:
                    last = u[4]
            for T in CHUNKS:
                g = chunk(al, tok3, T)
                segs[f"chunk{T}"][s].append(merged(al, g, seg_join))
                seg_tokens[f"chunk{T}"] += [max(np.sum([tok3(al[i]) for i in x], axis=0)) for x in g]
            for T in PARA_CHUNKS:
                g = chunk(al, tok3, T, breaks)
                segs[f"chunk{T}para"][s].append(merged(al, g, seg_join))
                seg_tokens[f"chunk{T}para"] += [max(np.sum([tok3(al[i]) for i in x], axis=0)) for x in g]
            for T in GOLD_CHUNKS:
                g = chunk(gp, tok3, T)
                segs[f"goldchunk{T}"][s].append(merged(gp, g, para_join))
                seg_tokens[f"goldchunk{T}"] += [max(np.sum([tok3(gp[i]) for i in x], axis=0)) for x in g]

    os.makedirs(a.out_dir, exist_ok=True)
    with gzip.open(os.path.join(a.out_dir, name + ".triples.jsonl.gz"), "wt", encoding="utf-8") as f:
        for src, mt, ref in new_tr:
            f.write(json.dumps({"src": src, "mt": mt, "ref": ref}, ensure_ascii=False) + "\n")
    n_pairs = len(systems) * n_docs
    stats = {c: {"segments": len(seg_tokens[c]) if seg_tokens[c] else None,
                 "seg_per_doc": sum(len(x) for v in segs[c].values() for x in v) / n_pairs,
                 "mean_tokens": float(np.mean(seg_tokens[c])) if seg_tokens[c] else None}
             for c in conds}
    new_tokens = int(sum(ntok.get(x, 0) for t in new_tr for x in t)) if new_tr else 0
    keep = {k: v for k, v in base_ix.items() if k not in ("segs", "n_triples", "n_segments", "empty_src")}
    if a.max_docs:
        keep["docs"], keep["domains"], keep["doc_nseg"] = (keep[k][:n_docs] for k in ("docs", "domains", "doc_nseg"))
        keep["human_doc"] = {s: v[:n_docs] for s, v in keep["human_doc"].items()}
    index = dict(keep, base_triples=os.path.join(a.base_dir, name + ".triples.jsonl.gz"),
                 n_base=n_base, n_triples=n_base + len(new_tr), n_new=len(new_tr),
                 new_tokens_approx=new_tokens, empty_src={}, chunk_stats=stats, segs=segs)
    with gzip.open(os.path.join(a.out_dir, name + ".index.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(index, f)
    print(f"{name}: {len(new_tr)} new triples (~{new_tokens / 1e6:.2f} M tokens), "
          f"{time.time() - t0:.0f}s | " + " ".join(
              f"{c}={v['seg_per_doc']:.1f}/{v['mean_tokens']:.0f}" if v["mean_tokens"] else
              f"{c}={v['seg_per_doc']:.1f}/-" for c, v in stats.items()), file=sys.stderr)


if __name__ == "__main__":
    main()
