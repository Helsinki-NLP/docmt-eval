"""Score WMT systems under gold / aligned / unsplit conditions.

For one test set and language pair from an mt-metrics-eval data directory:
  * keep documents whose segments are (mostly) human-annotated for all systems,
  * build per-system document outputs by concatenating the gold segments,
  * score each document (and each system) with BLEU/chrF/chrF++/TER under
      gold      - gold segment (paragraph) pairs, corpus metric over them
      unsplit   - whole document as one segment
      <aligner> - concatenated output re-split and aligned with docmt-eval
                  (references are given as gold paragraphs, then sentence-split)
  * write JSON with human and metric scores per (system, doc) and per system.

Usage:
  python -I score_conditions.py --root ~/.mt-metrics-eval/mt-metrics-eval-v2 \
      --testset wmt24 --lp en-de --human mqm --out results/wmt24.en-de.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

from sacrebleu.metrics import BLEU, CHRF, TER

from docmt_eval import AlignConfig, Aligner, join_sentences, split_sentences

NO_TRANSLATION = "NO TRANSLATION"
METRICS = ("bleu", "chrf", "chrf++", "ter")
CJK = {"zh", "ja", "ko"}


# ---------------------------------------------------------------- data

def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [None if ln.rstrip("\n") == NO_TRANSLATION else ln.rstrip("\n") for ln in f]


def read_scores(path):
    scores = defaultdict(list)
    with open(path) as f:
        for ln in f:
            name, val = ln.split()
            scores[name].append(None if val == "None" else float(val))
    return dict(scores)


def unescape(t):
    # mtme stores one segment per line; paragraph-internal breaks may be escaped
    return None if t is None else t.replace("\\n", "\n")


def load(root, testset, lp, human, ref_name=None, seg_level="seg"):
    d = os.path.join(root, testset)
    docs_lines = read_lines(os.path.join(d, "documents", f"{lp}.docs"))
    doc_ids = [ln.split()[1] for ln in docs_lines]
    domains = [ln.split()[0] for ln in docs_lines]
    src = read_lines(os.path.join(d, "sources", f"{lp}.txt"))
    refs = {}
    for fn in os.listdir(os.path.join(d, "references")):
        if fn.startswith(lp + ".") and fn.endswith(".txt"):
            refs[fn.split(".")[-2]] = read_lines(os.path.join(d, "references", fn))
    if ref_name is None:
        ref_name = "refA" if "refA" in refs else sorted(refs)[0]
    outs = {}
    sysdir = os.path.join(d, "system-outputs", lp)
    for fn in os.listdir(sysdir):
        name, ext = os.path.splitext(fn)
        if ext == ".txt":
            outs[name] = read_lines(os.path.join(sysdir, fn))
    hs = read_scores(os.path.join(d, "human-scores", f"{lp}.{human}.{seg_level}.score"))
    # contiguous document spans
    spans, start = [], 0
    for i in range(1, len(doc_ids) + 1):
        if i == len(doc_ids) or doc_ids[i] != doc_ids[start]:
            spans.append((doc_ids[start], domains[start], start, i))
            start = i
    return dict(src=src, ref=refs[ref_name], ref_name=ref_name, refs=refs,
                outs=outs, human=hs, spans=spans)


def select(data, min_cov=0.8, include_human=False):
    """Systems with human scores, and docs annotated for all of them."""
    systems = [s for s in data["human"] if s in data["outs"]
               and any(v is not None for v in data["human"][s])]  # mtme lists unannotated systems as all-None
    if not include_human:
        systems = [s for s in systems if s not in data["refs"]]
    keep = []
    for doc, dom, a, b in data["spans"]:
        if doc == "canary":  # WMT24 canary GUID line, not a real document
            continue
        if any(data["ref"][i] is None for i in range(a, b)):
            continue
        ok = True
        for s in systems:
            if any(data["outs"][s][i] is None for i in range(a, b)):
                ok = False
                break
            ann = [data["human"][s][i] for i in range(a, b) if data["human"][s][i] is not None]
            if len(ann) < min_cov * (b - a) or not ann:
                ok = False
                break
        if ok:
            keep.append((doc, dom, a, b))
    return systems, keep


# ---------------------------------------------------------------- scoring

def make_metrics(tgt, names=METRICS):
    tok = "zh" if tgt == "zh" else ("ja-mecab" if tgt == "ja" else ("ko-mecab" if tgt == "ko" else "13a"))
    try:
        bleu = BLEU(tokenize=tok)
    except Exception:  # mecab missing: fall back to char-level
        bleu = BLEU(tokenize="char")
    allm = {
        "bleu": bleu,
        "chrf": CHRF(),
        "chrf++": CHRF(word_order=2),
        # sacrebleu applies asian_support only together with normalized=True
        "ter": TER(normalized=True, asian_support=True) if tgt in CJK else TER(),
    }
    return {m: allm[m] for m in names}


# ---------------------------------------------------------------- perturbation

def perturb(hyp_paras, ref_paras, mode, rate, rng, lang):
    """SEGALE-style perturbation: drop a share of sentences.

    mode "under" drops hypothesis sentences (omissions), "over" drops
    reference sentences (so the hypothesis has extra content). Only paragraphs
    that lose a sentence are rebuilt; a paragraph that loses all its sentences
    becomes "" (kept as an empty slot so gold stays paragraph-aligned).
    Returns (hyp_paras, ref_paras, n_dropped).
    """
    if mode == "none":
        return hyp_paras, ref_paras, 0
    side = list(hyp_paras if mode == "under" else ref_paras)
    sents = [split_sentences(p, "regex", lang) for p in side]
    ids = [(i, j) for i, ss in enumerate(sents) for j in range(len(ss))]
    n = len(ids)
    if n < 2:  # never empty a whole document
        return hyp_paras, ref_paras, 0
    k = min(max(1, round(rate * n)), n - 1)
    drop = set(rng.sample(ids, k))
    for i, ss in enumerate(sents):
        if any((i, j) in drop for j in range(len(ss))):
            side[i] = join_sentences([x for j, x in enumerate(ss) if (i, j) not in drop])
    if mode == "under":
        return side, list(ref_paras), k
    return list(hyp_paras), side, k


def stats_of(metric, hyps, refs):
    """Sufficient statistics summed over segments (so docs and systems add up)."""
    import numpy as np
    st = metric._extract_corpus_statistics(hyps, [refs])
    return [float(x) for x in np.sum(np.array(st, dtype=float), axis=0)]


def score_from_stats(metric, st):
    import numpy as np
    return float(metric._compute_score_from_stats(np.array(st)).score)


def join(paras, tgt, sep):
    return sep.join(p.strip() for p in paras) if tgt not in CJK or sep == "\n" else "".join(p.strip() for p in paras)


def segments_for(cond, hyp_paras, ref_paras, tgt, aligners):
    if cond == "gold":
        return hyp_paras, ref_paras, None
    # other conditions: paragraphs emptied by a perturbation are just gone
    hyp_paras = [p for p in hyp_paras if p]
    ref_paras = [p for p in ref_paras if p]
    if cond == "unsplit":
        return [join(hyp_paras, tgt, " ")], [join(ref_paras, tgt, " ")], None
    name, sep = cond.split("@") if "@" in cond else (cond, "space")
    hyp = join(hyp_paras, tgt, "\n" if sep == "nl" else " ")
    segs = aligners[name].align_document(hyp, [ref_paras])
    shapes = [s.shape for s in segs]
    return [s.hyp for s in segs], [s.refs[0] for s in segs], shapes


_G = {}


def _init(tgt, conds, names):
    _G["metrics"] = make_metrics(tgt, names)
    _G["tgt"] = tgt
    _G["conds"] = conds
    split_lang = tgt
    _G["aligners"] = {
        m: Aligner(AlignConfig(method=m), splitter="regex", ref_splitter="regex", lang=split_lang)
        for m in ("length", "lexical", "combined")
    }


def _work(job):
    """job = (system, doc_index, hyp_paras, ref_paras) -> stats per cond/metric."""
    sysname, di, hyp_paras, ref_paras = job
    out = {}
    for cond in _G["conds"]:
        t0 = time.time()
        hyps, refs, shapes = segments_for(cond, hyp_paras, ref_paras, _G["tgt"], _G["aligners"])
        rec = {"n_seg": len(hyps), "sec": 0.0}
        for m, metric in _G["metrics"].items():
            rec[m] = stats_of(metric, hyps, refs)
        rec["sec"] = time.time() - t0
        if shapes is not None:
            rec["n_11"] = sum(1 for s in shapes if s == "1-1")
            rec["n_null"] = sum(1 for s in shapes if s.startswith("0-") or s.endswith("-0"))
        out[cond] = rec
    return sysname, di, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--testset", required=True)
    ap.add_argument("--lp", required=True)
    ap.add_argument("--human", default="mqm")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--min-cov", type=float, default=0.8)
    ap.add_argument("--conds", default="gold,unsplit,length,lexical,combined,combined@nl")
    ap.add_argument("--metrics", default=",".join(METRICS))
    ap.add_argument("--perturb", choices=("none", "under", "over"), default="none")
    ap.add_argument("--rate", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-docs", type=int, default=0, help="debug: limit docs")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    data = load(a.root, a.testset, a.lp, a.human, a.ref)
    systems, docs = select(data, a.min_cov)
    if a.max_docs:
        docs = docs[: a.max_docs]
    tgt = a.lp.split("-")[1][:2]
    conds = a.conds.split(",")
    names = a.metrics.split(",")
    print(f"{a.testset} {a.lp}: {len(systems)} systems, {len(docs)}/{len(data['spans'])} docs, "
          f"{sum(b - a_ for _, _, a_, b in docs)} segments, ref={data['ref_name']}", file=sys.stderr)

    jobs = []
    n_dropped = 0
    for s in systems:
        for di, (doc, _, lo, hi) in enumerate(docs):
            hyp = [unescape(data["outs"][s][i]) for i in range(lo, hi)]
            ref = [unescape(data["ref"][i]) for i in range(lo, hi)]
            # same perturbation for every condition: seeded by (seed, system, doc)
            rng = random.Random(f"{a.seed}|{s}|{doc}")
            hyp, ref, k = perturb(hyp, ref, a.perturb, a.rate, rng, tgt)
            n_dropped += k
            jobs.append((s, di, hyp, ref))
    if a.perturb != "none":
        print(f"perturb={a.perturb} rate={a.rate}: dropped {n_dropped} sentences", file=sys.stderr)
    random.Random(0).shuffle(jobs)  # balance long docs across workers
    res = defaultdict(dict)
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(tgt, conds, names)) as pool:
        for k, (s, di, out) in enumerate(pool.imap_unordered(_work, jobs, chunksize=4)):
            res[s][di] = out
            if (k + 1) % 500 == 0:
                print(f"  {k + 1}/{len(jobs)} {time.time() - t0:.0f}s", file=sys.stderr)

    metrics = make_metrics(tgt, names)
    human_doc = {s: [] for s in systems}
    human_seg_all = {s: [] for s in systems}
    for s in systems:
        for _, _, lo, hi in docs:
            ann = [data["human"][s][i] for i in range(lo, hi) if data["human"][s][i] is not None]
            human_doc[s].append(sum(ann) / len(ann))
            human_seg_all[s].extend(ann)
    out = {
        "testset": a.testset, "lp": a.lp, "human": a.human, "ref": data["ref_name"],
        "perturb": a.perturb, "rate": a.rate, "seed": a.seed, "n_dropped": n_dropped,
        "systems": systems, "docs": [d[0] for d in docs], "domains": [d[1] for d in docs],
        "doc_nseg": [d[3] - d[2] for d in docs],
        "human_doc": human_doc,
        "human_sys": {s: sum(v) / len(v) for s, v in human_seg_all.items()},
        "metric_doc": {}, "metric_sys": {}, "align_stats": {},
    }
    for cond in conds:
        for m, metric in metrics.items():
            key = f"{m}|{cond}"
            out["metric_doc"][key] = {s: [score_from_stats(metric, res[s][di][cond][m])
                                          for di in range(len(docs))] for s in systems}
            out["metric_sys"][key] = {}
            for s in systems:
                tot = None
                for di in range(len(docs)):
                    st = res[s][di][cond][m]
                    tot = list(st) if tot is None else [x + y for x, y in zip(tot, st)]
                out["metric_sys"][key][s] = score_from_stats(metric, tot)
        recs = [res[s][di][cond] for s in systems for di in range(len(docs))]
        out["align_stats"][cond] = {
            "segments": sum(r["n_seg"] for r in recs),
            "one_to_one": sum(r.get("n_11", r["n_seg"]) for r in recs),
            "null": sum(r.get("n_null", 0) for r in recs),
            "sec": sum(r["sec"] for r in recs),
        }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"wrote {a.out} in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
