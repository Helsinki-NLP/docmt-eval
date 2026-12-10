"""COMET follow-up analysis.
 1. check comet_scores vs comet_inputs (lengths, done files, GPU seconds)
 2. doc-level Pearson per pair: gold / unsplit / best aligned, COMET-22 vs chrF
 3. truncation split: docs whose whole-document src or ref exceeds 510 XLM-R
    tokens ("long") vs the rest; doc-level Pearson per condition on each subset
    (pooled over all systems).
   python -I comet_analysis.py [modelshort] [metric]
"""

from __future__ import annotations

import glob
import gzip
import json
import os
import sys

import numpy as np
import scipy.stats

LIMIT = 510
ALIGNED = ("length", "lexical", "combined", "combined@nl")
CONDS = ("gold", "unsplit") + ALIGNED


def pearson(d, key, systems, docs_idx):
    g = [d["human_doc"][s][i] for s in systems for i in docs_idx]
    m = [d["metric_doc"][key][s][i] for s in systems for i in docs_idx]
    return scipy.stats.pearsonr(g, m)[0] if len(g) > 2 else float("nan")


def main():
    short = sys.argv[1] if len(sys.argv) > 1 else "wmt22-comet-da"
    metric = sys.argv[2] if len(sys.argv) > 2 else "comet22"

    print("== 1. score files")
    tot_sec, models, problems = 0.0, set(), []
    for ix_path in sorted(glob.glob("comet_inputs/*.index.json.gz")):
        name = os.path.basename(ix_path).replace(".index.json.gz", "")
        n = json.load(gzip.open(ix_path, "rt"))["n_triples"]
        sc, dn = f"comet_scores/{name}.{short}.scores.npy", f"comet_scores/{name}.{short}.done.json"
        if not (os.path.exists(sc) and os.path.exists(dn)):
            problems.append(f"{name}: missing")
            continue
        arr = np.load(sc)
        done = json.load(open(dn))
        tot_sec += done["seconds"]
        models.add(done["model"])
        if len(arr) != n or done["n"] != n or not np.all(np.isfinite(arr)):
            problems.append(f"{name}: {len(arr)} scores / done.n={done['n']} / index {n} / finite={np.all(np.isfinite(arr))}")
    print(f"   models {sorted(models)}; GPU scoring time {tot_sec:.0f}s ({tot_sec / 60:.1f} min); "
          f"problems: {problems or 'none'}")

    print("\n== 2. doc-level Pearson: gold / unsplit / best aligned (cond)")
    print(f"   {'pair':16s} {metric + ' gold':>12s} {'unsplit':>8s} {'best aligned':>22s} | "
          f"{'chrF gold':>9s} {'unsplit':>8s} {'best aligned':>22s}")
    for f in sorted(glob.glob(f"results/*.{metric}.json")):
        if ".under." in f or ".over." in f:
            continue
        stem = f[: -len(f".{metric}.json")]
        c = json.load(open(f))
        b = json.load(open(stem + ".json"))
        row = []
        for d, m in ((c, metric), (b, "chrf")):
            idx = range(len(d["docs"]))
            vals = {k: pearson(d, f"{m}|{k}", d["systems"], idx) for k in CONDS}
            best = max(ALIGNED, key=lambda k: vals[k])
            row.append(f"{vals['gold']:12.3f} {vals['unsplit']:8.3f} {vals[best]:9.3f} ({best:11s})")
        print(f"   {c['testset'] + ' ' + c['lp']:16s} " + " | ".join(row))

    print(f"\n== 3. truncation split (doc 'long' if whole-doc src or ref > {LIMIT} XLM-R tokens)")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("xlm-roberta-large")
    print(f"   {'pair':16s} {'subset':6s} {'docs':>4s}  " + " ".join(f"{k:>11s}" for k in CONDS))
    for f in sorted(glob.glob(f"results/*.{metric}.json")):
        if ".under." in f or ".over." in f:
            continue
        c = json.load(open(f))
        name = f"{c['testset']}.{c['lp']}.none"
        ix = json.load(gzip.open(f"comet_inputs/{name}.index.json.gz", "rt"))
        tr = [json.loads(ln) for ln in gzip.open(f"comet_inputs/{name}.triples.jsonl.gz", "rt")]
        s0 = c["systems"][0]
        long_doc = []
        for di in range(len(c["docs"])):
            t = tr[ix["segs"]["unsplit"][s0][di][0]]  # src/ref identical across systems
            n = max(len(x) for x in tok([t["src"], t["ref"]], add_special_tokens=False)["input_ids"])
            long_doc.append(n > LIMIT)
        for label, sel in (("long", True), ("short", False)):
            idx = [i for i, x in enumerate(long_doc) if x == sel]
            vals = [pearson(c, f"{metric}|{k}", c["systems"], idx) for k in CONDS]
            print(f"   {c['testset'] + ' ' + c['lp']:16s} {label:6s} {len(idx):4d}  "
                  + " ".join(f"{v:11.3f}" for v in vals))


if __name__ == "__main__":
    main()
