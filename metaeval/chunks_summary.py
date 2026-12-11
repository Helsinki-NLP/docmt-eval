"""Summary of the segment-length (and context) experiments: per pair, means
and mean ranks per testset.
   python -I chunks_summary.py > results/chunks/summary.txt
   python -I chunks_summary.py --dir results/ctx --conds gold,unsplit,...  > results/ctx/summary.txt"""
import argparse, csv, glob, os
import numpy as np
from scipy.stats import rankdata

CONDS = ["gold", "unsplit", "combined@nl", "chunk32", "chunk64", "chunk128", "chunk256", "chunk448",
         "chunk128para", "chunk256para", "goldchunk256", "goldchunk448"]
SHORT = ["gold", "unspl", "c@nl", "32", "64", "128", "256", "448", "128p", "256p", "g256", "g448"]
ABBREV = {"gold": "gold", "unsplit": "unspl", "combined@nl": "c@nl", "doccomet2": "doc2", "doccomet2hyp": "d2hyp", "doccomet2mt0": "d2mt0"}

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/chunks")
ap.add_argument("--conds", help="comma-separated (default: the chunk conditions)")
args = ap.parse_args()
if args.conds:
    CONDS = args.conds.split(",")
    SHORT = [ABBREV.get(c, c.replace("chunk", "c").replace("slide", "sl"))[:6] for c in CONDS]


def fmt(x):
    return f"{x:6.3f}"


def block(title, tab):
    """tab: {pair: {cond: value}}; prints per pair, means and mean ranks per testset."""
    print(f"\n== {title}")
    print(f"{'pair':12s}" + "".join(f"{s:>7s}" for s in SHORT))
    for k, d in tab.items():
        best = max(CONDS, key=d.get)
        print(f"{k:12s}" + "".join(("*" if c == best else " ") + fmt(d[c]) for c in CONDS))
    for ts in ("wmt24", "wmt25"):
        rows = [d for k, d in tab.items() if k.startswith(ts)]
        if not rows:
            continue
        m = np.array([[d[c] for c in CONDS] for d in rows])
        ranks = np.array([rankdata(-r) for r in m])
        print(f"{'mean ' + ts:12s}" + "".join(" " + fmt(x) for x in m.mean(0)))
        print(f"{'rank ' + ts:12s}" + "".join(f" {x:6.1f}" for x in ranks.mean(0)))


for metric in ("comet22w-ref", "comet22"):
    print(f"\n######## {metric}  ({'reference-length weighted' if 'w-ref' in metric else 'unweighted'})")
    rows = [r for ts in ("wmt24", "wmt25") if os.path.exists(f"{args.dir}/{ts}.{metric}.csv")
            for r in csv.DictReader(open(f"{args.dir}/{ts}.{metric}.csv"))]
    for col in ("sys_pearson", "doc_pearson"):
        tab = {}
        for r in rows:
            tab.setdefault(f"{r['testset']} {r['lp'][:5]}", {})[r["cond"]] = float(r[col])
        block(f"{metric} {col}", tab)
    rob = [r for f in sorted(glob.glob(f"{args.dir}/*.{metric}.robustness.csv")) for r in csv.DictReader(open(f))]
    rob.sort(key=lambda r: (r["testset"], r["lp"]))
    for col, title in (("det_acc", "omission detection (under): share of docs whose score drops"),
                       ("doc_pearson_pert", "doc Pearson after 10% omissions"),
                       ("sys_pearson_pert", "sys Pearson after 10% omissions")):
        tab = {}
        for r in rob:
            tab.setdefault(f"{r['testset']} {r['lp'][:5]}", {})[r["cond"]] = float(r[col])
        block(f"{metric} {title}", tab)
