"""Official WMT25 metric submissions and baselines vs our COMET conditions,
like for like: same systems, same documents (score_conditions.select), same
human scores, same statistics as correlate.py (system Pearson over systems,
document Pearson over all (system, document) pairs).

Official metrics are scored per WMT segment (paragraph); a document score is
the mean of its segment scores, a system score the mean over all segments of
the selected documents. Our conditions come from results/ctx2/<pair>.<metric>.json.
All official scores in mt-metrics-eval are oriented higher = better.

  python -I official_metrics.py [--human esa-merged|official] > results/official/wmt25.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_conditions import load, read_scores, select  # noqa: E402

ROOT = "data/mt-metrics-eval-v2"
PAIRS = [("cs-de_DE", "esa-merged"), ("cs-uk_UA", "esa-merged"), ("en-cs_CZ", "esa-merged"),
         ("en-ja_JP", "esa-merged"), ("en-ko_KR", "mqm"), ("en-ru_RU", "esa-merged"),
         ("en-uk_UA", "esa-merged"), ("ja-zh_CN", "mqm")]
OFFICIAL_GOLD = {"esa-merged": "esa-human1", "mqm": "mqm"}  # mt-metrics-eval meta_info for WMT25
PRIMARY = ["EnsembleSlick", "GEMBA-v2", "MetricX-25", "Polycand-2", "Q_Relative-MQM", "SEGALE-QE",
           "TASER-No-Ref", "UvA-MT", "comet-multi", "hw-tsc", "mr7_2_1", "rankedCOMET"]
BASELINE = ["BERTScore", "BLEU", "COMET22", "COMETKiwi22", "YiSi-1", "chrF", "sentinel-cand", "spBLEU"]
OURS = [("comet22w-ref", "gold"), ("comet22w-ref", "unsplit"), ("comet22w-ref", "combined@nl"),
        ("comet22w-ref", "doccomet2"), ("comet22", "gold"), ("comet22", "combined@nl"), ("comet22", "doccomet2")]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", choices=("esa-merged", "official"), default="esa-merged",
                    help="human scores: ours (esa-merged/mqm) or mt-metrics-eval's standard gold (esa-human1/mqm)")
    ap.add_argument("--ctx2", default="results/ctx2")
    ap.add_argument("--csv")
    a = ap.parse_args(argv)
    res = {}   # (name) -> {pair: (sys, doc)}
    info = {}
    for lp, human in PAIRS:
        data = load(ROOT, "wmt25", lp, human, None)
        systems, docs = select(data, 0.8)
        ours = {m: json.load(open(f"{a.ctx2}/wmt25.{lp}.{m}.json")) for m in ("comet22w-ref", "comet22")}
        if ours["comet22"]["systems"] != systems or ours["comet22"]["docs"] != [d[0] for d in docs]:
            raise SystemExit(f"{lp}: selection differs from our results")
        if a.human == "official" and OFFICIAL_GOLD[human] != human:
            hs = read_scores(os.path.join(ROOT, "wmt25", "human-scores", f"{lp}.{OFFICIAL_GOLD[human]}.seg.score"))
        else:
            hs = data["human"]
        hdoc = {s: [mean(hs[s][lo:hi]) for _, _, lo, hi in docs] for s in systems}
        hsys = {s: mean([x for _, _, lo, hi in docs for x in hs[s][lo:hi]]) for s in systems}
        info[lp] = (len(systems), len(docs), sum(hi - lo for _, _, lo, hi in docs), OFFICIAL_GOLD[human] if a.human == "official" else human)

        def stats(mdoc, msys):
            pairs = [(hdoc[s][d], mdoc[s][d]) for s in systems for d in range(len(docs))
                     if hdoc[s][d] is not None and mdoc[s][d] is not None]
            h, m = zip(*pairs)
            return (pearsonr([hsys[s] for s in systems], [msys[s] for s in systems])[0], pearsonr(h, m)[0])

        mdir = os.path.join(ROOT, "wmt25", "metric-scores", lp)
        for name in PRIMARY + BASELINE:
            f = os.path.join(mdir, f"{name}-refA.seg.score")
            if not os.path.exists(f):
                continue
            ms = read_scores(f)
            if any(s not in ms for s in systems):
                continue
            mdoc = {s: [mean(ms[s][lo:hi]) for _, _, lo, hi in docs] for s in systems}
            msys = {s: mean([x for _, _, lo, hi in docs for x in ms[s][lo:hi]]) for s in systems}
            if any(v is None for v in msys.values()):
                continue
            res.setdefault(name, {})[lp] = stats(mdoc, msys)
        for metric, cond in OURS:
            j = ours[metric]
            key = f"{metric}|{cond}"
            res.setdefault(f"ours {metric} {cond}", {})[lp] = stats(j["metric_doc"][key], j["metric_sys"][key])

    lps = [lp for lp, _ in PAIRS]
    short = [lp.split("_")[0] for lp in lps]
    print(f"WMT25, human scores: {'mt-metrics-eval standard gold (esa-human1 / mqm)' if a.human == 'official' else 'esa-merged / mqm (as in our tables)'}")
    for lp in lps:
        n, d, seg, h = info[lp]
        print(f"  {lp}: {n} systems, {d} docs, {seg} WMT segments, human={h}")
    rows = []
    for li, lab in ((0, "system Pearson"), (1, "document Pearson")):
        print(f"\n== {lab}")
        print(f"{'metric':32s}" + "".join(f"{s:>7s}" for s in short) + f"{'mean':>7s}{'rank':>6s}")
        order = sorted(res, key=lambda k: -np.mean([res[k][lp][li] for lp in lps]) if len(res[k]) == len(lps) else 9)
        full = [k for k in order if len(res[k]) == len(lps)]
        for r, k in enumerate(full, 1):
            v = [res[k][lp][li] for lp in lps]
            tag = "P" if k in PRIMARY else ("B" if k in BASELINE else "*")
            print(f"{tag} {k:30s}" + "".join(f"{x:7.3f}" for x in v) + f"{np.mean(v):7.3f}{r:6d}")
            rows.append(dict(level=lab, metric=k, **{lp: res[k][lp][li] for lp in lps}, mean=np.mean(v), rank=r))
        miss = [k for k in order if len(res[k]) != len(lps)]
        if miss:
            print("  (not all pairs: " + ", ".join(f"{k} {len(res[k])}/{len(lps)}" for k in miss) + ")")
    print("\nP = primary submission, B = baseline (mt-metrics-eval meta_info), * = ours")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
