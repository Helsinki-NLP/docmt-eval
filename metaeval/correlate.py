"""Meta-evaluate condition scores from score_conditions.py against human scores.

Needs mt-metrics-eval's stats module on PYTHONPATH (no data download needed).

  PYTHONPATH=path/to/mt-metrics-eval python -I correlate.py results/*.json --csv out.csv

Statistics (metric scores sign-flipped for TER, so higher = better everywhere):
  sys_pearson, sys_kendall, sys_acc   system level (acc = pairwise accuracy)
  doc_pearson, doc_kendall            document level, all (system, doc) pairs
                                      pooled ("no grouping", as in SEGALE)
  doc_acc_eq                          document level, pairwise accuracy with
                                      tie calibration, grouped by document
                                      (WMT23-25 segment-level statistic)
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys

import numpy as np
import scipy.stats
from mt_metrics_eval import stats

LOWER_IS_BETTER = {"ter"}


def pairwise_acc(gold, pred):
    agree = n = 0
    for i, j in itertools.combinations(range(len(gold)), 2):
        g = np.sign(gold[i] - gold[j])
        p = np.sign(pred[i] - pred[j])
        n += 1
        agree += int(g == p)
    return agree / n if n else float("nan")


def evaluate_file(path, acc_eq_sample=1.0):
    d = json.load(open(path))
    systems = d["systems"]
    rows = []
    for key in d["metric_sys"]:
        metric, cond = key.split("|")
        sign = -1.0 if metric in LOWER_IS_BETTER else 1.0
        hs = [d["human_sys"][s] for s in systems]
        ms = [sign * d["metric_sys"][key][s] for s in systems]
        gold_doc = [x for s in systems for x in d["human_doc"][s]]
        met_doc = [sign * x for s in systems for x in d["metric_doc"][key][s]]
        corr = stats.Correlation(len(systems), gold_doc, met_doc)
        acc_eq = corr.KendallWithTiesOpt(average_by="item", variant="acc23",
                                         sample_rate=acc_eq_sample)[0]
        rows.append({
            "testset": d["testset"], "lp": d["lp"], "human": d["human"],
            "metric": metric, "cond": cond,
            "n_sys": len(systems), "n_docs": len(d["docs"]),
            "sys_pearson": scipy.stats.pearsonr(hs, ms)[0],
            "sys_kendall": scipy.stats.kendalltau(hs, ms)[0],
            "sys_acc": pairwise_acc(hs, ms),
            "doc_pearson": scipy.stats.pearsonr(gold_doc, met_doc)[0],
            "doc_kendall": scipy.stats.kendalltau(gold_doc, met_doc)[0],
            "doc_acc_eq": acc_eq,
        })
    return rows, d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--csv")
    ap.add_argument("--acc-eq-sample", type=float, default=1.0)
    a = ap.parse_args(argv)
    allrows = []
    for f in a.files:
        rows, d = evaluate_file(f, a.acc_eq_sample)
        allrows += rows
        print(f"\n== {d['testset']} {d['lp']} ({d['human']}): {len(d['systems'])} systems, "
              f"{len(d['docs'])} docs")
        for cond, st in d["align_stats"].items():
            print(f"   {cond:12s} segments={st['segments']:6d} 1-1={st['one_to_one'] / max(st['segments'], 1):.2f} "
                  f"null={st['null']:5d} time={st['sec']:.0f}s")
        cols = ["sys_pearson", "sys_kendall", "sys_acc", "doc_pearson", "doc_kendall", "doc_acc_eq"]
        print(f"   {'metric':7s} {'cond':12s} " + " ".join(f"{c:>11s}" for c in cols))
        for r in rows:
            print(f"   {r['metric']:7s} {r['cond']:12s} " + " ".join(f"{r[c]:11.3f}" for c in cols))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(allrows[0]))
            w.writeheader()
            w.writerows(allrows)
        print(f"\nwrote {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
