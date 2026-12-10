"""SEGALE-style robustness: compare an unperturbed and a perturbed run.

  PYTHONPATH=mt-metrics-eval python -I robustness.py results/wmt24.en-de.json \
      results/wmt24.en-de.under.json [--csv out.csv]

Per metric|cond:
  det_acc    share of (system, doc) where the perturbed score is worse than the
             original (ties count 0.5; TER sign-flipped so higher = better)
  drop       mean score drop (original - perturbed, sign-flipped for TER)
  and the correlation statistics of correlate.py, unperturbed vs perturbed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from correlate import LOWER_IS_BETTER, evaluate_file  # noqa: E402

CORR = ["sys_pearson", "sys_kendall", "doc_pearson", "doc_acc_eq"]


def compare(base_path, pert_path):
    base, pert = json.load(open(base_path)), json.load(open(pert_path))
    for k in ("testset", "lp", "human", "systems", "docs"):
        if base[k] != pert[k]:
            raise SystemExit(f"{base_path} and {pert_path} differ in {k}")
    brows, _ = evaluate_file(base_path)
    prows, _ = evaluate_file(pert_path)
    bidx = {(r["metric"], r["cond"]): r for r in brows}
    pidx = {(r["metric"], r["cond"]): r for r in prows}
    rows = []
    for key in pert["metric_doc"]:
        if key not in base["metric_doc"]:
            continue
        metric, cond = key.split("|")
        sign = -1.0 if metric in LOWER_IS_BETTER else 1.0
        o = np.array([sign * x for s in base["systems"] for x in base["metric_doc"][key][s]])
        p = np.array([sign * x for s in pert["systems"] for x in pert["metric_doc"][key][s]])
        det = float(np.mean(np.where(p < o, 1.0, np.where(p == o, 0.5, 0.0))))
        row = {"testset": base["testset"], "lp": base["lp"], "perturb": pert.get("perturb"),
               "rate": pert.get("rate"), "metric": metric, "cond": cond,
               "det_acc": det, "drop": float(np.mean(o - p))}
        for c in CORR:
            row[f"{c}_none"] = bidx[(metric, cond)][c]
            row[f"{c}_pert"] = pidx[(metric, cond)][c]
        rows.append(row)
    return rows, pert


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("perturbed", nargs="+")
    ap.add_argument("--csv")
    a = ap.parse_args(argv)
    allrows = []
    for pf in a.perturbed:
        rows, pert = compare(a.base, pf)
        allrows += rows
        print(f"\n== {pert['testset']} {pert['lp']} perturb={pert.get('perturb')} rate={pert.get('rate')} "
              f"dropped={pert.get('n_dropped')} sentences; {len(pert['systems'])} systems, {len(pert['docs'])} docs")
        print(f"   {'metric':7s} {'cond':12s} {'det_acc':>7s} {'drop':>7s} "
              + " ".join(f"{c + ' none/pert':>22s}" for c in CORR))
        for r in rows:
            print(f"   {r['metric']:7s} {r['cond']:12s} {r['det_acc']:7.3f} {r['drop']:7.2f} "
                  + " ".join(f"{r[c + '_none']:>10.3f} / {r[c + '_pert']:<9.3f}" for c in CORR))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(allrows[0]))
            w.writeheader()
            w.writerows(allrows)
        print(f"\nwrote {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
