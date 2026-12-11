"""Omission oracle summary: real "under" (re-aligned) vs oracle "under" (alignment
of the unperturbed hypothesis kept, dropped sentences removed in place).

Per document d and condition: delta_real = S_none - S_under, delta_oracle =
S_none - S_oracle (the effect of the omission alone), delta_realign =
delta_real - delta_oracle (what re-alignment adds). Positive = score drops.
  python -I oracle_summary.py [--ctx2 results/ctx2] [--dir results/oracle]
"""
import argparse, csv, glob, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ctx2", default="results/ctx2")
ap.add_argument("--dir", default="results/oracle")
a = ap.parse_args()
CONDS = ["combined@nl", "doccomet2", "doccomet2hyp"]
SHORT = {"combined@nl": "c@nl", "doccomet2": "doc2", "doccomet2hyp": "d2hyp"}


def det(o, p):
    return float(np.mean(np.where(p < o, 1.0, np.where(p == o, 0.5, 0.0))))


def corr(pair, metric):
    """doc/sys Pearson after the perturbation, as computed by robustness.py (correlate.py)"""
    out = {}
    for r in csv.DictReader(open(f"{a.dir}/{pair}.{metric}.robustness.csv")):
        out[(r["perturb"], r["cond"])] = (float(r["doc_pearson_pert"]), float(r["sys_pearson_pert"]))
    return out


for metric in ("comet22w-ref", "comet22"):
    print(f"\n######## {metric}")
    rows = {}
    for f in sorted(glob.glob(f"{a.dir}/*.oracle.{metric}.json")):
        pair = os.path.basename(f).replace(f".oracle.{metric}.json", "")
        js = {"none": json.load(open(f"{a.ctx2}/{pair}.{metric}.json")),
              "under": json.load(open(f"{a.ctx2}/{pair}.under.{metric}.json")),
              "oracle": json.load(open(f))}
        r = {}
        cc = corr(pair, metric)
        for c in CONDS:
            key = f"{metric}|{c}"
            v = {k: np.array([x for s in j["systems"] for x in j["metric_doc"][key][s]]) for k, j in js.items()}
            dr, do = v["none"] - v["under"], v["none"] - v["oracle"]
            r[c] = dict(det_real=det(v["none"], v["under"]), det_oracle=det(v["none"], v["oracle"]),
                        drop_oracle=do.mean(), sd_oracle=do.std(), drop_realign=(dr - do).mean(),
                        sd_realign=(dr - do).std(),
                        share_flip=float(np.mean((do > 0) & (dr <= 0))),
                        docp_real=cc[("under", c)][0], docp_oracle=cc[("oracle", c)][0],
                        sysp_real=cc[("under", c)][1], sysp_oracle=cc[("oracle", c)][1])
        rows[pair] = r

    def table(title, fields, fmt="{:6.3f}"):
        print(f"\n== {title}")
        print(f"{'pair':16s}" + "".join(f"{SHORT[c] + ' ' + lab:>14s}" for c in CONDS for lab, _ in fields))
        for ts in ("wmt24", "wmt25"):
            prs = [p for p in rows if p.startswith(ts)]
            for p in prs:
                print(f"{p:16s}" + "".join(f"{fmt.format(rows[p][c][k]):>14s}" for c in CONDS for _, k in fields))
            if prs:
                print(f"{'mean ' + ts:16s}" + "".join(
                    f"{fmt.format(np.mean([rows[p][c][k] for p in prs])):>14s}" for c in CONDS for _, k in fields))

    table("omission detection (share of docs whose score drops): real alignment / oracle",
          [("real", "det_real"), ("oracle", "det_oracle")])
    table("doc Pearson after omissions: real / oracle", [("real", "docp_real"), ("oracle", "docp_oracle")])
    table("sys Pearson after omissions: real / oracle", [("real", "sysp_real"), ("oracle", "sysp_oracle")])
    table("score drop per doc, omission alone (oracle): mean / sd",
          [("mean", "drop_oracle"), ("sd", "sd_oracle")], "{:6.2f}")
    table("score drop added by re-alignment (real - oracle): mean / sd",
          [("mean", "drop_realign"), ("sd", "sd_realign")], "{:6.2f}")
    table("share of docs where the oracle score drops but the real one does not",
          [("share", "share_flip")])
