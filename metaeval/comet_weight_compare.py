"""Compare COMET aggregation variants (comet22, comet22w-ref, comet22w-mean):
doc- and system-level Pearson for gold / unsplit / best aligned, and omission
detection (under) for aligned conditions.   python -I comet_weight_compare.py"""
import glob, json, os
import numpy as np, scipy.stats

VARIANTS = ("comet22", "comet22w-ref", "comet22w-mean")
ALIGNED = ("length", "lexical", "combined", "combined@nl")


def doc_p(d, key):
    g = [x for s in d["systems"] for x in d["human_doc"][s]]
    m = [x for s in d["systems"] for x in d["metric_doc"][key][s]]
    return scipy.stats.pearsonr(g, m)[0]


def sys_p(d, key):
    return scipy.stats.pearsonr([d["human_sys"][s] for s in d["systems"]],
                                [d["metric_sys"][key][s] for s in d["systems"]])[0]


def det(o, p, key):
    a = np.array([x for s in o["systems"] for x in o["metric_doc"][key][s]])
    b = np.array([x for s in p["systems"] for x in p["metric_doc"][key][s]])
    return float(np.mean(np.where(b < a, 1.0, np.where(b == a, 0.5, 0.0))))


stems = sorted({f[: -len(".comet22.json")] for f in glob.glob("results/*.comet22.json")
                if ".under." not in f and ".over." not in f})
for level, fn in (("DOC", doc_p), ("SYS", sys_p)):
    print(f"\n== {level}-level Pearson: gold / unsplit / best aligned (cond)")
    print(f"   {'pair':16s} " + " | ".join(f"{v:^34s}" for v in VARIANTS))
    for st in stems:
        cells = []
        for v in VARIANTS:
            d = json.load(open(f"{st}.{v}.json"))
            vals = {c: fn(d, f"{v}|{c}") for c in ("gold", "unsplit") + ALIGNED}
            b = max(ALIGNED, key=vals.get)
            cells.append(f"{vals['gold']:.3f} {vals['unsplit']:.3f} {vals[b]:.3f} ({b:11s})")
        print(f"   {os.path.basename(st):16s} " + " | ".join(cells))

print("\n== omission detection (under): gold unsplit length lexical combined combined@nl")
for st in stems:
    if not os.path.exists(f"{st}.under.comet22.json"):
        continue
    cells = []
    for v in VARIANTS:
        o, p = json.load(open(f"{st}.{v}.json")), json.load(open(f"{st}.under.{v}.json"))
        cells.append(" ".join(f"{det(o, p, f'{v}|{c}'):.3f}" for c in ("gold", "unsplit") + ALIGNED))
    print(f"   {os.path.basename(st):16s} " + " | ".join(cells))
