"""BLEU / chrF / chrF++ on the segment-length (chunk) conditions of
prepare_chunks.py, so the segmentations are identical to the COMET run.
Doc and system scores from summed sufficient statistics, as in
score_conditions.py.  Writes results/chunks/<testset>.<lp>[.under].strings.json
  python -I string_chunks.py comet_inputs_chunks/*.index.json.gz
"""
import gzip, json, os, sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_conditions import make_metrics, score_from_stats, stats_of  # noqa: E402

NAMES = ("bleu", "chrf", "chrf++")


def load_triples(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [(t["mt"], t["ref"]) for t in map(json.loads, f)]


def one(ix_path):
    ix = json.load(gzip.open(ix_path, "rt", encoding="utf-8"))
    tr = load_triples(ix["base_triples"]) + load_triples(ix_path.replace(".index.json.gz", ".triples.jsonl.gz"))
    tgt = ix["lp"].split("-")[1][:2]
    metrics = make_metrics(tgt, NAMES)
    out = {k: v for k, v in ix.items() if k not in ("segs", "n_triples", "empty_src", "chunk_stats")}
    out.update(metric_doc={}, metric_sys={}, align_stats={})
    for cond, per_sys in ix["segs"].items():
        n = 0
        for m, metric in metrics.items():
            key = f"{m}|{cond}"
            out["metric_doc"][key], out["metric_sys"][key] = {}, {}
            for s, docs in per_sys.items():
                sts = [stats_of(metric, [tr[i][0] for i in ids], [tr[i][1] for i in ids]) for ids in docs]
                out["metric_doc"][key][s] = [score_from_stats(metric, st) for st in sts]
                out["metric_sys"][key][s] = score_from_stats(metric, np.sum(sts, axis=0))
                n += sum(len(ids) for ids in docs) if m == NAMES[0] else 0
        out["align_stats"][cond] = {"segments": n, "one_to_one": n, "null": 0, "sec": 0.0}
    name = os.path.basename(ix_path).replace(".index.json.gz", "").removesuffix(".none")
    path = f"results/chunks/{name}.strings.json"
    json.dump(out, open(path, "w"))
    return path


if __name__ == "__main__":
    with Pool(6) as pool:
        for p in pool.imap_unordered(one, sys.argv[1:]):
            print("wrote", p, flush=True)
