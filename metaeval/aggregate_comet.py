"""Combine a prepare_comet.py index with run_comet.py scores into a results
JSON in the format of score_conditions.py (so correlate.py and robustness.py
work unchanged).

  python -I aggregate_comet.py --index comet_inputs/wmt24.en-de.none.index.json.gz \
      --scores comet_scores/wmt24.en-de.none.wmt22-comet-da.scores.npy \
      --metric comet22 --out results/wmt24.en-de.comet22.json

Doc score = mean of its segment scores; system score = mean over all segments
of the kept documents. With --weight ref|hyp|mean these are weighted means, the
weight being the character length of the reference, the hypothesis, or the
mean of both (at least 1, so empty-side segments still count). Scores x100.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--scores")
    ap.add_argument("--metric", default="comet22")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weight", choices=("none", "ref", "hyp", "mean"), default="none")
    ap.add_argument("--triples", help="default: derived from --index")
    ap.add_argument("--part-scores", nargs="+", help="for an index with \"parts\" "
                    "(prepare_context.py): score files of all parts in order; --scores is then ignored")
    ap.add_argument("--base-scores", help="for a chunk index (prepare_chunks.py, has n_base): "
                    "scores of its base triples file; --scores then holds the new triples")
    a = ap.parse_args(argv)

    with gzip.open(a.index, "rt", encoding="utf-8") as f:
        ix = json.load(f)
    if "parts" in ix:
        if not a.part_scores or len(a.part_scores) != len(ix["parts"]):
            raise SystemExit(f"this index has {len(ix['parts'])} parts: give --part-scores for each")
        arrs = [np.load(p).astype(float) * 100.0 for p in a.part_scores]
        for p, arr in zip(ix["parts"], arrs):
            if len(arr) != p["n"]:
                raise SystemExit(f"{p['triples']}: {p['n']} triples but {len(arr)} scores")
        sc = np.concatenate(arrs)
    else:
        sc = np.load(a.scores).astype(float) * 100.0
    if "n_base" in ix:  # ids < n_base: base file, the rest: the index's own file
        if not a.base_scores:
            raise SystemExit("this index extends a base file: give --base-scores")
        base = np.load(a.base_scores).astype(float) * 100.0
        if len(base) != ix["n_base"]:
            raise SystemExit(f"{a.base_scores}: {len(base)} scores but n_base={ix['n_base']}")
        sc = np.concatenate([base, sc])
    if len(sc) != ix["n_triples"]:
        raise SystemExit(f"{a.scores}: {len(sc)} scores but {ix['n_triples']} triples in index")
    if a.weight == "none":
        w = np.ones(len(sc))
    else:
        tpath = a.triples or a.index.replace(".index.json.gz", ".triples.jsonl.gz")
        if "parts" in ix:
            paths = [p["triples"] for p in ix["parts"]]
        else:
            paths = ([ix["base_triples"]] if "n_base" in ix else []) + [tpath]
        lens = []
        for path in paths:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                lens += [(len(t["ref"]), len(t["mt"])) for t in map(json.loads, f)]
        r, h = np.array(lens, dtype=float).T
        w = {"ref": r, "hyp": h, "mean": (r + h) / 2}[a.weight]
        w = np.maximum(w, 1.0)

    def wmean(ids):
        """ids: list of triple ids, or {"ids", "w", "len"} (score ids, extra weights,
        ids whose length gives the length weight)"""
        if isinstance(ids, dict):
            if not ids["ids"]:
                return 0.0
            ww = np.asarray(ids["w"]) * w[ids["len"]]
            return float(np.average(sc[ids["ids"]], weights=ww))
        return float(np.average(sc[ids], weights=w[ids])) if len(ids) else 0.0

    def flat(docs):
        if docs and isinstance(docs[0], dict):
            return {k: [x for d in docs for x in d[k]] for k in ("ids", "w", "len")}
        return [i for ids in docs for i in ids]

    out = {k: v for k, v in ix.items()
           if k not in ("segs", "n_triples", "n_segments", "empty_src", "chunk_stats")}
    out["comet_weight"] = a.weight
    out.update(metric_doc={}, metric_sys={}, align_stats={})
    for cond, per_sys in ix["segs"].items():
        key = f"{a.metric}|{cond}"
        out["metric_doc"][key] = {s: [wmean(ids) for ids in docs] for s, docs in per_sys.items()}
        out["metric_sys"][key] = {s: wmean(flat(docs)) for s, docs in per_sys.items()}
        n = sum(len(ids["ids"] if isinstance(ids, dict) else ids) for docs in per_sys.values() for ids in docs)
        out["align_stats"][cond] = {"segments": n, "one_to_one": n, "null": ix["empty_src"].get(cond, 0),
                                    "sec": 0.0}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
