"""Score triples files from prepare_comet.py with a COMET model (GPU side).

  python run_comet.py --inputs comet_inputs/wmt24.en-de.none.triples.jsonl.gz \
      --model Unbabel/wmt22-comet-da --batch-size 32 --out-dir comet_scores

For each input writes <out-dir>/<name>.<modelshort>.scores.npy (float32, in
triple-id order) and <name>.<modelshort>.done.json. Inputs already done are
skipped (resumable). Reference-free models (QE, e.g. Unbabel/wmt22-cometkiwi-da)
get only src and mt.

Triples with src_ctx / mt_ctx / ref_ctx lists (prepare_context.py, Doc-COMET
style) are scored with context: each side becomes "ctx1 </s> ctx2 </s> text"
(the tokenizer's separator, as in Vernikos et al. 2022, add_context.py) and
model.enable_context() restricts the pooling to the last part (the same code
as their doc-mt-metrics fork, included in unbabel-comet >= 2.1). Rows without
context are scored exactly as without it.

Note: COMET encoders (XLM-R) truncate each of src/mt/ref at 512 tokens, so
long segments (e.g. whole documents in the "unsplit" condition) are scored on
their first 512 tokens only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

QE_HINTS = ("kiwi", "qe")


def model_short(name):
    return name.rstrip("/").split("/")[-1]


def is_reference_free(model, name):
    """CometKiwi (UnifiedMetric with input_segments [mt, src]) and the older
    ReferencelessRegression models take no reference; XCOMET and COMET-22 do."""
    if "referenceless" in type(model).__name__.lower():
        return True
    segs = getattr(getattr(model, "hparams", None), "input_segments", None)
    if segs is not None:
        return "ref" not in list(segs)
    return any(h in name.lower() for h in QE_HINTS)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="*", default=[])
    ap.add_argument("--model", default=os.environ.get("MODEL", "Unbabel/wmt22-comet-da"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-ref", action="store_true", help="force reference-free input")
    ap.add_argument("--cache-dir", default=os.path.join(os.environ.get("HF_HOME", "hf-cache"), "comet"),
                    help="where COMET models are stored (default: $HF_HOME/comet)")
    ap.add_argument("--download-only", action="store_true")
    a = ap.parse_args(argv)

    from comet import download_model, load_from_checkpoint

    if a.download_only:
        print(download_model(a.model, saving_directory=a.cache_dir))
        return
    os.makedirs(a.out_dir, exist_ok=True)
    short = model_short(a.model)
    todo = []
    for path in a.inputs:
        name = os.path.basename(path).replace(".triples.jsonl.gz", "")
        done = os.path.join(a.out_dir, f"{name}.{short}.done.json")
        if os.path.exists(done):
            print(f"skip {name} (done)", file=sys.stderr)
        else:
            todo.append((path, name))
    if not todo:
        return

    model = load_from_checkpoint(download_model(a.model, saving_directory=a.cache_dir))
    no_ref = a.no_ref or is_reference_free(model, a.model)
    print(f"model {a.model} ({type(model).__name__}), reference-free={no_ref}", file=sys.stderr)

    for path, name in todo:
        t0 = time.time()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            triples = [json.loads(ln) for ln in f]
        if any("src_ctx" in t for t in triples):
            if not hasattr(model, "enable_context") or getattr(model.hparams, "pool", None) != "avg":
                raise SystemExit(f"{name}: context inputs need a RegressionMetric with avg pooling")
            model.enable_context()
            sep = f" {model.encoder.tokenizer.sep_token} "
            triples = [{k: sep.join(list(t.get(k + "_ctx", [])) + [t[k]]) for k in ("src", "mt", "ref")}
                       for t in triples]
            print(f"{name}: context enabled (separator {sep.strip()!r})", file=sys.stderr)
        if no_ref:
            triples = [{"src": t["src"], "mt": t["mt"]} for t in triples]
        # length-sorted batches are much faster; restore the order afterwards
        order = sorted(range(len(triples)), key=lambda i: sum(len(v) for v in triples[i].values()))
        out = model.predict([triples[i] for i in order], batch_size=a.batch_size, gpus=a.gpus,
                            num_workers=a.num_workers, progress_bar=False)
        scores = np.empty(len(triples), dtype=np.float32)
        scores[np.array(order, dtype=np.int64)] = np.asarray(out.scores, dtype=np.float32)
        np.save(os.path.join(a.out_dir, f"{name}.{short}.scores.npy"), scores)
        sec = time.time() - t0
        with open(os.path.join(a.out_dir, f"{name}.{short}.done.json"), "w") as f:
            json.dump({"input": os.path.basename(path), "model": a.model, "reference_free": no_ref,
                       "n": len(triples), "seconds": round(sec, 1),
                       "per_sec": round(len(triples) / max(sec, 1e-9), 1)}, f)
        print(f"{name}: {len(triples)} triples in {sec:.0f}s ({len(triples) / max(sec, 1e-9):.0f}/s)",
              file=sys.stderr)


if __name__ == "__main__":
    main()
