# COMET scoring on CSC Roihu

The pipeline has three stages:

1. **Mac (CPU):** `prepare_comet.py` builds the (src, mt, ref) triples. This is already done: the output is in `comet_inputs/`.
2. **Roihu (GPU):** `run_comet.py` scores them as a SLURM array job, one task per triples file.
3. **Mac:** `comet_postprocess.sh` turns the scores into the results JSONs, then runs `correlate.py` and `robustness.py` on them.

Roihu GPU nodes are NVIDIA GH200 with an **aarch64** Grace CPU. Build the Python environment on the GPU side (the `setup.sbatch` job below does this), not on the x86 login node.

## What you must fill in

- `roihu/config.sh` (copy it from `roihu/config.sh.example` first: `cp roihu/config.sh.example roihu/config.sh`; it is git-ignored):
  - `PROJECT=project_XXXXXXX`: your CSC project (MyCSC > Projects).
  - `PYTORCH_MODULE`: `python-pytorch/2.13` (worked in December 2026; check with `module spider pytorch` on the GPU login node).
- `<user>`: your CSC username, in the rsync and ssh commands below. The GPU login host is `roihu-gpu.csc.fi` (check the CSC docs).
- `--account=project_XXXXXXX` on every `sbatch` call. Alternatively, `export SBATCH_ACCOUNT=project_XXXXXXX`.

## 1. Sync to Roihu (from the Mac)

Sync only the scripts, the triples and the Roihu files, about 170 MB. Do not sync `data/`, `results/` or `hf-cache/`.

```bash
cd docmt-eval/metaeval                # your local clone
REMOTE=<user>@roihu-gpu.csc.fi:/scratch/project_XXXXXXX/<user>/docmt-eval/metaeval
ssh <user>@roihu-gpu.csc.fi mkdir -p /scratch/project_XXXXXXX/<user>/docmt-eval/metaeval
rsync -av *.py comet_inputs roihu "$REMOTE/"
```

## 2. One-time setup (on Roihu)

```bash
cd /scratch/project_XXXXXXX/$USER/docmt-eval/metaeval
mkdir -p roihu/logs comet_scores
sbatch --account=project_XXXXXXX roihu/setup.sbatch       # gputest, 15 min
cat roihu/logs/comet-setup_*.out                          # expect "cuda True ... GH200" and "setup OK"
```

What `setup.sbatch` does:
- Creates `/projappl/<project>/docmt-comet-venv` with `--system-site-packages` on top of the PyTorch module.
- Installs `unbabel-comet` with the module's torch version pinned in a constraints file, so pip cannot replace the CUDA build.
- Downloads `Unbabel/wmt22-comet-da` (2.2 GB) into `$HF_HOME/comet`, under `/scratch`.

`pip check` in the setup log reports conflicts with unrelated packages that the PyTorch module ships (diffusers, wandb, terratorch, torchgeo, librosa, packages that need numpy>=2 or newer protobuf, and so on). These warnings are expected and harmless for COMET. The venv deliberately pins `transformers<5`, `huggingface_hub<1.0` and `kernels<=0.9` so that COMET 2.2 works.

If the compute node has no internet access, the download step fails. In that case, run it on the login node:

```bash
module load python-pytorch/2.13; source /projappl/project_XXXXXXX/docmt-comet-venv/bin/activate
export HF_HOME=/scratch/project_XXXXXXX/$USER/hf-cache
python run_comet.py --download-only --out-dir comet_scores
```

## 3. Score (on Roihu)

```bash
cd /scratch/project_XXXXXXX/$USER/docmt-eval/metaeval
sbatch --account=project_XXXXXXX --array=1-$(wc -l < roihu/inputs.txt) roihu/comet.sbatch
squeue --me
```

- Each array task scores one file of `roihu/inputs.txt` (25 files) and writes `comet_scores/<name>.wmt22-comet-da.scores.npy` plus `.done.json`, which records throughput.
- Logs go to `roihu/logs/comet_<jobid>_<task>.out`.
- Reruns skip files that are already done. To re-run failed tasks only, use e.g. `--array=3,7`.
- Estimated time: 25 files, 0.64 M unique triples, 104 M XLM-R tokens in total. The largest file is 42 k triples / 7.3 M tokens. At about 300 segments/s, or 40 k tokens/s, each task should take about 2–5 min plus model loading. Time limit: 1 h per task. Check `per_sec` in the first `.done.json` and adjust if needed.
- Optional: `BATCH=64` raises throughput if GPU memory allows (GH200 has 96 GB).

### Optional second model: CometKiwi (reference-free, gated)

1. Accept the license at https://huggingface.co/Unbabel/wmt22-cometkiwi-da with your Hugging Face account.
2. On Roihu, with the venv active, run `huggingface-cli login` and give it a read token. The token goes to `$HF_HOME`.
3. Then:
   ```bash
   MODEL=Unbabel/wmt22-cometkiwi-da python run_comet.py --download-only --model Unbabel/wmt22-cometkiwi-da --out-dir comet_scores   # login node
   MODEL=Unbabel/wmt22-cometkiwi-da sbatch --account=project_XXXXXXX --array=1-25 roihu/comet.sbatch
   ```
   `run_comet.py` detects the reference-free model and feeds only src and mt.

## 4. Back on the Mac

```bash
cd docmt-eval/metaeval                # your local clone
rsync -av "$REMOTE/comet_scores/" comet_scores/
./comet_postprocess.sh                                        # COMET-22
./comet_postprocess.sh wmt22-cometkiwi-da cometkiwi           # if CometKiwi was run
```

`comet_postprocess.sh` writes:
- `results/<testset>.<lp>[.<perturb>].comet22.json`, in the same format as `score_conditions.py`.
- `results/wmt24.comet22.correlate.txt` and `results/wmt25.comet22.correlate.txt`, plus `.csv`.
- `results/wmt2?.comet22.robustness.txt` (unperturbed vs. under/over).

## Notes

- **Aggregation:** a document's score is the (optionally length-weighted, `comet_postprocess.sh <model> <metric> ref`) mean of its segment scores; a system's score is the mean over all segments of the kept documents. Scores are reported ×100.
- **Truncation:** COMET truncates src, mt and ref at 512 tokens each. See `comet_inputs/token_stats.txt`.
  - "unsplit" (whole documents) exceeds the limit for 3–15% of documents per pair in WMT24 (en-de 3%, ja-zh 8%, en-es 15%) and 8–35% in WMT25 (en-cs 35%, en-ru and en-uk 27%, en-ja 24%, cs-de 18%, cs-uk 8%, en-ko 2%). Those are scored on their first 512 tokens only.
  - gold paragraphs exceed it rarely: cs-de 48/4620, en-cs 41/4028.
  - Aligned segments exceed it almost never.
- **Segmentation with source:** when the source is included, docmt-eval merges segments so that each one has the same extent in source, hypothesis and reference. Aligned COMET segments are therefore slightly coarser than the BLEU/chrF ones (e.g. wmt24 en-de: 61.6 k vs 63.1 k segments over all conditions).
- **Empty source:** some aligned segments have an empty source, where a reference sentence got no source sentence. This affects up to about 6% for wmt24 ja-zh and 3–5% for en-ko, and is rare elsewhere. Counts are in `comet_inputs/prepare.log`.
- **"over" perturbation:** this drops reference sentences but keeps the full source, so with source-based COMET the extra hypothesis content is still supported by the source. This test is meaningful for the reference side only. Treat COMET "over" numbers with care.

## Segment-length experiment (chunked segments)

`prepare_chunks.py` (run locally by `prepare_chunks_all.sh`) merges the combined@nl segments into chunks of at most T XLM-R tokens and writes **only the new triples** to `comet_inputs_chunks/` (22 files, 372 k triples, 116 M tokens, 93 MB). Triples already in `comet_inputs/` are not scored again.

Up (from the Mac):

```bash
cd docmt-eval/metaeval                # your local clone
REMOTE=<user>@roihu-gpu.csc.fi:/scratch/project_XXXXXXX/<user>/docmt-eval/metaeval
rsync -av *.py comet_inputs_chunks roihu "$REMOTE/"
```

On Roihu:

```bash
cd /scratch/project_XXXXXXX/$USER/docmt-eval/metaeval
sbatch --account=project_XXXXXXX --array=1-$(wc -l < roihu/inputs_chunks.txt) \
       --export=ALL,INPUTS=roihu/inputs_chunks.txt,OUTDIR=comet_scores_chunks roihu/comet.sbatch
squeue --me
```

Estimate: about 1-1.5 GPU hours in total, at most 5-10 min per task. The segments are longer than in the first run, so throughput per token is a bit lower.

Down and postprocess (on the Mac):

```bash
rsync -av "$REMOTE/comet_scores_chunks/" comet_scores_chunks/
./chunks_postprocess.sh
```

The results go to `results/chunks/`: `wmt2?.{comet22,comet22w-ref}.correlate.txt` and `.robustness.txt`. They need the first run's scores in `comet_scores/` as well, which are already on the Mac.

## Context experiment (SLIDE windows and Doc-COMET)

`prepare_context_all.sh` writes the new triples to `comet_inputs_ctx/`: 22 files, 1.12 M triples, 257 M tokens, 129 MB. `run_comet.py` scores the Doc-COMET triples (those with context fields) with `model.enable_context()`; no extra packages are needed.

Up (from your local clone):

```bash
cd docmt-eval/metaeval
REMOTE=<user>@roihu-gpu.csc.fi:/scratch/project_XXXXXXX/<user>/docmt-eval/metaeval
rsync -av *.py comet_inputs_ctx "$REMOTE/"
rsync -av --exclude config.sh roihu/ "$REMOTE/roihu/"
```

On Roihu:

```bash
cd /scratch/project_XXXXXXX/$USER/docmt-eval/metaeval
sbatch --account=project_XXXXXXX --array=1-$(wc -l < roihu/inputs_ctx.txt) \
       --export=ALL,INPUTS=roihu/inputs_ctx.txt,OUTDIR=comet_scores_ctx roihu/comet.sbatch
```

Estimate: about 1.5-2 GPU hours in total, at most about 10 min per task.

Down and postprocess (local):

```bash
rsync -av "$REMOTE/comet_scores_ctx/" comet_scores_ctx/
./ctx_postprocess.sh
```

The tables need the scores of the first run (`comet_scores/`) and of the chunk run (`comet_scores_chunks/`) as well.

### Round 2: hypothesis context (doccomet2hyp, doccomet2mt0)

`prepare_context2_all.sh` writes `comet_inputs_ctx2/` (22 files, 713 k triples, 148 M tokens). Same steps as above, with `comet_inputs_ctx2`, `roihu/inputs_ctx2.txt` and `OUTDIR=comet_scores_ctx2`; afterwards `ROUND=2 ./ctx_postprocess.sh`. About 1 GPU hour in total.

## Omission oracle

`prepare_oracle_all.sh` writes `comet_inputs_oracle/` (11 files, 105 k triples). Upload `*.py`, `comet_inputs_oracle` and `roihu/`, then submit with `--array=1-11 --export=ALL,INPUTS=roihu/inputs_oracle.txt,OUTDIR=comet_scores_oracle`. After syncing `comet_scores_oracle/` back, run `./oracle_postprocess.sh`. About 10 GPU minutes in total.
