# Track C1: 350M base model (preparation)

Track B (December 5) fixed the sampler but did not move pass counts on the 70M model, so the next lever is size.
C1 trains a 321M-parameter model on 30B tokens with a 2,048-token context on one rented H100. Nothing in this
document spends money: the benchmark and the full run each need explicit owner approval.

Machine-readable recipe: `docs/training/track-c-recipe.json`.

## Why paid compute

The 70M model ran at about 24,000 tokens per second on a Kaggle T4. C1 needs about 5.4e19 training FLOPs
(6 x 321M x 30B, plus attention at 2,048 context), which is more than 1,000 T4 hours. One H100 is estimated at
75-110 hours.

## Data: corpus-v4

corpus-v3 used 10 of the 144 Python files in `bigcode/the-stack-dedup` (pinned revision), capped at 2 GB. corpus-v4
uses all 144 files with the same licence allowlist, payload, generated-code, parse and secret filters, the same
prose and CPython sources, and the same repository-level split.

Changes needed for the larger build (`data/build_phase2.py`):

- Rows are filtered in bounded batches (`--batch-rows`), so memory no longer grows with the corpus.
- `--near-dup-scope file` resets the MinHash index per Stack file. A global index over about 6M files does not fit
  in 32 GB. The source is already near-deduplicated by BigCode, and in corpus-v3 the global index dropped 68 of
  526,892 rows. Exact-duplicate removal stays global.
- `--tokenizer` reuses the frozen corpus-v3 tokenizer (sha256 `bcefb776...`), so evaluation tooling and the
  fixed-window loss stay comparable. Sharding streams documents instead of loading the corpus into memory.

After the build, the same decontamination as Phase 3 runs at 25% 13-gram containment against the frozen public
references, and additionally against the private holdout locally. Whole repositories are dropped. Only counts and
hashes from the private scan are recorded.

Expected size: about 28 GB of text, about 9B unique tokens, so 30B tokens is about 3.3 passes.

## Model and schedule

Preset `gpu_350m`: 24 layers, 16 heads, width 1,024, context 2,048, vocabulary 16,384, tied embeddings, no dropout.
524,288 targets per update, 57,220 updates, peak learning rate 3e-4, 2,000 warmup updates, cosine to 10%,
AdamW (0.9, 0.95), weight decay 0.1, clip 1.0, bf16 autocast, `torch.compile`, strict updates, uniform windows.

## Running on a rented GPU

`training/cloud/c1_run.sh` runs on any Linux machine with an H100 and the repository checked out:

```bash
DATA_DIR=/workspace/corpus-v4/shards DATA_SHA=<shard manifest sha> OUT_DIR=/workspace/c1 \
  training/cloud/c1_run.sh benchmark   # 60 updates, then prints measured tokens/s and projected hours and cost
DATA_DIR=... DATA_SHA=... OUT_DIR=/workspace/c1 training/cloud/c1_run.sh train   # resumes if ckpt.pt exists
```

Checkpoints are written every 30 minutes and are resumable with optimizer and RNG state, so a preempted or
stopped machine loses at most 30 minutes. `NO_COMPILE=1` disables `torch.compile` if it fails on the image.

Shards reach the machine through a private Kaggle dataset (as with corpus-v3), so the upload from this Mac
happens before any GPU is rented.

## Steps

1. Build corpus-v4, decontaminate, record hashes in the recipe. (free)
2. Upload shards to a private Kaggle dataset. (free)
3. Owner approves the benchmark (about one hour of H100, about $5-15). Measured throughput replaces the estimate.
4. Owner confirms the acceptance gates in the recipe, then approves the full run.
5. Full run, about 4-5 days of wall-clock time, checkpoints copied back to this Mac.
6. Evaluate on this Mac exactly as in B4: public suites, private holdout, behaviour, fixed-window loss.

## Verified locally

- `gpu_350m` builds a 321,185,792-parameter model and trained two strict updates at 2,048 context on CPU from
  corpus-v3 shards, writing resumable and inference checkpoints (3.9 GB and 1.3 GB).
- The MPS backend on this Mac cannot hold the model at 2,048 context; evaluation will use CPU.
