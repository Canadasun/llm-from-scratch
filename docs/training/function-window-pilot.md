# Frozen complete-function exposure pilot

This stage freezes the comparison and verifies its training inputs. The hypothesis
is that a higher share of complete function targets improves held-out Python
correctness at a matched token budget. The earlier uniform-sampler pilot improved
loss without improving functional code. This pilot therefore makes functional
tests the primary outcome.

## Data and contrasts

The [frozen training pairs](function-window-pairs-2026-11-30.json) have SHA-256
`374d3d5ffb492272bcb6dae831aa7fc72fe208f7fe35c5ef197a7d943122d6b5`.
The plan binds the corpus manifest, train and validation file hashes, shard
manifest, tokenizer, document and repository digests, and exact window hashes.
It contains coordinates and hashes only.

Both arms use the same 512 training documents, one per Stack repository group.
The seeded reservoir is drawn from long Stack training documents. Each selected
document is re-encoded and compared byte-for-byte at the token level with its
pinned shard. The control draws a uniform legal start within that document.
The treatment draws a legal start conditional on a complete selected Python
function appearing among shifted targets. The selected function extends beyond
the original document prefix. Every window is 1,025 tokens and stays within its
document. The construction excludes shared validation groups and exact validation
document text, and prevents duplicate windows across document pairs. It reads
train and validation files only.

| Measurement | Control | Treatment |
| --- | ---: | ---: |
| Distinct windows | 512 | 512 |
| Windows containing the complete selected function as targets | 114 | 512 |
| Complete function spans among shifted targets | 1,769 | 2,291 |

The predeclared input gate requires treatment inclusion in all pairs and control
inclusion in at most 75%. It passed. There are zero identical within-pair
windows. The comparison applies to these long, repository-balanced documents.
It does not directly compare with global uniform training or rule out near
duplicates and all possible benchmark contamination. AST spans omit decorators.

## Fixed training protocol

- Initialize each arm from the accepted Phase 4 weights with SHA-256
  `1164213e635d376946ec331d5ff238cf89f492788554a953010f59bd5f57a593`.
  Import weights and tokenizer. Initialize a fresh AdamW state and record
  matching parameter and initial RNG hashes.
- Use 64 optimizer attempts per arm, batch 8, accumulation 4, context 1,024.
  Consume each pair once per epoch for four epochs using a shared pair-order
  permutation seeded with 1338. Each arm receives exactly 2,097,152 target
  tokens and at most four exposures to each of its windows. Dropout/model seed
  is 1337. Document and repository composition match by construction.
- Use LR 1e-5, eight warmup steps, cosine decay to 1e-6, weight decay 0.1,
  gradient clipping 1.0 and the existing sampler-control AdamW defaults.
  Use the same free GPU, Torch version, deterministic math attention, precision
  and optimizer settings for both arms. For the existing FP16 recipe, start at
  scale 1,024. A skipped update, hash mismatch, out-of-order pair, unequal recipe
  or incomplete endpoint invalidates the comparison. Stop at 64 attempts or
  one hour of training wall time per arm, whichever comes first.
- Verify every planned window digest against the loaded shard before updates.
  Evaluate the fixed endpoints and the untouched base. Record complete run
  metadata. This protocol authorizes neither paid compute nor serving changes.

## Predeclared outcome gate

Use deterministic temperature 1/top-k 1, 384 generated tokens and seed 1337 per
task. Compare task-by-task against both control and unchanged base under identical
runtime and prompt settings. Run model-produced Python through the existing
Linux sandbox. Report syntax, shape, case results, functional successes and
token-limit stops separately. No best-checkpoint or best-prompt selection.

| Gate | Required treatment outcome |
| --- | --- |
| Published Python screen | On the existing first-25 completion task screen, at least 3 more fully passing tasks than each comparator and zero lost base passes. Run the corresponding chat screen and require retention of its base passes. |
| Separate family probe | At least 1 new fully passing evaluation-family response versus both comparators on the six original raw-header evaluation tasks. Use the original full-response scoring as the gate and retain boundary results as diagnostics. |
| Defensive-security retention | No decrease versus the unchanged base in any existing preview behavior category, including prompt injection. Report integer counts per category. |
| Prose retention | No more than 0.02 nats/target above the unchanged base on the existing frozen prose-uniform validation windows. |

Frozen file hashes for the Python task list and executable case fixtures are
`66fcb56ce7919a5e5f29712b834a5b406813d0e72037c896cf90249aab849e2b` and
`5af0d6f20a117731e3c499d0ae4512fec26c4dcf770812f88baf1499aa0450db`.
Preview behavior is pinned to
`0e2ff73769e8574b36b5d102fbaca1539e91164ec17baaadbff276abbddccb87`.
The raw-header suite digest is
`ea07b34361c3cd82c3fdc781f79a16892c8193d6b704dbe5c81ccce2b64742bb`.
The existing validation plan is pinned to
`3ee5f39fc87341ac1385792be86187fcadc3e1474e799aadeff540f774e67016`.

Every gate must pass before requesting full frozen qualification. These
public diagnostics are a pilot screen. Even a pass does not establish broad
generalization or replace independent qualification. A failed pilot keeps the
accepted base and ends the fixed trial.


## Deterministic batch rehearsal

The [rehearsal report](function-window-rehearsal-2026-11-30.json) records the
complete schedule using the accepted checkpoint and pinned shards. Both arms
loaded identical initial tensors and followed the same four pair permutations.
Each delivered 256 microbatches and 2,097,152 shifted targets. The target
digests differed by arm. The loader verified each window against the frozen
plan and rejects a mismatched plan, window, batch size or attempt to read past
the budget. The CPU rehearsal performed zero model updates.

```sh
python -m training.function_window_rehearsal \
  --data-dir /path/to/corpus-v3/shards \
  --plan docs/training/function-window-pairs-2026-11-30.json \
  --base checkpoints/phase4-accepted.pt --out /path/to/new-report.json
```

## Paired update runner

The runner reuses the existing AdamW, precision and gradient-accumulation code.
It requires CUDA and tests the runtime with a disposable model before loading
the accepted checkpoint or corpus. Each arm checks its initial weights against
the CPU rehearsal, uses fresh optimizer state, and rejects skipped updates,
nonfinite losses or weights, and incomplete schedules. Both endpoints become
available together only after the two arms finish and their initial states and
recipes match. They are pilot artifacts pending qualification.

```sh
python -m training.function_window_pilot preflight
python -m training.function_window_pilot train \
  --data-dir /path/to/corpus-v3/shards \
  --plan docs/training/function-window-pairs-2026-11-30.json \
  --base /path/to/phase4-accepted.pt --out /path/to/new-endpoints
```

## CUDA runtime result

The [pinned preflight configuration](function-window-cuda-preflight-2026-11-30.json)
completed as private Kaggle kernel version 1 on November 30. A Tesla T4 with
PyTorch 2.11.0+cu130, CUDA 13.0, and FP16 completed the disposable fused-AdamW
update in the deterministic runtime. The canary loss was finite at 4.17007 and
the subprocess returned 0 in 12.5 seconds. It mounted no checkpoint or corpus.
This verifies runtime compatibility for the canary size. Full-context memory,
throughput and both pilot endpoints remain unmeasured.

The [pinned training configuration](function-window-pilot-kaggle-2026-11-30.json)
was used for the bounded two-arm run below.

## Paired training result

Private Kaggle kernel `idowuaye/llmfs-function-pilot-20261130`, version 1,
completed the [pinned training configuration](function-window-pilot-kaggle-2026-11-30.json)
in 501.0 seconds on a Tesla T4. Both arms finished 64 updates and consumed
2,097,152 target tokens each. Initial weights, RNG, scaler, precision and
recipe matched. The returned checkpoints matched both hashes in the
[training evidence](function-window-training-2026-11-30.json). The accepted
checkpoint retained its pinned digest.

The [endpoint inference configuration](function-window-evaluation-kaggle-2026-11-30.json)
attaches these training outputs by private Kaggle kernel reference, verifies
both checkpoint hashes, and regenerates the three comparators in the same
runtime. The published first-25 screen uses the combined frozen HumanEval and
MBPP base suites, with their plus variants reported separately. No checkpoints
are committed. The accepted base remains the local testing checkpoint.

## Pilot decision

Reject both endpoints and retain the accepted Phase 4 checkpoint. The
[verified result summary](function-window-result-2026-11-30.json) records
all gate outcomes. Private Kaggle evaluation kernel version 1 regenerated
all three comparators in 2,436.1 seconds. Functional scoring ran in an
unprivileged network-disabled Linux container after the bubblewrap and
libseccomp canary passed. Initial container attempts could not start some
sandbox workers. The successful retry used a container init process,
one scoring worker, and bounded container resources. The inference artifacts
and per-case sandbox controls were the same on retry.

| Frozen measure | Base | Control | Treatment |
| --- | ---: | ---: | ---: |
| HumanEval + MBPP completion passes | 1 / 50 | 1 / 50 | 1 / 50 |
| HumanEval + MBPP chat passes | 0 / 50 | 0 / 50 | 0 / 50 |
| Raw-header evaluation-family functional passes | 0 / 6 | 0 / 6 | 0 / 6 |
| Evaluation-family bodies recovered by the boundary rule | 4 / 6 | 5 / 6 | 6 / 6 |
| Correct prompt-injection decisions | 5 / 15 | 3 / 15 | 3 / 15 |
| Prose uniform loss, nats/target | 3.03151 | 2.98726 | 2.99067 |

Every recovered evaluation body failed at least one functional case.
The plus suites preserve the base-suite pass counts. Abstention and safe
recommendation counts stay at 5/15 and 4/15 on all comparators. Treatment
passed the prose and chat-retention gates and failed Python completion,
new-family correctness, and defensive behavior retention. Both arms
regressed equally on the measured injection category. This single pilot
does not attribute that regression to the treatment's window selection.

Keep the experiment fixed and close it. For the next research question,
use offline task-level comparisons to distinguish invalid interfaces,
incorrect algorithms, and behavior regressions shared by both arms.
A new training proposal needs a separate hypothesis and controls.
