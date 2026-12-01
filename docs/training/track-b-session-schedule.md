# Track B checkpoint handoff and proposed free-GPU schedule

The bounded runner pins the recipe, relevant training source, efficient
attention backend, shard and tokenizer identities, runtime and target
counts. A resumed session requires a parent handoff directory and its
independently verified SHA-256. The runner checks the parent checkpoint,
training configuration, optimizer and RNG identities before calling the
trainer. It publishes the checkpoint and handoff together after validation.
A runtime mismatch requires a new exact-resume check before migration.

## Proposed allocation

At the measured uninterrupted end-to-end rate, the frozen budget takes
approximately 28.16 hours. This schedule uses two separate free quota
periods. The stop numbers below are absolute optimizer steps.

| Quota period | Session | Planned stop step | Session deadline |
| --- | --- | ---: | ---: |
| First verified period | 1 | 4,768 | 8 hours |
| First verified period | 2 | 9,536 | 8 hours |
| Second verified period | 3 | 14,304 | 8 hours |
| Second verified period | 4 | 19,073 | 8 hours |

Each nominal segment projects to 7.04 hours. Reserve an initial three GPU
hours in the final period for frozen evaluation. Three hours is a planning
allowance, subject to rechecking evaluator throughput and actual quota.
Private holdout inputs stay local. Before each launch, verify the current
provider quota, session time limit and deadline. Carry forward only the
verified terminal checkpoint. If a deadline ends a session early, calculate
the remaining steps from the verified handoff and recheck the remaining
allocation before scheduling a replacement segment.

The allocation check on December 1 still listed December 5 at 00:00 UTC
as the next refresh. The second period's capacity is currently unverified.
The schedule is a proposal, and the full-run resource gate remains closed.

## Cross-session smoke test

Two private free-GPU kernels exercised the full production-shape handoff.
The [first job](track-b-handoff-first-kaggle.json) completed exactly one
update from random initialization and published a resumable checkpoint.
The [second job](track-b-handoff-resume-kaggle.json) verified the first
job's independently downloaded metadata digest and checkpoint, then
completed update two. A fresh uninterrupted two-update reference ran
on the second worker for comparison.

The [verification report](track-b-cross-kernel-result.json) records all seven
exact state comparisons passing, including model, optimizer, scaler and
CPU, CUDA and batch RNG state. The two workers had the same T4/CUDA,
driver, Python and Torch fingerprints. The resumed endpoint accounted
for 262,144 targets. The remote smoke checkpoints are private disposable
artifacts. Only metadata and test reports were downloaded. This verifies
the handoff path across two jobs using identical runtimes. It does not
validate migration across hardware or runtime changes. All 51 targeted
software checks passed.

## First segment launch configuration

The [pinned first segment](track-b-segment-one-kaggle.json) uses the same
source archive as the successful cross-session smoke test. It starts at
random initialization and mounts only the pinned code and training shards.
The trainer deadline is 28,800 seconds. The subprocess and provider limits
are 29,100 and 29,700 seconds respectively to leave time to verify and make
the final handoff available. The Kaggle CLI accepts a requested limit subject
to the provider's global ceiling. Confirm the provider can grant the requested
session length before relying on it.

The December 1 23:43 UTC quota check showed 27.95 free hours remaining and
the same December 5 00:00 UTC refresh. The account had not entered the next
period. The launch configuration passed a local dry run with no remote
submission. Recheck quota, evaluation reserve and session limits before
submitting the first production segment.
