# Track B queue · fixed-sampler base pretraining

**Status** — Queued December 1, 2026. The preparation checks are next.
No pretraining job has been submitted.

## Decision and evidence

Re-pretrain a new base from random initialization using
`uniform_windows_v1`. Keep the accepted Phase 4 checkpoint pinned at
`1164213e635d376946ec331d5ff238cf89f492788554a953010f59bd5f57a593`
for comparison and local testing. The first comparison keeps the existing
70M architecture, tokenizer, and 1,024-token context to isolate the
pretraining change from scaling changes.

The original document-prefix sampler made 57.96% of training tokens and
65.25% of validation tokens unreachable under that sampling policy. The
validation source mix also differed from training. The earlier loss plateau
therefore gives limited evidence about corrected-sampler training.
The 200-update experiment on existing weights tested the fix at small
scale and improved code-body validation loss without functional gains.
Neither result establishes the effect of fixed-sampler pretraining from random
initialization. The bug is a confirmed defect, and the share of capability
failure attributable to it remains unmeasured.
[Base audit](base-diagnosis-2026-11-14.md) ·
[Small sampler experiment](sampler-control-results-2026-11-14.md)

Feature-branch work after the November 17 measurement includes the raw-header
diagnostic, isolated boundary scoring, paired function-window pilot, interface
and replay pilot, and breadth pilot. The latest breadth pilot retained
1/50 completion passes and regressed the same defensive item in both arms.
Close the queue of small warm-start and format pilots. Continue to use the
frozen evaluations for verification. Keep the branch evidence available for
review. [Breadth decision](breadth-pilot.md#isolated-scoring-and-decision)

## Execution queue

| Order | Deliverable | Required result |
| --- | --- | --- |
| B0 | Freeze the fresh-start recipe, clean corpus/shard/tokenizer hashes, code commit, run seed, exact token budget, and training/eval separation. | Establish that all legal windows are reachable, full-file and repository exclusions are enforced where defined, and train/validation provenance is verified. Preserve the private holdout outside training and recipe selection. |
| B1 | Run required software checks and a small private free-GPU rehearsal from random weights. | Every required check passes. Exercise finite updates, checkpoint digests and monotonic token accounting. A segmented run reproduces the uninterrupted run at the measured boundary, including model, optimizer, scaler and RNG state. Validate on the target GPU or record a verified equivalence protocol for migration. |
| B2 | Measure sustained throughput, checkpoint overhead and GPU quota. Freeze the session and stopping plan before full pretraining. | Confirm that the planned run fits available free quota, with a hard total token budget and per-session bounds. Reserve quota for evaluation. Pause at verified checkpoints if availability changes. Paid compute needs separate authorization. |
| B3 | Pretrain from scratch with uniform windows and source-stratified validation. | Each session resumes exactly from its own pinned state. Report processed targets, checkpoint hashes, validation losses for Python bodies and prose separately, and any skipped or failed updates. Evaluate the fixed endpoint. |
| B4 | Compare the new base with Phase 4 using frozen public and private holdout suites. | Require a functional Python improvement on the frozen public benchmark and improvement on the private holdout under acceptance criteria specified in B0. Require retention across existing defensive categories and prose. Bind results to exact artifacts and use the isolated evaluator. Keep Phase 4 if any gate fails. |
| B5 | Repeat bounded instruction tuning only after the new base passes. Qualify the exact proposed serving artifact. | Require every existing model and release gate, with no failed, skipped or unverified mandatory checks. Serving decisions follow the separate release workflow. |

The planning target is approximately **2.5 billion processed target tokens**.
The suggested **30 GPU-hours** requires about **23,150 target tokens per
second** before checkpoint overhead. Treat the hours and session count as
estimates until B2 measures them. Processed tokens can include repeated
exposure. An estimate is neither quota confirmation nor authorization to
extend a run.

**100% requirement** — All mandatory software, data, runtime, and acceptance
gates must pass. Record each gate as passed, failed, or unverified. A failed,
skipped, or unverified mandatory check blocks progression. Report benchmark
scores as measured, including denominators and regressions. Gate completion
is distinct from perfect accuracy on every benchmark task.

## Other tracks

Track A follows successful Track B qualification and an explicit owner
go-live decision. It covers release qualification, artifact visibility,
owner credentials, deployment verification, rollback, and the seven-day
cost check. This queue authorizes no hosting, image visibility, or credential
changes. Follow the existing zero-cost hosting constraints and release
process. Track C remains deferred for a separate model-size, context, and
paid-compute decision. The dependency updates remain separate from this
training queue. [Release gates](../RELEASE_GATES.md)

## Frozen B0 recipe and acceptance rules

The [recipe](track-b-recipe.json) pins random initialization, the existing
architecture, the corrected sampler, shard/provenance/tokenizer hashes and the
upper bound of 19,073 optimizer updates. The bound corresponds to
2,499,936,256 targets at 131,072 per update. The recipe is subject to the
resource gate in B2. Full training starts only after that gate passes.
The sealed private holdout is identified by manifest digest only.

At the fixed endpoint, compare the new base and accepted Phase 4 in the same
runtime, using the full original frozen HumanEval and MBPP suites and the
sealed private Python holdout. Require at least one additional fully passing
task on the combined public original suites and at least one additional
fully passing private Python task, with no lost Phase 4 passes in either.
Report plus-suite results independently without double-counting prompts.
Require no lost correctness counts in any frozen public or private defensive
category and no more than +0.02 nats per target on frozen prose-uniform
windows. Report source-stratified Python and prose loss, but use executable
correctness and defensive retention as promotion gates. Existing instruction
and release gates still apply to downstream candidates.
