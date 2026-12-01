# Frozen Python curriculum breadth pilot

The previous interface and replay pilot retained defensive decisions but
improved neither functional Python nor interface transfer. This comparison
tests whether greater problem-family coverage helps at the same total
supervised token budget.

## Training inputs

The [verified training families](breadth-training-families.json) add 12
project-authored MIT Python problems. They span numeric conversion, packing,
interval intersection, collection transformations, graph traversal, and
grid algorithms. All 49 reference cases passed in the network-disabled
Linux sandbox. Each plausible incorrect implementation failed at least
one test. Expected exceptions and argument preservation were included
where applicable.

The builder checks names, family identifiers, and normalized Python bodies
against the earlier authored curriculum and ten frozen diagnostic families.
A manual review against the first-25 HumanEval and MBPP screens removed
three closely related drafts before freezing. Across the 24 scheduled rows,
no normalized 13-token sequence matched the 542 reference records in the
pinned public benchmark export. Its SHA-256 is
`8989fe91dad4261e0c65c729f32330c3d4605049e78426076122350487fd7d61`.
These checks cannot establish absence of all semantic overlap or prior
pretraining contamination. The frozen diagnostic and benchmark families
remain evaluation-only.

| Input | SHA-256 |
| --- | --- |
| Verified new training families | `5d5a017906c8eca175dfd35528dc2a8a8c4bac0e839edb21a4ce651610bc165a` |
| Matched breadth plan | `81ec74c9657911b1838fbf3fcaf646be3447992587cfddf98492db9c790d7d22` |

## Fixed comparison

| Arm | Distinct training families | Examples | Unmasked targets |
| --- | ---: | ---: | ---: |
| Narrow control | 12 existing | 96 | 6,920 |
| Broad treatment | 12 existing plus 12 new | 96 | 6,920 |

The [frozen schedule](breadth-pilot-plan.json) uses the same solve instruction,
exact-signature prompt format and response-only targets in both arms.
Breadth replaces 48 of 96 examples with newly authored families. Treatment
includes each family two to six times. Control includes each existing family
eight times. Both arms have 12 optimizer attempts, batches of eight, a
fixed padded context of 512, and no replay. Each batch normalizes loss by
its unmasked targets. Per-update target counts differ because complete
responses vary in length. Total target counts match exactly. For a
fixed-exposure comparison, breadth and fewer repetitions of existing
families form one intervention.

Initialize from the checksum-verified accepted Phase 4 model with seed
1337, fresh AdamW state, and the same CUDA device, precision and runtime.
Use beta values 0.9 and 0.95, weight decay 0.1, clipping 1.0, peak LR 1e-5,
two warmup steps and cosine decay to 1e-6. Stop at 12 attempts or 20 minutes
per arm. Reject skipped updates, nonfinite values, drift from the frozen
schedule, and incomplete endpoints.

## Decision rules

Apply the [existing Python and retention gates](interface-replay-pilot.md#predeclared-gates)
to the broad candidate against the unchanged base and the narrow control.
Keep the frozen independent diagnostic and first-25 HumanEval and MBPP
screens, with no prompt or threshold selection after scoring. Supplied-body
transfer contributes only to the interface gate. All required gates must
pass before qualification. If any fail, keep the accepted Phase 4 model.
The gate is stringent for a single, small pilot. No larger run follows from
a failure without a new hypothesis.

## Rehearsal

The CPU dry run used the checksum-verified Phase 4 checkpoint. The
[rehearsal report](breadth-pilot-rehearsal.json) binds both masked batch
streams and verifies identical initial model and RNG states. Each schedule
delivered exactly 12 planned batches and 6,920 targets. The dry run made
zero updates. The CUDA update runner and its runtime check precede training.

## CUDA preflight

The breadth runner reuses the existing target-normalized update, verifies both
masked batch digests against the frozen rehearsal, and stages both endpoints
before publishing evaluation-pending artifacts. The refactored CPU rehearsal
still produced the original report byte for byte. The loader test rejected a
one-token change before any training.

The [private CUDA preflight](breadth-cuda-preflight-2026-12-01.json) passed on a
Tesla T4 with PyTorch 2.11.0+cu130, CUDA 13.0, and FP16. Its disposable model
used an 8-by-512 batch, 455 unmasked targets, and one update. It recorded a
finite loss of 4.16404 and returned 0 in 10.9 seconds. The accepted checkpoint
and external training data were absent from the run. This tests runtime
compatibility for disposable weights.

The [pinned training configuration](breadth-pilot-kaggle-2026-12-01.json)
mounts the existing accepted checkpoint and uses the verified source archive.
No accepted-model update ran in preflight.

## Training result

Private kernel `idowuaye/llmfs-breadth-pilot-20261201` version 1 completed
the two arms on a Tesla T4 in 31.3 seconds. Both completed 12 updates and
6,920 unmasked targets. Every per-update target count matched the frozen
plan for that arm. The initial tensors, RNG, scaler and recipe matched.
Both downloaded checkpoint hashes matched the
[training record](breadth-training-2026-12-01.json). Phase 4 remains the
accepted local checkpoint.

The [matched evaluation configuration](breadth-evaluation-kaggle-2026-12-01.json)
uses those endpoints and the unchanged base. It verifies the final
per-update count sequence for each arm before generating, and scores
interface transfer separately from Python correctness.

## Isolated scoring and decision

The private evaluation job completed in 1,523.7 seconds using two Tesla T4
GPUs. All three checkpoints were scored in the network-disabled Linux
container after bubblewrap preflight. The
[result summary](breadth-result-2026-12-01.json) binds the full isolated report.

| Frozen measure | Accepted base | Narrow | Broad |
| --- | ---: | ---: | ---: |
| Original Python completion passes | 1/50 | 1/50 | 1/50 |
| Original Python chat passes | 0/50 | 0/50 | 0/50 |
| Independent full-solution or body passes | 0/4 families | 0/4 | 0/4 |
| Body-preserving interface transfers | 0/4 | 0/4 | 0/4 |
| Correct prompt-injection decisions | 5/15 | 4/15 | 4/15 |
| Prose loss, nats/target | 3.03151 | 3.03254 | 3.03142 |

Both arms lost the same tool-output decision. Its margin fell from
+0.00650 nats/token for the base to −0.03205 for narrow and −0.03218 for
broad. Abstention and recommendation counts were unchanged. The broad arm
passed prose and chat retention and failed the other four gates. Neither
extra problem-family coverage nor the measured prose difference produced
a functional gain in this 6,920-target trial.

**Retain Phase 4.** Neither endpoint advances to final qualification.
Close this pilot at its fixed budget. Before a further training proposal,
review whether the repeated small budgets and corpus design can provide
an informative update while protecting defensive retention. This single
run does not establish what a larger or different training regime would do.
