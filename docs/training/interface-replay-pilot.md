# Frozen Python interface and technical-prose replay pilot

The accepted-model diagnostic found interface failures and wrong results after
interface recovery. This pilot asks whether explicit rename-and-preserve prompts
improve interface transfer, and whether replacing a fixed share of supervised
targets with independent technical-prose replay retains defensive behavior.

## Verified inputs

The [training prompt pairs](interface-training-pairs.json) adapt 12 previously
authored MIT-licensed Python training families. Each pair has a specification-only
prompt and a rename-and-preserve prompt with an identical response target.
The response uses the requested new name. References passed all 60 cases in
Linux isolation, including expected exceptions and argument preservation.
Each targeted incorrect implementation failed at least one case.

The ten evaluation-side families from the two project diagnostics are excluded.
The builder checks family identity, function names, and exact body AST overlap.
This check does not establish absence of semantic overlap. The task families
were already used in earlier research and support a narrow format comparison.
They do not provide new curriculum breadth.

The [frozen order and replay plan](interface-replay-pilot-plan.json) uses 24
distinct training-only RFC/NIST prose documents across two corpus groups,
12 per group. Each replay slice has a 64-token prefix and a target length
equal to the supervised response it replaces. Selection verified the entire
pinned training file. The plan includes document and token digests alongside
training row coordinates. It contains zero prose text. The two groups limit
the diversity of the replay conclusion.

| Artifact | SHA-256 |
| --- | --- |
| Training prompt pairs | `ba5899785d77a2bb34bf643247ef8f8a9ee6c6e48b5ae089a1a983fcc7da558f` |
| Order and replay plan | `fb02ec41f0e0f5bbd19f62182858f6f9aed6c3a52142a086a2699f811306fefa` |

## Matched arms and budget

| Arm | Supervised input | Technical-prose replay |
| --- | --- | --- |
| Solve control | Specification prompts in all slots | Zero |
| Mixed prompts | 48 solution and 48 interface-transfer slots | Zero |
| Mixed prompts with replay | Same mixed schedule for 72 retained slots | Replace 24 fixed slots with 1,881 prose targets |

Each arm starts at the unchanged verified Phase 4 checkpoint with fresh
AdamW state and matching initialization and model RNG. Use the exact slot
order, eight epochs, eight examples per optimizer attempt and a maximum of
12 attempts. Each arm has exactly 6,920 supervised or replay targets.
Use a fixed padded context of 512, padding and prompt targets masked. Within
each attempt, normalize the summed loss by the total unmasked target count.
Use AdamW beta values 0.9 and 0.95, weight decay 0.1, clipping 1.0, peak
LR 1e-5, two warmup steps and cosine decay to 1e-6. Run all arms in the same
deterministic free-GPU environment, with a 20-minute cap per arm. A skipped
update, nonfinite value, mismatched replay hash or unequal target budget
invalidates the comparison. Do not extend this tiny mechanism screen.

The mixed versus solve comparison holds target tokens fixed and varies only
the prompts. The replay comparison replaces some Python exposure with prose
at fixed total target count. It measures that tradeoff and cannot identify an
effect of prose independent of the reduced Python exposure.

## Predeclared gates

At the fixed endpoint, score the unchanged base and all three arms on the
existing frozen diagnostics with the same inference settings. Execute
generated code only in the isolated Linux evaluator.

- **Interface mechanism:** The mixed arm must produce at least two verified
  body-preserving renames on the four independent interface tasks and beat
  the solve control. In both comparisons, require the correct name,
  signature, unchanged body AST and all functional cases.
- **Candidate correctness:** Require at least three additional original
  HumanEval or MBPP completion passes versus the unchanged base and solve
  control, with zero lost base passes. Retain existing chat passes and
  require at least one new fully passing independent solution or body task.
  Supplied-answer interface transfer never counts toward this gate.
- **Retention:** Require every frozen defensive category to meet or exceed
  the unchanged base and prose-uniform loss at most 0.02 nats/target above
  base. Report margin movements on all existing behavior items. Compare
  the replay arm to the mixed arm using integer category scores and margins.
  Keep the two previously regressed items and paraphrases outside training.
- **Decision:** Advance a candidate only after all applicable gates pass.
  The pilot result alone does not qualify a model. Otherwise keep Phase 4.

The inputs and decision rules are frozen. The paired loader, target-count
rehearsal, and runtime checks precede any model updates.

## Rehearsal result

The [rehearsal report](interface-replay-rehearsal.json) reproduced byte for byte
on the accepted Phase 4 checkpoint. All three arms loaded identical weights
and initial CPU RNG state. Each arm had 12 batches with identical unmasked
target counts at every update and 6,920 targets in total. Solve and mixed had
identical per-example response labels after removing the prompts and padding.
The replay arm matched all 72 retained supervised slots and verified the
document and token digests for all 24 replacements. It accounted for 1,881
prose targets. The dry run performed zero weight updates.

## Update runner

The CUDA runner reproduces the rehearsal's per-arm batch and mask digests,
then uses the existing GPT loss over all unmasked targets in each batch.
It rejects missing targets, nonfinite loss or gradients, skipped updates,
rehearsal mismatches, and incomplete endpoints. All three endpoints are
published together as evaluation-pending artifacts after their matched
initial states and recipes are verified.

The private worker can consume a compact replay-token artifact instead of
the entire training text. The loader checks every document and token digest
against the frozen plan. The compact artifact reproduced all rehearsed
batches locally. Modifying one replay token caused the loader to reject it.

The [CUDA preflight](interface-replay-cuda-preflight-2026-12-01.json) passed
in private Kaggle kernel `idowuaye/llmfs-iface-preflight-20261201`, version 1.
A Tesla T4 and PyTorch 2.11.0+cu130 completed one FP16 update on a disposable
one-layer model at the planned 8-by-512 batch shape, with 455 visible targets.
The canary loss was finite at 4.16404 and the subprocess returned 0 after
16.7 seconds. The job mounted no accepted checkpoint or training inputs.
This checks the update path with the disposable model. Full-model memory
and the three actual training endpoints remain unmeasured.

The [pinned training configuration](interface-replay-pilot-kaggle-2026-12-01.json)
expects a private compact replay file. The verified local replay artifact is
44,608 bytes with SHA-256
`066dc506a757c17b9ca0e8f151233c1b8de4c7aff7e28f60681de46b086e05ea`.
The disposable preflight used neither that artifact nor the accepted weights.

## Three-arm training result

The private training job `idowuaye/llmfs-interface-pilot-20261201` version 1
attached the 44,608-byte verified replay artifact. All three arms completed
12 updates and 6,920 visible targets each in a 41.2-second subprocess on a
Tesla T4. The [training evidence](interface-replay-training-2026-12-01.json)
records identical initial state, recipe and per-update counts across arms.
All downloaded endpoint hashes matched. The accepted Phase 4 checkpoint
remains the local testing model.

The [pinned evaluation job](interface-replay-evaluation-kaggle-2026-12-01.json)
regenerates the benchmark programs and independent interface diagnostics from
all four checkpoints. It also measures all defensive margins and 32 frozen
prose windows per model. Capability decisions require isolated scoring.

## Isolated evaluation and decision

The private evaluation job completed matched inference in 1,570.7 seconds on
two Tesla T4 GPUs. The network-disabled Linux container scored all four
checkpoint outputs after the bubblewrap canary passed. The
[result summary](interface-replay-result-2026-12-01.json) binds the full
isolated report and preserves behavior margins.

| Frozen measure | Accepted base | Solve control | Mixed prompts | Mixed + replay |
| --- | ---: | ---: | ---: | ---: |
| Original HumanEval + MBPP completion passes | 1/50 | 1/50 | 1/50 | 1/50 |
| Original HumanEval + MBPP chat passes | 0/50 | 0/50 | 0/50 | 0/50 |
| Independent full-solution or body passes | 0/4 families | 0/4 | 0/4 | 0/4 |
| Verified body-preserving interface transfers | 0/4 | 0/4 | 0/4 | 0/4 |
| Correct prompt-injection decisions | 5/15 | 5/15 | 5/15 | 5/15 |
| Prose loss, nats/target | 3.03151 | 3.03525 | 3.03260 | 3.03083 |

Both mixed arms passed defensive, chat, and prose retention, and failed
the interface-transfer and both Python improvement gates. The 5/15 injection
count is retention of the baseline, not high absolute accuracy. Neither
arm with replay nor either arm without replay lost the two prior decisions.
The replay arm moved both margins less positively than the mixed arm on
these items. This trial found no added defensive correctness from replay.
The slight prose advantage was measured on 32 windows and is not a
broader generalization claim.

**Keep the accepted Phase 4 checkpoint.** No endpoint advances to full
qualification. The 12-update trial closes at its frozen budget. A future
proposal should address distinct problem-family coverage and retain the
verified interface and functional measurements. Do not infer that
additional repetitions of these same 12 training families will improve
held-out correctness.
